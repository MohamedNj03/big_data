"""
Étape 2 — Préparation des données et ingénierie des caractéristiques.

Choix réalisés (justifiés dans le rapport) :
  1. Une seule observation par heure : le jeu UCI contient 7 629 lignes en double (même
     heure, plusieurs conditions météo, même volume). On conserve la condition la plus
     « sévère » (orage > neige > pluie > ... > ciel clair), la plus susceptible
     d'influencer le trafic.
  2. Températures à 0 K -> température moyenne du mois ; pluie aberrante -> plafonnée
     (paramètres estimés sur la période d'apprentissage uniquement).
  3. Jours fériés propagés à la journée entière (le champ n'est renseigné qu'à minuit).
  4. Variables calendaires (heure, jour, mois, week-end, heure de pointe, encodage
     cyclique) et variables retardées (volume à t-1h, t-2h, t-24h, t-168h).
  5. Découpage temporel : apprentissage avant le 01/10/2017, test sur la dernière année.

Sorties :
  - outputs/donnees/trafic_prepare.parquet (jeu complet prêt pour Spark ML)
  - tables de référence réutilisées par le streaming (historique, profil, fériés, climat)
  - outputs/metriques/02_preparation.json
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

import config as C
from features import SCHEMA_BRUT, ajouter_calendrier, ajouter_lags, colonne_gravite, nettoyer


def main():
    spark = C.get_spark("02-Preparation")
    resume = {}

    C.titre("1. Lecture des données brutes")
    brut = spark.read.csv(C.DATA_BRUTES, header=True, schema=SCHEMA_BRUT).cache()
    n_brut = brut.count()
    print(f"Lignes brutes : {n_brut}")

    C.titre("2. Tables de référence (paramètres de nettoyage)")
    # Les paramètres de nettoyage sont estimés sur la seule période d'apprentissage, comme
    # tout ce qui est « appris » : l'année de test ne doit rien influencer.
    brut_train = brut.filter(F.to_timestamp("date_time") < C.DATE_COUPURE)
    # Plafond des précipitations : maximum plausible observé hors valeur aberrante
    pluie_max = brut_train.filter("rain_1h <= 100").agg(F.max("rain_1h")).first()[0]
    # Climatologie mensuelle (températures valides uniquement) pour imputer les 0 K
    climat = (brut_train.filter("temp > 200").withColumn("mois", F.month(F.to_timestamp("date_time")))
              .groupBy("mois").agg(F.round(F.mean(F.col("temp") - 273.15), 2).alias("temp_moy_mois"))
              .orderBy("mois"))
    # Calendrier des jours fériés (connu à l'avance)
    feries = (brut.filter("holiday <> 'None'")
              .select(F.to_date(F.to_timestamp("date_time")).alias("date"), F.col("holiday").alias("nom_ferie"))
              .dropDuplicates(["date"]).orderBy("date"))
    print(f"Plafond pluie : {pluie_max} mm/h ; {feries.count()} jours fériés")
    climat.show(12)

    C.titre("3. Nettoyage et dédoublonnage")
    propre = nettoyer(brut, climat, pluie_max)
    w = Window.partitionBy("ts").orderBy(colonne_gravite().desc(), F.col("weather_description"))
    propre = (propre.withColumn("_rang", F.row_number().over(w))
              .withColumn("nb_conditions_meteo", F.count("*").over(Window.partitionBy("ts")))
              .filter("_rang = 1").drop("_rang"))
    n_propre = propre.count()
    n_temp_imp = propre.filter("temp_invalide = 1").count()
    print(f"Lignes après dédoublonnage : {n_propre} (supprimées : {n_brut - n_propre})")
    print(f"Températures imputées : {n_temp_imp}")
    resume.update({"lignes_brutes": n_brut, "lignes_apres_dedoublonnage": n_propre,
                   "lignes_supprimees": n_brut - n_propre, "temperatures_imputees": n_temp_imp,
                   "plafond_pluie_mm_h": pluie_max})

    # Table d'historique des volumes (utilisée pour les lags, en batch comme en streaming)
    historique = propre.select("ts", "traffic_volume")
    historique.write.mode("overwrite").parquet(C.PARQUET_HISTORIQUE)
    historique = spark.read.parquet(C.PARQUET_HISTORIQUE).cache()

    # Profil hebdomadaire moyen calculé UNIQUEMENT sur la période d'apprentissage
    profil = (historique.filter(F.col("ts") < C.DATE_COUPURE)
              .groupBy(F.dayofweek("ts").alias("jour_semaine"), F.hour("ts").alias("heure"))
              .agg(F.round(F.mean("traffic_volume"), 1).alias("volume_profil")))
    profil.write.mode("overwrite").parquet(C.PARQUET_PROFIL)
    feries.write.mode("overwrite").parquet(C.PARQUET_FERIES)
    climat.write.mode("overwrite").parquet(C.PARQUET_CLIMAT)
    profil = spark.read.parquet(C.PARQUET_PROFIL)
    feries = spark.read.parquet(C.PARQUET_FERIES)

    C.titre("4. Ingénierie des caractéristiques")
    prep = ajouter_calendrier(propre, feries)
    prep = ajouter_lags(prep, historique, profil)
    prep = prep.withColumn("ensemble", F.when(F.col("ts") < C.DATE_COUPURE, "train").otherwise("test"))

    colonnes = ["ts", "date", "annee", "mois", "heure", "jour_semaine", "est_weekend", "est_ferie",
                "heure_pointe", "heure_sin", "heure_cos", "jour_sin", "jour_cos",
                "temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_main", "weather_description",
                "holiday", "nb_conditions_meteo", "temp_invalide",
                "lag_1h", "lag_2h", "lag_24h", "lag_168h", "nb_lags_imputes",
                "traffic_volume", "ensemble"]
    prep = prep.select(*colonnes).orderBy("ts")
    prep.write.mode("overwrite").parquet(C.PARQUET_PREPARE)
    prep = spark.read.parquet(C.PARQUET_PREPARE)

    prep.printSchema()
    prep.show(5, truncate=False)

    rep = prep.groupBy("ensemble").agg(F.count("*").alias("n"), F.min("ts").alias("debut"),
                                       F.max("ts").alias("fin")).collect()
    for r in rep:
        print(f"  {r.ensemble:5s} : {r.n:6d} heures  ({r.debut} -> {r.fin})")
        resume[f"ensemble_{r.ensemble}"] = {"n": r.n, "debut": r.debut, "fin": r.fin}
    imp = prep.groupBy("nb_lags_imputes").count().orderBy("nb_lags_imputes").collect()
    resume["repartition_lags_imputes"] = {r.nb_lags_imputes: r["count"] for r in imp}
    print("Nombre de lags imputés par ligne :", resume["repartition_lags_imputes"])
    resume["heures_ferie_propagees"] = prep.filter("est_ferie = 1").count()
    print(f"Heures marquées fériées après propagation : {resume['heures_ferie_propagees']} "
          f"(contre 61 dans les données brutes)")

    C.sauver_json(resume, "02_preparation.json")
    C.arreter_spark(spark)


if __name__ == "__main__":
    main()
