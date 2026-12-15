"""
Étape 1 — Prise en main et analyse exploratoire du jeu de données (EDA) avec PySpark.

Tous les calculs (comptages, agrégations, corrélations, quantiles) sont réalisés par
Spark. Seuls les RÉSULTATS AGRÉGÉS (quelques dizaines de lignes) sont convertis en
pandas pour tracer les graphiques avec matplotlib : on ne rapatrie jamais le jeu complet
sur le driver, ce qui reste valable si le volume de données augmente.

Sorties : outputs/figures/01_*.png et outputs/metriques/01_exploration.json
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.sql import Window
from pyspark.sql import functions as F

import config as C
from features import SCHEMA_BRUT

JOURS = ["Dim", "Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"]


def sauver_fig(nom):
    chemin = os.path.join(C.DIR_FIGURES, nom)
    plt.tight_layout()
    plt.savefig(chemin, dpi=130)
    plt.close()
    print(f"  -> figure : outputs/figures/{nom}")


def main():
    spark = C.get_spark("01-Exploration")
    resume = {}

    # ------------------------------------------------------------------ 1. Chargement
    C.titre("1. Chargement et structure du jeu de données")
    brut = spark.read.csv(C.DATA_BRUTES, header=True, schema=SCHEMA_BRUT)
    brut = brut.withColumn("ts", F.to_timestamp("date_time")).cache()
    brut.printSchema()
    n = brut.count()
    print(f"Nombre d'observations : {n}")
    brut.show(5, truncate=False)
    resume["nb_observations"] = n
    resume["colonnes"] = brut.columns[:-1]

    periode = brut.agg(F.min("ts").alias("debut"), F.max("ts").alias("fin")).first()
    resume["periode"] = {"debut": periode.debut, "fin": periode.fin}
    print(f"Période couverte : {periode.debut} -> {periode.fin}")

    # ------------------------------------------------------------------ 2. Qualité
    C.titre("2. Qualité des données")
    nuls = brut.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in brut.columns]).first().asDict()
    print("Valeurs manquantes par colonne :", nuls)
    resume["valeurs_manquantes"] = nuls

    print("Statistiques descriptives :")
    brut.select("temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume").summary().show(truncate=False)

    nb_ts = brut.select("ts").distinct().count()
    nb_doublons = n - nb_ts
    # le volume est-il identique pour toutes les lignes d'une même heure ?
    nb_ts_volumes_differents = (
        brut.groupBy("ts").agg(F.countDistinct("traffic_volume").alias("k")).filter("k > 1").count()
    )
    print(f"Horodatages distincts : {nb_ts}  ->  {nb_doublons} lignes en double "
          f"(même heure, conditions météo différentes)")
    print(f"Heures dont les doublons ont des volumes différents : {nb_ts_volumes_differents}")
    exemple_doublon = (
        brut.groupBy("ts").count().filter("count > 1").orderBy(F.desc("count")).limit(1)
        .join(brut, "ts").select("ts", "weather_main", "weather_description", "traffic_volume")
    )
    exemple_doublon.show(truncate=False)

    nb_temp_0 = brut.filter("temp < 200").count()
    nb_pluie_aberrante = brut.filter("rain_1h > 100").count()
    pluie_max_plausible = brut.filter("rain_1h <= 100").agg(F.max("rain_1h")).first()[0]
    nb_volume_faible = brut.filter("traffic_volume < 100 AND hour(ts) BETWEEN 7 AND 19").count()
    print(f"Températures à 0 K (impossibles)         : {nb_temp_0}")
    print(f"Précipitations > 100 mm/h (aberrantes)    : {nb_pluie_aberrante} "
          f"(max plausible sinon : {pluie_max_plausible} mm/h)")
    print(f"Volumes < 100 véh/h en journée (7h-19h)  : {nb_volume_faible}")
    resume["qualite"] = {
        "horodatages_distincts": nb_ts,
        "lignes_doublons": nb_doublons,
        "heures_doublons_volumes_differents": nb_ts_volumes_differents,
        "temperatures_0K": nb_temp_0,
        "pluie_aberrante": nb_pluie_aberrante,
        "pluie_max_plausible": pluie_max_plausible,
        "volumes_tres_faibles_journee": nb_volume_faible,
    }

    # Jours fériés : sur quelles heures sont-ils renseignés ?
    heures_feries = brut.filter("holiday <> 'None'").groupBy(F.hour("ts").alias("heure")).count().collect()
    print("Heures auxquelles le champ 'holiday' est renseigné :", [(r.heure, r["count"]) for r in heures_feries])
    resume["qualite"]["heures_ou_holiday_renseigne"] = {r.heure: r["count"] for r in heures_feries}

    # Continuité temporelle : trous dans la série horaire
    ts_uniques = brut.select("ts").distinct()
    w = Window.orderBy("ts")
    ecarts = (
        ts_uniques.withColumn("ts_prec", F.lag("ts").over(w))
        .withColumn("ecart_h", (F.col("ts").cast("long") - F.col("ts_prec").cast("long")) / 3600)
        .filter("ecart_h > 1")
    )
    nb_trous = ecarts.count()
    heures_manquantes = ecarts.agg(F.sum(F.col("ecart_h") - 1)).first()[0]
    heures_attendues = int((periode.fin - periode.debut).total_seconds() // 3600) + 1
    print(f"Heures attendues sur la période : {heures_attendues} ; présentes : {nb_ts} ; "
          f"manquantes : {int(heures_manquantes)} réparties en {nb_trous} trous")
    print("Plus grands trous :")
    plus_grands = ecarts.orderBy(F.desc("ecart_h")).limit(5)
    plus_grands.show(truncate=False)
    resume["continuite"] = {
        "heures_attendues": heures_attendues,
        "heures_manquantes": int(heures_manquantes),
        "nb_trous": nb_trous,
        "plus_grands_trous": [
            {"de": r.ts_prec, "a": r.ts, "heures": r.ecart_h} for r in plus_grands.collect()
        ],
    }

    # ------------------------------------------------------------------ 3. Analyse
    C.titre("3. Analyse du volume de trafic")
    # Pour les statistiques de trafic, une seule ligne par heure (le volume est identique
    # dans les doublons) ; jours fériés propagés à toute la journée.
    feries = brut.filter("holiday <> 'None'").select(F.to_date("ts").alias("date")).distinct()
    horaire = (
        brut.dropDuplicates(["ts"])
        .withColumn("date", F.to_date("ts"))
        .join(feries.withColumn("est_ferie", F.lit(1)), "date", "left")
        .fillna({"est_ferie": 0})
        .withColumn("heure", F.hour("ts"))
        .withColumn("jour_semaine", F.dayofweek("ts"))
        .withColumn("mois", F.month("ts"))
        .withColumn("annee", F.year("ts"))
        .withColumn("temp_c", F.when(F.col("temp") > 200, F.col("temp") - 273.15))
        .cache()
    )

    q = horaire.approxQuantile("traffic_volume", [0.05, 0.25, 0.5, 0.75, 0.95], 0.001)
    stats = horaire.agg(F.mean("traffic_volume"), F.stddev("traffic_volume"),
                        F.min("traffic_volume"), F.max("traffic_volume")).first()
    print(f"Volume horaire : moyenne={stats[0]:.0f}, écart-type={stats[1]:.0f}, min={stats[2]:.0f}, "
          f"max={stats[3]:.0f}, quantiles 5/25/50/75/95 % = {q}")
    resume["volume"] = {"moyenne": stats[0], "ecart_type": stats[1], "min": stats[2], "max": stats[3],
                        "q05": q[0], "q25": q[1], "mediane": q[2], "q75": q[3], "q95": q[4]}

    # Histogramme (calculé par Spark)
    larg = 250
    hist = (horaire.withColumn("classe", (F.floor(F.col("traffic_volume") / larg) * larg))
            .groupBy("classe").count().orderBy("classe").toPandas())
    plt.figure(figsize=(9, 4))
    plt.bar(hist["classe"], hist["count"], width=larg * 0.9, align="edge", color="#3b6ea5")
    plt.xlabel("Volume horaire (véhicules/heure)")
    plt.ylabel("Nombre d'heures")
    plt.title("Distribution du volume de trafic horaire (I-94 ouest)")
    sauver_fig("01_distribution_volume.png")

    # Profil horaire : jours ouvrés / week-end / fériés
    profil = (
        horaire.withColumn(
            "type_jour",
            F.when(F.col("est_ferie") == 1, "Jour férié")
            .when(F.col("jour_semaine").isin(1, 7), "Week-end")
            .otherwise("Jour ouvré"),
        )
        .groupBy("type_jour", "heure").agg(F.mean("traffic_volume").alias("volume"))
        .toPandas()
    )
    plt.figure(figsize=(9, 4.5))
    for t, coul in [("Jour ouvré", "#c0392b"), ("Week-end", "#2e86c1"), ("Jour férié", "#27ae60")]:
        d = profil[profil.type_jour == t].sort_values("heure")
        plt.plot(d.heure, d.volume, marker="o", ms=3, label=t, color=coul)
    plt.xticks(range(0, 24))
    plt.xlabel("Heure de la journée")
    plt.ylabel("Volume moyen (véh/h)")
    plt.title("Profil horaire moyen du trafic selon le type de jour")
    plt.legend()
    plt.grid(alpha=0.3)
    sauver_fig("01_profil_horaire.png")

    pic = profil[profil.type_jour == "Jour ouvré"].sort_values("volume", ascending=False).head(4)
    resume["heures_les_plus_chargees_jour_ouvre"] = pic[["heure", "volume"]].to_dict("records")

    # Effet du type de jour
    effet = (horaire.withColumn("weekend", F.col("jour_semaine").isin(1, 7).cast("int"))
             .groupBy("weekend", "est_ferie").agg(F.mean("traffic_volume").alias("volume_moyen"),
                                                  F.count("*").alias("nb_heures"))
             .orderBy("weekend", "est_ferie"))
    effet.show()
    resume["effet_type_jour"] = [r.asDict() for r in effet.collect()]

    # Carte de chaleur jour x heure
    hm = horaire.groupBy("jour_semaine", "heure").agg(F.mean("traffic_volume").alias("v")).toPandas()
    mat = hm.pivot(index="jour_semaine", columns="heure", values="v").sort_index()
    plt.figure(figsize=(11, 3.8))
    plt.imshow(mat.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(label="Volume moyen (véh/h)")
    plt.yticks(range(7), JOURS)
    plt.xticks(range(24), range(24))
    plt.xlabel("Heure")
    plt.title("Volume moyen par jour de la semaine et par heure")
    sauver_fig("01_heatmap_jour_heure.png")

    # Évolution mensuelle + nombre d'observations (met en évidence les trous)
    mensuel = (horaire.groupBy(F.date_trunc("month", "ts").alias("m"))
               .agg(F.mean("traffic_volume").alias("v"), F.count("*").alias("n")).orderBy("m").toPandas())
    # mois sans aucune observation : NaN pour que la courbe soit interrompue (et non interpolée)
    tous = pd.date_range(mensuel.m.min(), mensuel.m.max(), freq="MS")
    mensuel = mensuel.set_index("m").reindex(tous).rename_axis("m").reset_index()
    fig, ax1 = plt.subplots(figsize=(11, 4))
    ax1.bar(mensuel.m, mensuel.n, width=25, color="#d5dbdb", label="Heures observées")
    ax1.set_ylabel("Heures observées dans le mois")
    ax2 = ax1.twinx()
    ax2.plot(mensuel.m, mensuel.v, color="#c0392b", marker="o", ms=3, label="Volume moyen")
    ax2.set_ylabel("Volume moyen (véh/h)")
    ax1.set_title("Volume moyen mensuel et complétude des données")
    fig.legend(loc="lower left", bbox_to_anchor=(0.08, 0.15))
    sauver_fig("01_evolution_mensuelle.png")

    # Effet de la météo (heures de journée uniquement pour neutraliser l'effet horaire)
    meteo = (brut.filter("hour(ts) BETWEEN 7 AND 18 AND dayofweek(ts) BETWEEN 2 AND 6")
             .groupBy("weather_main").agg(F.mean("traffic_volume").alias("volume_moyen"),
                                          F.count("*").alias("nb"))
             .orderBy(F.desc("volume_moyen")))
    meteo.show()
    mp = meteo.toPandas()
    resume["effet_meteo_jours_ouvres_7h_18h"] = mp.to_dict("records")
    plt.figure(figsize=(9, 4))
    plt.bar(mp.weather_main, mp.volume_moyen, color="#5d6d7e")
    for i, (v, k) in enumerate(zip(mp.volume_moyen, mp.nb)):
        plt.text(i, v + 40, f"n={k}", ha="center", fontsize=7)
    plt.ylabel("Volume moyen (véh/h)")
    plt.title("Volume moyen par condition météo (jours ouvrés, 7h-18h)")
    plt.xticks(rotation=30)
    sauver_fig("01_effet_meteo.png")

    # Neige : volume moyen en journée avec / sans chute de neige mesurable
    neige = (horaire.filter("heure BETWEEN 7 AND 18 AND jour_semaine BETWEEN 2 AND 6")
             .groupBy((F.col("weather_main") == "Snow").alias("neige"))
             .agg(F.mean("traffic_volume").alias("volume_moyen")).collect())
    resume["effet_neige_journee"] = {str(r.neige): r.volume_moyen for r in neige}

    # Corrélations (Spark ML : Correlation sur un vecteur assemblé)
    cols = ["traffic_volume", "heure", "jour_semaine", "mois", "temp_c", "rain_1h", "snow_1h", "clouds_all",
            "est_ferie"]
    vec = VectorAssembler(inputCols=cols, outputCol="v", handleInvalid="skip").transform(horaire)
    corr = Correlation.corr(vec, "v", "pearson").first()[0].toArray()
    resume["correlations_avec_volume"] = {c: float(corr[0, i]) for i, c in enumerate(cols)}
    print("Corrélation de Pearson avec le volume :")
    for c, v in resume["correlations_avec_volume"].items():
        print(f"   {c:15s} {v:+.3f}")
    plt.figure(figsize=(7, 6))
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
    plt.yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            plt.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.title("Matrice de corrélation (Pearson)")
    sauver_fig("01_correlations.png")

    # Exemple de série : deux semaines
    ex = (horaire.filter((F.col("ts") >= "2016-03-06") & (F.col("ts") < "2016-03-20"))
          .select("ts", "traffic_volume").orderBy("ts").toPandas())
    plt.figure(figsize=(11, 3.5))
    plt.plot(ex.ts, ex.traffic_volume, color="#2e4053", lw=1)
    plt.ylabel("Véh/h")
    plt.title("Exemple de série horaire (6 au 19 mars 2016) : double pic des jours ouvrés")
    plt.grid(alpha=0.3)
    sauver_fig("01_exemple_deux_semaines.png")

    # Lien entre le volume et le volume de l'heure précédente / de la semaine précédente
    auto = {}
    h2 = horaire.select("ts", "traffic_volume")
    for k in (1, 24, 168):
        dec = h2.select((F.col("ts") + F.expr(f"INTERVAL {k} HOURS")).alias("ts"),
                        F.col("traffic_volume").alias("v_prec"))
        auto[f"lag_{k}h"] = h2.join(dec, "ts").stat.corr("traffic_volume", "v_prec")
    print("Autocorrélation du volume :", {k: round(v, 3) for k, v in auto.items()})
    resume["autocorrelation"] = auto

    C.sauver_json(resume, "01_exploration.json")
    C.arreter_spark(spark)


if __name__ == "__main__":
    main()
