"""
Étape 3 — Prédiction du volume de trafic (régression avec Spark ML).

Démarche expérimentale :
  * Références naïves (baselines) : profil moyen (jour, heure), persistance (t-1h) et
    persistance saisonnière (t-168h). Un modèle n'a d'intérêt que s'il fait mieux.
  * Deux jeux de caractéristiques :
      A. calendrier + météo         -> prévision « à long terme » (aucune mesure récente)
      B. calendrier + météo + lags  -> prévision à court terme (heure suivante)
  * Quatre algorithmes du cours : régression linéaire, arbre de décision, forêt
    aléatoire, gradient-boosted trees (GBT), chacun dans un Pipeline Spark ML.
  * Optimisation des hyperparamètres de la forêt aléatoire et du GBT par validation
    croisée (CrossValidator) avec des plis TEMPORELS (une année = un bloc) pour limiter
    les fuites temporelles ; le modèle retenu est le meilleur EN VALIDATION.
  * Évaluation sur la dernière année (jamais vue) : RMSE, MAE, R².
  * Analyse des résidus -> seuils de détection d'anomalies (situations atypiques).

Sorties : modèle sauvegardé (outputs/modeles/regression_volume), figures 03_*.png,
          outputs/metriques/03_regression.json
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import (DecisionTreeRegressor, GBTRegressor, LinearRegression,
                                   RandomForestRegressor)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

import config as C
from features import etapes_vecteur

LABEL = "traffic_volume"
PRED = "volume_predit"


def sauver_fig(nom):
    plt.tight_layout()
    plt.savefig(os.path.join(C.DIR_FIGURES, nom), dpi=130)
    plt.close()
    print(f"  -> figure : outputs/figures/{nom}")


def evaluer(df, col_pred=PRED):
    res = {}
    for m in ("rmse", "mae", "r2"):
        res[m] = RegressionEvaluator(labelCol=LABEL, predictionCol=col_pred, metricName=m).evaluate(df)
    return res


def predire(modele, df):
    """Applique un PipelineModel ; un volume ne pouvant pas être négatif, la prédiction
    est bornée à 0 (les arbres boostés peuvent extrapoler sous 0 la nuit)."""
    return modele.transform(df).withColumn(PRED, F.greatest(F.lit(0.0), F.col(PRED)))


def noms_attributs(df, col):
    """Récupère le nom de chaque composante du vecteur de caractéristiques (métadonnées ML)."""
    attrs = df.schema[col].metadata["ml_attr"]["attrs"]
    return [n for _, n in sorted((a["idx"], a["name"]) for groupe in attrs.values() for a in groupe)]


def construire_modele(nom, avec_lags):
    lineaire = nom == "Régression linéaire"
    etapes, col_feat, _ = etapes_vecteur("reg", avec_lags, lineaire)
    if nom == "Régression linéaire":
        modele = LinearRegression(featuresCol=col_feat, labelCol=LABEL, predictionCol=PRED,
                                  maxIter=100, regParam=0.1, elasticNetParam=0.0)
    elif nom == "Arbre de décision":
        modele = DecisionTreeRegressor(featuresCol=col_feat, labelCol=LABEL, predictionCol=PRED,
                                       maxDepth=10, minInstancesPerNode=5, seed=C.SEED)
    elif nom == "Forêt aléatoire":
        modele = RandomForestRegressor(featuresCol=col_feat, labelCol=LABEL, predictionCol=PRED,
                                       numTrees=100, maxDepth=12, featureSubsetStrategy="onethird",
                                       subsamplingRate=0.8, seed=C.SEED)
    else:
        modele = GBTRegressor(featuresCol=col_feat, labelCol=LABEL, predictionCol=PRED,
                              maxIter=100, maxDepth=6, stepSize=0.1, seed=C.SEED)
    return Pipeline(stages=etapes + [modele]), modele


def main():
    spark = C.get_spark("03-Regression")
    resume = {"resultats": []}

    df = spark.read.parquet(C.PARQUET_PREPARE)
    # Plis temporels pour la validation croisée : une année calendaire = un bloc
    df = df.withColumn("pli", (F.col("annee") % 3).cast("int"))
    train = df.filter("ensemble = 'train'").cache()
    test = df.filter("ensemble = 'test'").cache()
    print(f"Apprentissage : {train.count()} heures ; test : {test.count()} heures")

    # ------------------------------------------------------------------ Baselines
    C.titre("1. Références naïves (baselines)")
    profil = spark.read.parquet(C.PARQUET_PROFIL)
    base = test.join(profil, ["jour_semaine", "heure"], "left")
    for nom, col in [("Profil moyen (jour, heure)", "volume_profil"),
                     ("Persistance (t-1h)", "lag_1h"),
                     ("Persistance hebdomadaire (t-168h)", "lag_168h")]:
        m = evaluer(base, col)
        print(f"  {nom:38s} RMSE={m['rmse']:7.1f}  MAE={m['mae']:7.1f}  R²={m['r2']:.4f}")
        resume["resultats"].append({"modele": nom, "jeu": "référence", **m, "duree_s": 0.0})

    # ------------------------------------------------------------------ Modèles
    C.titre("2. Comparaison des algorithmes de régression")
    modeles_ajustes = {}
    for avec_lags, jeu in [(False, "A : calendrier + météo"), (True, "B : + lags (court terme)")]:
        print(f"\n--- Jeu de caractéristiques {jeu}")
        for nom in ("Régression linéaire", "Arbre de décision", "Forêt aléatoire", "GBT"):
            pipe, _ = construire_modele(nom, avec_lags)
            t0 = time.time()
            ajuste = pipe.fit(train)
            duree = time.time() - t0
            m = evaluer(predire(ajuste, test))
            print(f"  {nom:22s} RMSE={m['rmse']:7.1f}  MAE={m['mae']:7.1f}  R²={m['r2']:.4f}  "
                  f"(apprentissage {duree:5.1f} s)")
            resume["resultats"].append({"modele": nom, "jeu": jeu, **m, "duree_s": duree})
            modeles_ajustes[(nom, avec_lags)] = ajuste

    # Coefficients de la régression linéaire (jeu B) — interprétation
    lr_model = modeles_ajustes[("Régression linéaire", True)]
    lr = lr_model.stages[-1]
    noms_lr = noms_attributs(lr_model.transform(test.limit(1)), "reg_features_bruts")
    coefs = sorted(zip(noms_lr, lr.coefficients.toArray()), key=lambda x: -abs(x[1]))[:12]
    print(f"\nRégression linéaire (jeu B) : ordonnée à l'origine = {lr.intercept:.1f}")
    print("Coefficients standardisés les plus influents :")
    for n_, c in coefs:
        print(f"   {n_:28s} {c:+9.1f}")
    resume["regression_lineaire"] = {"intercept": lr.intercept, "top_coefficients": coefs}

    # ------------------------------------------------------------------ Validation croisée
    # Les deux meilleures familles (forêt aléatoire et GBT) sont optimisées par validation
    # croisée ; le modèle retenu est celui qui a la plus faible RMSE MOYENNE EN VALIDATION
    # (l'ensemble de test n'intervient pas dans ce choix).
    C.titre("3. Optimisation (jeu B) par validation croisée temporelle")
    evaluateur_cv = RegressionEvaluator(labelCol=LABEL, predictionCol=PRED, metricName="rmse")
    candidats = []
    resume["validation_croisee"] = {}
    for famille in ("Forêt aléatoire", "GBT"):
        pipe, est = construire_modele(famille, True)
        if famille == "GBT":
            grille = ParamGridBuilder().addGrid(est.maxDepth, [5, 7]).addGrid(est.maxIter, [80, 150]).build()
        else:
            grille = ParamGridBuilder().addGrid(est.maxDepth, [10, 14]).addGrid(est.numTrees, [60, 120]).build()
        cv = CrossValidator(estimator=pipe, estimatorParamMaps=grille, evaluator=evaluateur_cv,
                            numFolds=3, foldCol="pli", parallelism=2, seed=C.SEED)
        t0 = time.time()
        cv_model = cv.fit(train)
        duree_cv = time.time() - t0
        essais = []
        for params, rmse in zip(grille, cv_model.avgMetrics):
            p = {k.name: v for k, v in params.items()}
            essais.append({**p, "rmse_cv": rmse})
            print(f"  {famille:16s} {p}  ->  RMSE moyen CV = {rmse:.1f}")
        best_idx = int(np.argmin(cv_model.avgMetrics))
        m = evaluer(predire(cv_model.bestModel, test))
        nom = {"Forêt aléatoire": "Forêt aléatoire optimisée (CV)", "GBT": "GBT optimisé (CV)"}[famille]
        print(f"  => {nom} : paramètres {essais[best_idx]} ; test RMSE={m['rmse']:.1f} MAE={m['mae']:.1f} "
              f"R²={m['r2']:.4f}  ({duree_cv:.0f} s)")
        resume["validation_croisee"][famille] = {"essais": essais, "meilleur": essais[best_idx], "duree_s": duree_cv}
        resume["resultats"].append({"modele": nom, "jeu": "B : + lags (court terme)", **m, "duree_s": duree_cv})
        candidats.append((min(cv_model.avgMetrics), nom, cv_model.bestModel, essais[best_idx], m,
                          pipe, grille[best_idx]))

    rmse_cv, nom_retenu, meilleur, params_best, m, pipe_best, parammap_best = min(candidats, key=lambda c: c[0])
    modele_best = meilleur.stages[-1]
    pred_test = predire(meilleur, test).cache()
    print(f"\nModèle retenu (plus faible RMSE de validation croisée = {rmse_cv:.1f}) : {nom_retenu}")
    resume["modele_retenu"] = {"nom": nom_retenu, "rmse_cv": rmse_cv, "parametres": params_best, **m}

    meilleur.write().overwrite().save(C.MODELE_REGRESSION)
    print(f"Modèle sauvegardé dans {os.path.relpath(C.MODELE_REGRESSION, C.BASE_DIR)}")

    # Importance des variables
    noms = noms_attributs(pred_test, "reg_features")
    imp = sorted(zip(noms, modele_best.featureImportances.toArray()), key=lambda x: -x[1])
    resume["importance_variables"] = imp[:15]
    print(f"Importance des variables ({nom_retenu}) :")
    for n_, v in imp[:10]:
        print(f"   {n_:28s} {v:.3f}")
    imp_rf = sorted(zip(noms_attributs(modeles_ajustes[("Forêt aléatoire", False)].transform(test.limit(1)),
                                       "reg_features"),
                        modeles_ajustes[("Forêt aléatoire", False)].stages[-1].featureImportances.toArray()),
                    key=lambda x: -x[1])
    resume["importance_variables_rf_jeuA"] = imp_rf[:10]

    # ------------------------------------------------------------------ Analyse des erreurs
    C.titre("4. Analyse des erreurs et détection d'anomalies")
    pred_test = pred_test.withColumn("residu", F.col(LABEL) - F.col(PRED))
    par_type = (pred_test.withColumn("type_jour", F.when(F.col("est_ferie") == 1, "férié")
                                     .when(F.col("est_weekend") == 1, "week-end").otherwise("ouvré"))
                .groupBy("type_jour").agg(F.mean(F.abs("residu")).alias("mae"),
                                          F.sqrt(F.mean(F.col("residu") ** 2)).alias("rmse"),
                                          F.count("*").alias("n")))
    par_type.show()
    resume["erreur_par_type_de_jour"] = [r.asDict() for r in par_type.collect()]

    # Seuils d'anomalie : écart-type des résidus PAR HEURE (l'erreur est bien plus forte aux
    # heures de pointe que la nuit). Les résidus d'apprentissage d'une forêt profonde sont
    # trop optimistes (sur-apprentissage) : on estime donc sigma « hors échantillon », en
    # réentraînant la même configuration sur la période antérieure au 01/10/2016 et en
    # calculant les résidus sur la dernière année d'apprentissage (période de calibration).
    avant = train.filter(F.col("ts") < "2016-10-01")
    calib = train.filter(F.col("ts") >= "2016-10-01")
    modele_calib = pipe_best.fit(avant, params=parammap_best)
    pred_calib = predire(modele_calib, calib).withColumn("residu", F.col(LABEL) - F.col(PRED))
    sigma = {r.heure: r.s for r in pred_calib.groupBy("heure").agg(F.stddev("residu").alias("s")).collect()}
    sigma_train = {r.heure: r.s for r in predire(meilleur, train).withColumn("residu", F.col(LABEL) - F.col(PRED))
                   .groupBy("heure").agg(F.stddev("residu").alias("s")).collect()}
    print("Écart-type des résidus par heure (calibration hors échantillon vs apprentissage) :")
    print("   ", {h: (round(sigma[h]), round(sigma_train[h])) for h in sorted(sigma)})
    resume["sigma_residus_par_heure"] = sigma
    resume["sigma_residus_apprentissage_par_heure"] = sigma_train
    C.sauver_json({str(h): s for h, s in sigma.items()}, "seuils_anomalie.json")
    # heure -> sigma sous forme de tableau indexé (même méthode que dans le flux temps réel)
    sigmas = F.array(*[F.lit(float(sigma[h])) for h in range(24)])
    pred_test = (pred_test.withColumn("sigma_h", F.element_at(sigmas, F.col("heure") + 1))
                 .withColumn("score_anomalie", F.col("residu") / F.col("sigma_h"))
                 .withColumn("anomalie", (F.abs("score_anomalie") > 3).cast("int")))
    nb_ano = pred_test.filter("anomalie = 1").count()
    print(f"Anomalies détectées sur le test (|résidu| > 3 sigma de l'heure) : {nb_ano} "
          f"({100 * nb_ano / pred_test.count():.2f} % des heures)")
    top = (pred_test.filter("anomalie = 1").orderBy(F.desc(F.abs("score_anomalie")))
           .select("ts", "traffic_volume", F.round(PRED, 0).alias("predit"), F.round("score_anomalie", 1).alias("score"),
                   "weather_main", "snow_1h", "holiday", "est_ferie").limit(12))
    top.show(truncate=False)
    resume["anomalies"] = {"nombre": nb_ano, "top": [r.asDict() for r in top.collect()]}
    ano_jour = (pred_test.filter("anomalie = 1").groupBy("date").count().orderBy(F.desc("count")).limit(8))
    resume["anomalies"]["jours_les_plus_touches"] = [r.asDict() for r in ano_jour.collect()]
    ano_jour.show()

    # ------------------------------------------------------------------ Figures
    res = resume["resultats"]
    noms_m = ["Régression linéaire", "Arbre de décision", "Forêt aléatoire", "GBT"]
    rA = [next(r["rmse"] for r in res if r["modele"] == n_ and r["jeu"].startswith("A")) for n_ in noms_m]
    rB = [next(r["rmse"] for r in res if r["modele"] == n_ and r["jeu"].startswith("B")) for n_ in noms_m]
    x = np.arange(len(noms_m))
    plt.figure(figsize=(9, 4.5))
    plt.bar(x - 0.2, rA, 0.4, label="A : calendrier + météo", color="#85929e")
    plt.bar(x + 0.2, rB, 0.4, label="B : + lags", color="#2e86c1")
    for i in range(len(noms_m)):
        plt.text(x[i] - 0.2, rA[i] + 15, f"{rA[i]:.0f}", ha="center", fontsize=8)
        plt.text(x[i] + 0.2, rB[i] + 15, f"{rB[i]:.0f}", ha="center", fontsize=8)
    ref = {r["modele"]: r["rmse"] for r in res if r["jeu"] == "référence"}
    plt.axhline(ref["Profil moyen (jour, heure)"], ls="--", color="#c0392b", lw=1, label="Réf. profil moyen")
    plt.axhline(ref["Persistance (t-1h)"], ls=":", color="#7d3c98", lw=1, label="Réf. persistance t-1h")
    plt.xticks(x, noms_m)
    plt.ylabel("RMSE sur l'année de test (véh/h)")
    plt.title("Comparaison des modèles de régression")
    plt.legend(fontsize=8)
    sauver_fig("03_comparaison_modeles.png")

    gbtA = predire(modeles_ajustes[("GBT", False)], test).select("ts", F.col(PRED).alias("pred_A"))
    serie = (pred_test.join(gbtA, "ts").filter((F.col("ts") >= "2018-03-04") & (F.col("ts") < "2018-03-18"))
             .select("ts", LABEL, PRED, "pred_A").orderBy("ts").toPandas())
    plt.figure(figsize=(12, 4))
    plt.plot(serie.ts, serie[LABEL], color="black", lw=1.4, label="Observé")
    plt.plot(serie.ts, serie.pred_A, color="#e67e22", lw=1, ls="--", label="GBT jeu A (calendrier + météo)")
    plt.plot(serie.ts, serie[PRED], color="#2e86c1", lw=1, label=f"{nom_retenu} — jeu B (+ lags)")
    plt.ylabel("Véh/h")
    plt.title("Prédictions sur deux semaines de test (4 au 17 mars 2018)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    sauver_fig("03_predictions_deux_semaines.png")

    ech = pred_test.sample(fraction=0.35, seed=C.SEED).select(LABEL, PRED).toPandas()
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(ech[LABEL], ech[PRED], s=3, alpha=0.3, color="#2e86c1")
    plt.plot([0, 7500], [0, 7500], color="#c0392b", lw=1)
    plt.xlabel("Volume observé")
    plt.ylabel("Volume prédit")
    plt.title(f"Observé vs prédit (test) — R² = {m['r2']:.3f}")
    sauver_fig("03_dispersion_observe_predit.png")

    eh = (pred_test.groupBy("heure").agg(F.mean(F.abs("residu")).alias("mae"))
          .orderBy("heure").toPandas())
    plt.figure(figsize=(9, 3.8))
    plt.bar(eh.heure, eh.mae, color="#5d6d7e")
    plt.xticks(range(24))
    plt.xlabel("Heure")
    plt.ylabel("MAE (véh/h)")
    plt.title("Erreur absolue moyenne du modèle retenu selon l'heure")
    sauver_fig("03_erreur_par_heure.png")

    top_imp = imp[:15][::-1]
    plt.figure(figsize=(8, 5))
    plt.barh([n_ for n_, _ in top_imp], [v for _, v in top_imp], color="#2e86c1")
    plt.xlabel(f"Importance ({nom_retenu})")
    plt.title("Importance des variables — modèle retenu")
    sauver_fig("03_importance_variables.png")

    mois_ano = (pred_test.filter((F.col("ts") >= "2017-11-15") & (F.col("ts") < "2018-01-05"))
                .select("ts", LABEL, PRED, "anomalie").orderBy("ts").toPandas())
    plt.figure(figsize=(12, 4))
    plt.plot(mois_ano.ts, mois_ano[LABEL], color="black", lw=0.8, label="Observé")
    plt.plot(mois_ano.ts, mois_ano[PRED], color="#2e86c1", lw=0.8, alpha=0.8, label="Prédit")
    a = mois_ano[mois_ano.anomalie == 1]
    plt.scatter(a.ts, a[LABEL], color="#c0392b", s=18, zorder=3, label="Anomalie (|résidu| > 3σ)")
    plt.ylabel("Véh/h")
    plt.title("Détection d'anomalies par analyse des résidus (15/11/2017 – 05/01/2018)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    sauver_fig("03_anomalies.png")

    # sauvegarde des prédictions de test (réutilisées par l'étape 4)
    pred_test.select("ts", LABEL, PRED, "residu", "score_anomalie", "anomalie") \
        .write.mode("overwrite").parquet(os.path.join(C.DIR_DONNEES, "predictions_test_regression.parquet"))

    C.sauver_json(resume, "03_regression.json")
    C.arreter_spark(spark)


if __name__ == "__main__":
    main()
