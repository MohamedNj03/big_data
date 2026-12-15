"""
Étape 4 — Identification des niveaux de congestion.

Démarche en deux temps :
  1. DÉFINIR les niveaux (non supervisé) : le jeu de données ne contient pas d'étiquette
     « congestion ». On regroupe les volumes horaires de la période d'apprentissage avec
     K-Means (Spark ML) et on évalue le nombre de groupes par le score de silhouette.
     Les seuils entre niveaux sont les milieux entre centres de clusters consécutifs ;
     ils sont ensuite appliqués avec un Bucketizer (Fluide / Modéré / Dense / Congestionné).
  2. PRÉDIRE / DÉTECTER les niveaux (supervisé) :
       a. classification directe (régression logistique, arbre de décision, forêt
          aléatoire optimisée par validation croisée temporelle) ;
       b. approche indirecte : seuils appliqués au volume prédit par le modèle de régression.
     Évaluation : exactitude, précision, rappel, F1 (global et pour la classe
     « Congestionné »), matrice de confusion, AUC pour la détection binaire.

Sorties : modèle sauvegardé (outputs/modeles/classification_congestion),
          outputs/metriques/seuils_congestion.json, 04_congestion.json, figures 04_*.png
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import (DecisionTreeClassifier, LogisticRegression,
                                       RandomForestClassifier)
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (BinaryClassificationEvaluator, ClusteringEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.feature import Bucketizer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

import config as C
from features import etapes_vecteur

K_RETENU = 4
NIVEAU = "niveau"
PRED = "niveau_predit"
N = C.NOMS_NIVEAUX


def sauver_fig(nom):
    plt.tight_layout()
    plt.savefig(os.path.join(C.DIR_FIGURES, nom), dpi=130)
    plt.close()
    print(f"  -> figure : outputs/figures/{nom}")


def evaluer(df, col_pred=PRED):
    res = {}
    for m in ("accuracy", "f1", "weightedPrecision", "weightedRecall"):
        res[m] = MulticlassClassificationEvaluator(labelCol=NIVEAU, predictionCol=col_pred,
                                                   metricName=m).evaluate(df)
    for m, nom in (("precisionByLabel", "precision_congestion"), ("recallByLabel", "rappel_congestion"),
                   ("fMeasureByLabel", "f1_congestion")):
        res[nom] = MulticlassClassificationEvaluator(labelCol=NIVEAU, predictionCol=col_pred, metricName=m,
                                                     metricLabel=3.0).evaluate(df)
    return res


def afficher(nom, m):
    print(f"  {nom:34s} exactitude={m['accuracy']:.3f}  F1={m['f1']:.3f}  "
          f"| classe Congestionné : précision={m['precision_congestion']:.3f} "
          f"rappel={m['rappel_congestion']:.3f} F1={m['f1_congestion']:.3f}")


def matrice_confusion(df, col_pred=PRED):
    rows = df.groupBy(NIVEAU, col_pred).count().collect()
    mat = np.zeros((4, 4), dtype=int)
    for r in rows:
        mat[int(r[NIVEAU]), int(r[col_pred])] = r["count"]
    return mat


def main():
    spark = C.get_spark("04-Congestion")
    resume = {}
    df = spark.read.parquet(C.PARQUET_PREPARE).withColumn("pli", (F.col("annee") % 3).cast("int"))
    train = df.filter("ensemble = 'train'").cache()
    test = df.filter("ensemble = 'test'").cache()

    # ================================================================== 1. K-Means
    C.titre("1. Définition des niveaux de congestion par K-Means (non supervisé)")
    vec = VectorAssembler(inputCols=["traffic_volume"], outputCol="v_volume").transform(train).cache()
    evaluateur = ClusteringEvaluator(featuresCol="v_volume", predictionCol="cluster", metricName="silhouette")
    essais = []
    modeles = {}
    for k in range(2, 7):
        km = KMeans(featuresCol="v_volume", predictionCol="cluster", k=k, seed=C.SEED, maxIter=50)
        mod = km.fit(vec)
        sil = evaluateur.evaluate(mod.transform(vec))
        cout = mod.summary.trainingCost
        centres = sorted(float(c[0]) for c in mod.clusterCenters())
        essais.append({"k": k, "silhouette": sil, "inertie": cout, "centres": centres})
        modeles[k] = mod
        print(f"  k={k} : silhouette={sil:.3f}  inertie={cout:.3e}  centres={[round(c) for c in centres]}")
    resume["kmeans_essais"] = essais

    centres = sorted(float(c[0]) for c in modeles[K_RETENU].clusterCenters())
    seuils = [(centres[i] + centres[i + 1]) / 2 for i in range(K_RETENU - 1)]
    print(f"\nk retenu = {K_RETENU} -> centres {[round(c) for c in centres]}")
    print("Seuils (milieux entre centres) :", [round(s) for s in seuils])
    for i, nom in enumerate(N):
        bas = 0 if i == 0 else round(seuils[i - 1])
        haut = "+" if i == K_RETENU - 1 else f"{round(seuils[i])}"
        print(f"   niveau {i} {nom:13s} : [{bas} ; {haut}[ véh/h")
    C.sauver_json({"centres": centres, "seuils": seuils, "noms": N, "k": K_RETENU}, "seuils_congestion.json")
    resume["seuils"] = seuils
    resume["centres"] = centres

    bucket = Bucketizer(splits=[-float("inf")] + seuils + [float("inf")], inputCol="traffic_volume",
                        outputCol=NIVEAU)
    train = bucket.transform(train).cache()
    test = bucket.transform(test).cache()

    rep = {}
    for nom_ens, d in (("train", train), ("test", test)):
        tot = d.count()
        rep[nom_ens] = {N[int(r[NIVEAU])]: r["count"] / tot for r in d.groupBy(NIVEAU).count().collect()}
        print(f"Répartition des niveaux ({nom_ens}) :", {k: f"{100 * v:.1f} %" for k, v in sorted(rep[nom_ens].items())})
    resume["repartition_niveaux"] = rep
    # équivalence en quantiles (pour situer les seuils dans la distribution)
    resume["seuils_en_percentiles"] = [train.filter(F.col("traffic_volume") < s).count() / train.count()
                                       for s in seuils]

    # Figures K-Means
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot([e["k"] for e in essais], [e["silhouette"] for e in essais], marker="o", color="#2e86c1")
    ax[0].set_xlabel("Nombre de clusters k")
    ax[0].set_ylabel("Score de silhouette")
    ax[0].set_title("Choix de k (silhouette)")
    ax[0].axvline(K_RETENU, ls="--", color="#c0392b")
    ax[1].plot([e["k"] for e in essais], [e["inertie"] for e in essais], marker="o", color="#5d6d7e")
    ax[1].set_xlabel("Nombre de clusters k")
    ax[1].set_ylabel("Inertie intra-cluster (WSSSE)")
    ax[1].set_title("Méthode du coude")
    ax[1].axvline(K_RETENU, ls="--", color="#c0392b")
    sauver_fig("04_choix_k_kmeans.png")

    larg = 200
    hist = (train.withColumn("classe", F.floor(F.col("traffic_volume") / larg) * larg)
            .groupBy("classe", NIVEAU).count().orderBy("classe").toPandas())
    couleurs = ["#27ae60", "#f1c40f", "#e67e22", "#c0392b"]
    plt.figure(figsize=(10, 4))
    for i in range(4):
        h = hist[hist[NIVEAU] == i]
        plt.bar(h.classe, h["count"], width=larg * 0.9, align="edge", color=couleurs[i], label=N[i])
    for s in seuils:
        plt.axvline(s, color="black", ls="--", lw=0.8)
    plt.xlabel("Volume horaire (véh/h)")
    plt.ylabel("Nombre d'heures")
    plt.title("Niveaux de congestion obtenus par K-Means (k = 4)")
    plt.legend()
    sauver_fig("04_niveaux_kmeans.png")

    parh = (train.filter("est_weekend = 0 AND est_ferie = 0").groupBy("heure", NIVEAU).count()
            .toPandas().pivot(index="heure", columns=NIVEAU, values="count").fillna(0))
    parh = parh.div(parh.sum(axis=1), axis=0)
    plt.figure(figsize=(10, 4))
    bas = np.zeros(len(parh))
    for i in range(4):
        vals = parh[float(i)].values if float(i) in parh.columns else np.zeros(len(parh))
        plt.bar(parh.index, vals, bottom=bas, color=couleurs[i], label=N[i])
        bas += vals
    plt.xticks(range(24))
    plt.xlabel("Heure")
    plt.ylabel("Part des heures")
    plt.title("Répartition des niveaux de congestion par heure (jours ouvrés)")
    plt.legend(fontsize=8, loc="upper left")
    sauver_fig("04_niveaux_par_heure.png")

    # ================================================================== 2. Classification
    C.titre("2. Prédiction du niveau de congestion (classification supervisée)")
    resultats = []

    def pipeline_clf(nom, avec_lags=True):
        lin = nom == "Régression logistique"
        etapes, col_feat, _ = etapes_vecteur("clf", avec_lags, lin)
        communs = dict(featuresCol=col_feat, labelCol=NIVEAU, predictionCol=PRED,
                       probabilityCol="proba_niveau", rawPredictionCol="brut_niveau")
        if lin:
            m = LogisticRegression(maxIter=200, regParam=0.01, family="multinomial", **communs)
        elif nom == "Arbre de décision":
            m = DecisionTreeClassifier(maxDepth=10, minInstancesPerNode=5, seed=C.SEED, **communs)
        else:
            m = RandomForestClassifier(numTrees=100, maxDepth=12, featureSubsetStrategy="sqrt",
                                       seed=C.SEED, **communs)
        return Pipeline(stages=etapes + [m]), m

    ajustes = {}
    for nom, lags in [("Régression logistique", True), ("Arbre de décision", True),
                      ("Forêt aléatoire", True), ("Forêt aléatoire", False)]:
        pipe, _ = pipeline_clf(nom, lags)
        t0 = time.time()
        mod = pipe.fit(train)
        duree = time.time() - t0
        m = evaluer(mod.transform(test))
        libelle = f"{nom} ({'B : + lags' if lags else 'A : sans lags'})"
        afficher(libelle, m)
        resultats.append({"modele": libelle, **m, "duree_s": duree})
        ajustes[libelle] = mod

    # Validation croisée temporelle de la forêt aléatoire (jeu B)
    pipe, rf = pipeline_clf("Forêt aléatoire", True)
    grille = ParamGridBuilder().addGrid(rf.maxDepth, [8, 14]).addGrid(rf.numTrees, [60, 120]).build()
    cv = CrossValidator(estimator=pipe, estimatorParamMaps=grille,
                        evaluator=MulticlassClassificationEvaluator(labelCol=NIVEAU, predictionCol=PRED,
                                                                    metricName="f1"),
                        numFolds=3, foldCol="pli", parallelism=2, seed=C.SEED)
    t0 = time.time()
    cv_mod = cv.fit(train)
    duree_cv = time.time() - t0
    essais_cv = []
    for p, f1 in zip(grille, cv_mod.avgMetrics):
        d = {k.name: v for k, v in p.items()}
        essais_cv.append({**d, "f1_cv": f1})
        print(f"  CV forêt : maxDepth={d['maxDepth']:2d} numTrees={d['numTrees']:3d} -> F1 moyen = {f1:.4f}")
    meilleur = cv_mod.bestModel
    rf_best = meilleur.stages[-1]
    pred = meilleur.transform(test).cache()
    m_best = evaluer(pred)
    afficher("Forêt aléatoire optimisée (CV)", m_best)
    resultats.append({"modele": "Forêt aléatoire optimisée (CV)", **m_best, "duree_s": duree_cv})
    resume["validation_croisee"] = {"essais": essais_cv,
                                    "meilleurs_parametres": {"maxDepth": rf_best.getMaxDepth(),
                                                             "numTrees": rf_best.getNumTrees}}
    meilleur.write().overwrite().save(C.MODELE_CLASSIFICATION)
    print(f"Modèle sauvegardé dans {os.path.relpath(C.MODELE_CLASSIFICATION, C.BASE_DIR)}")

    # Approche indirecte : seuils appliqués au volume prédit par la régression
    reg = spark.read.parquet(os.path.join(C.DIR_DONNEES, "predictions_test_regression.parquet"))
    b2 = Bucketizer(splits=[-float("inf")] + seuils + [float("inf")], inputCol="volume_predit",
                    outputCol="niveau_via_regression")
    indirect = b2.transform(test.join(reg.select("ts", "volume_predit"), "ts"))
    m_ind = evaluer(indirect, "niveau_via_regression")
    afficher("Régression (modèle retenu) + seuils", m_ind)
    resultats.append({"modele": "Régression (modèle retenu) + seuils", **m_ind, "duree_s": 0.0})
    resume["resultats"] = resultats

    # ================================================================== 3. Détection binaire
    C.titre("3. Détection des situations de congestion (problème binaire)")
    binaire = (pred.withColumn("proba_congestion", vector_to_array("proba_niveau")[3])
               .withColumn("est_congestion", (F.col(NIVEAU) == 3).cast("double")))
    auc_roc = BinaryClassificationEvaluator(labelCol="est_congestion", rawPredictionCol="proba_congestion",
                                            metricName="areaUnderROC").evaluate(binaire)
    auc_pr = BinaryClassificationEvaluator(labelCol="est_congestion", rawPredictionCol="proba_congestion",
                                           metricName="areaUnderPR").evaluate(binaire)
    print(f"AUC ROC = {auc_roc:.4f} ; AUC précision-rappel = {auc_pr:.4f}")
    seuils_alerte = []
    for s in (0.3, 0.4, 0.5, 0.6):
        r = (binaire.withColumn("alerte", (F.col("proba_congestion") >= s).cast("double"))
             .agg(F.sum(F.col("alerte") * F.col("est_congestion")).alias("vp"),
                  F.sum("alerte").alias("alertes"), F.sum("est_congestion").alias("positifs")).first())
        prec = r.vp / r.alertes if r.alertes else 0.0
        rap = r.vp / r.positifs
        f1 = 2 * prec * rap / (prec + rap) if prec + rap else 0.0
        seuils_alerte.append({"seuil_proba": s, "precision": prec, "rappel": rap, "f1": f1})
        print(f"  seuil d'alerte P(congestion) >= {s:.1f} : précision={prec:.3f} rappel={rap:.3f} F1={f1:.3f}")
    resume["detection_binaire"] = {"auc_roc": auc_roc, "auc_pr": auc_pr, "seuils": seuils_alerte}

    # ================================================================== 4. Figures
    mat = matrice_confusion(pred)
    resume["matrice_confusion_rf_cv"] = mat.tolist()
    norm = mat / mat.sum(axis=1, keepdims=True)
    plt.figure(figsize=(5.8, 4.8))
    plt.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            plt.text(j, i, f"{mat[i, j]}\n({100 * norm[i, j]:.0f} %)", ha="center", va="center",
                     fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    plt.xticks(range(4), N, rotation=20)
    plt.yticks(range(4), N)
    plt.xlabel("Niveau prédit")
    plt.ylabel("Niveau réel")
    plt.title("Matrice de confusion — forêt aléatoire (test)")
    sauver_fig("04_matrice_confusion.png")

    noms_r = [r["modele"] for r in resultats]
    plt.figure(figsize=(10, 4.2))
    x = np.arange(len(noms_r))
    plt.bar(x - 0.2, [r["f1"] for r in resultats], 0.4, label="F1 global (pondéré)", color="#2e86c1")
    plt.bar(x + 0.2, [r["f1_congestion"] for r in resultats], 0.4, label="F1 classe Congestionné",
            color="#c0392b")
    for i, r in enumerate(resultats):
        plt.text(i - 0.2, r["f1"] + 0.003, f"{r['f1']:.3f}", ha="center", fontsize=7)
        plt.text(i + 0.2, r["f1_congestion"] + 0.003, f"{r['f1_congestion']:.3f}", ha="center", fontsize=7)
    plt.xticks(x, [n_.replace(" (", "\n(").replace(" + ", "\n+ ") for n_ in noms_r], fontsize=7)
    plt.ylim(0.8, 1.0)
    plt.ylabel("Score (axe tronqué à 0,8)")
    plt.title("Comparaison des approches de prédiction du niveau de congestion (année de test)")
    plt.legend(fontsize=8, loc="upper left", ncol=2)
    sauver_fig("04_comparaison_classifieurs.png")

    attrs = pred.schema["clf_features"].metadata["ml_attr"]["attrs"]
    noms = [n_ for _, n_ in sorted((a["idx"], a["name"]) for g in attrs.values() for a in g)]
    imp = sorted(zip(noms, rf_best.featureImportances.toArray()), key=lambda x: -x[1])
    print("Importance des variables (forêt) :", [(n_, round(v, 3)) for n_, v in imp[:8]])
    resume["importance_variables_rf"] = imp[:10]

    C.sauver_json(resume, "04_congestion.json")
    C.arreter_spark(spark)


if __name__ == "__main__":
    main()
