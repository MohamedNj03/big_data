"""
Étape 7 — Évaluation du traitement en continu.

Lit les sorties produites par 06_streaming.py et évalue :
  * la complétude : enregistrements reçus, doublons éliminés, événements tardifs
    acceptés ou ignorés par le watermark ;
  * la qualité des prédictions faites « au fil de l'eau » (RMSE, MAE, R², exactitude
    et F1 des niveaux de congestion, qualité des alertes) ;
  * la cohérence batch / streaming : les prédictions du flux doivent être identiques à
    celles du traitement par lots pour les mêmes heures (et les écarts expliqués) ;
  * la cohérence des agrégats fenêtrés avec les observations produites ;
  * les performances : latence de bout en bout, débit, durée des micro-lots.

Sorties : outputs/metriques/07_evaluation_streaming.json, figures 07_*.png
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.sql import functions as F

import config as C
from features import SCHEMA_BRUT


def sauver_fig(nom):
    plt.tight_layout()
    plt.savefig(os.path.join(C.DIR_FIGURES, nom), dpi=130)
    plt.close()
    print(f"  -> figure : outputs/figures/{nom}")


def main():
    spark = C.get_spark("07-Evaluation-Streaming")
    res = {}
    sorties = C.DIR_FLUX_SORTIES
    pred = spark.read.parquet(os.path.join(sorties, "predictions")).cache()
    jour = spark.read.parquet(os.path.join(sorties, "agregats_jour")).orderBy("debut").cache()
    tendance = spark.read.parquet(os.path.join(sorties, "tendance_6h")).orderBy("debut").cache()
    with open(os.path.join(C.DIR_STREAMING, "journal_simulateur.json"), encoding="utf-8") as f:
        journal = json.load(f)
    with open(os.path.join(C.DIR_METRIQUES, "06_streaming_progression.json"), encoding="utf-8") as f:
        progression = json.load(f)

    # ------------------------------------------------------------------ Complétude
    C.titre("1. Complétude du flux")
    recus = spark.read.schema(SCHEMA_BRUT).json(C.DIR_FLUX_ENTREE)
    n_recus = recus.count()
    n_heures_emises = recus.select("date_time").distinct().count()
    n_sortie = pred.count()
    n_ts_sortie = pred.select("ts").distinct().count()
    retards = journal["retards"]
    ts_retard = [r["ts"] for r in retards]
    retard_present = pred.filter(F.date_format("ts", "yyyy-MM-dd HH:mm:ss").isin(ts_retard)) \
        .select(F.date_format("ts", "yyyy-MM-dd HH:mm:ss").alias("t")).collect()
    presents = {r.t for r in retard_present}
    perdus = [r for r in retards if r["ts"] not in presents]
    print(f"Enregistrements reçus          : {n_recus}")
    print(f"Heures distinctes émises       : {n_heures_emises}")
    print(f"Observations en sortie (Q1)    : {n_sortie} (heures distinctes : {n_ts_sortie})")
    print(f"Doublons éliminés              : {n_recus - n_heures_emises}")
    print(f"Heures perdues (trop tardives) : {n_heures_emises - n_ts_sortie}")
    print(f"Heures envoyées en retard      : {len(retards)} -> acceptées : {len(presents)}, "
          f"ignorées (au-delà du watermark) : {len(perdus)}")
    for r in perdus[:10]:
        print(f"    ignorée : {r['ts']} (retard ~{r['retard_heures_approx']} h)")
    res["completude"] = {
        "enregistrements_recus": n_recus, "heures_emises": n_heures_emises,
        "observations_sortie": n_sortie, "heures_distinctes_sortie": n_ts_sortie,
        "doublons_elimines": n_recus - n_heures_emises, "heures_perdues": n_heures_emises - n_ts_sortie,
        "heures_en_retard": len(retards),
        "retards_acceptes": len(presents), "retards_ignores": len(perdus),
        "detail_retards_ignores": perdus,
        "retards_acceptes_par_delai": {}, "retards_ignores_par_delai": {},
    }
    for r in retards:
        cle = "retards_acceptes_par_delai" if r["ts"] in presents else "retards_ignores_par_delai"
        d = res["completude"][cle]
        d[str(r["retard_heures_approx"])] = d.get(str(r["retard_heures_approx"]), 0) + 1
    print("   par délai (h) :", res["completude"]["retards_acceptes_par_delai"], "acceptés /",
          res["completude"]["retards_ignores_par_delai"], "ignorés")
    par_type = {}
    for r in retards:
        t = par_type.setdefault(r.get("type", "?"), {"envoyes": 0, "acceptes": 0, "ignores": 0,
                                                       "retard_min_h": 1e9, "retard_max_h": 0})
        t["envoyes"] += 1
        t["acceptes" if r["ts"] in presents else "ignores"] += 1
        t["retard_min_h"] = min(t["retard_min_h"], r["retard_heures_approx"])
        t["retard_max_h"] = max(t["retard_max_h"], r["retard_heures_approx"])
    res["completude"]["retards_par_type"] = par_type
    print("   par type de retard :", par_type)

    # ------------------------------------------------------------------ Qualité
    C.titre("2. Qualité des prédictions en continu")
    m = {k: RegressionEvaluator(labelCol="traffic_volume", predictionCol="volume_predit", metricName=k)
         .evaluate(pred) for k in ("rmse", "mae", "r2")}
    for col, nom in (("niveau_predit", "classifieur"), ("niveau_via_regression", "regression_seuils")):
        for k in ("accuracy", "f1"):
            m[f"{k}_{nom}"] = MulticlassClassificationEvaluator(
                labelCol="niveau_reel", predictionCol=col, metricName=k).evaluate(pred)
        m[f"rappel_congestion_{nom}"] = MulticlassClassificationEvaluator(
            labelCol="niveau_reel", predictionCol=col, metricName="recallByLabel", metricLabel=3.0).evaluate(pred)
        m[f"precision_congestion_{nom}"] = MulticlassClassificationEvaluator(
            labelCol="niveau_reel", predictionCol=col, metricName="precisionByLabel", metricLabel=3.0).evaluate(pred)
    m["nb_alertes_congestion"] = pred.filter("alerte_congestion = 1").count()
    m["nb_heures_congestion_reelles"] = pred.filter("niveau_reel = 3").count()
    m["nb_anomalies"] = pred.filter("anomalie = 1").count()
    for k, v in m.items():
        print(f"   {k:40s} {v:.4f}" if isinstance(v, float) else f"   {k:40s} {v}")
    res["qualite"] = m

    # ------------------------------------------------------------------ Cohérence batch / streaming
    C.titre("3. Cohérence avec le traitement par lots")
    batch = spark.read.parquet(os.path.join(C.DIR_DONNEES, "predictions_test_regression.parquet")) \
        .select("ts", F.col("volume_predit").alias("predit_batch"))
    comp = pred.join(batch, "ts").withColumn("ecart", F.abs(F.col("volume_predit") - F.col("predit_batch")))
    n_comp = comp.count()
    n_identiques = comp.filter("ecart < 1").count()
    ecart_max = comp.agg(F.max("ecart")).first()[0]
    print(f"Heures comparées : {n_comp} ; prédictions identiques (écart < 1 véh/h) : {n_identiques} "
          f"({100 * n_identiques / n_comp:.1f} %) ; écart maximal : {ecart_max:.1f}")
    # Explication des écarts : en batch on garde la condition météo la plus sévère de chaque
    # heure, en streaming dropDuplicates garde le premier enregistrement reçu.
    meteo_batch = spark.read.parquet(C.PARQUET_PREPARE).select(
        "ts", F.col("weather_main").alias("meteo_batch"), "nb_conditions_meteo")
    ecarts = comp.filter("ecart >= 1").join(meteo_batch, "ts")
    n_ecarts = ecarts.count()
    n_ecarts_meteo = ecarts.filter("weather_main <> meteo_batch").count()
    print(f"Écarts : {n_ecarts} heures, dont {n_ecarts_meteo} où la condition météo retenue diffère "
          f"(doublons à plusieurs conditions : flux = 1er reçu, batch = la plus sévère)")
    diff = ecarts.orderBy(F.desc("ecart")).select("ts", "volume_predit", "predit_batch", "weather_main",
                                                  "meteo_batch", "nb_conditions_meteo").limit(10)
    diff.show(truncate=False)
    res["coherence_batch_streaming"] = {"heures_comparees": n_comp, "identiques": n_identiques,
                                        "ecart_max": ecart_max, "heures_avec_ecart": n_ecarts,
                                        "ecarts_expliques_par_meteo": n_ecarts_meteo,
                                        "exemples_ecarts": [r.asDict() for r in diff.collect()]}

    # ------------------------------------------------------------------ Performances
    C.titre("4. Performances (latence, débit)")
    q = pred.approxQuantile("latence_s", [0.5, 0.95], 0.001)
    lat = pred.agg(F.mean("latence_s"), F.max("latence_s")).first()
    lots = [p for p in progression["predictions"] if p["numInputRows"] > 0]
    durees = [p["triggerExecution_ms"] for p in lots]
    debits = [p["processedRowsPerSecond"] for p in lots if p["processedRowsPerSecond"]]
    duree_moy = float(np.mean(durees)) if durees else float("nan")
    debit_moy = float(np.mean(debits)) if debits else float("nan")
    print(f"Latence (émission -> déclenchement du micro-lot) : moyenne={lat[0]:.2f} s, médiane={q[0]:.2f} s, "
          f"p95={q[1]:.2f} s, max={lat[1]:.2f} s")
    print(f"Micro-lots non vides (Q1) : {len(lots)} ; durée moyenne d'un micro-lot : {duree_moy:.0f} ms ; "
          f"débit moyen : {debit_moy:.0f} lignes/s")
    tardives = sum(p["lignes_tardives_ignorees"] for p in progression["predictions"])
    res["performances"] = {"latence_moyenne_s": lat[0], "latence_mediane_s": q[0], "latence_p95_s": q[1],
                           "latence_max_s": lat[1], "nb_micro_lots_non_vides": len(lots),
                           "duree_moyenne_micro_lot_ms": duree_moy,
                           "debit_moyen_lignes_s": debit_moy,
                           "lignes_ignorees_par_watermark_q1": tardives}

    # ------------------------------------------------------------------ Agrégats
    C.titre("5. Agrégats par fenêtres temporelles")
    print("Fenêtres journalières (tumbling, 1 jour) — premières lignes :")
    jour.show(10, truncate=False)
    print("Fenêtres glissantes (6 h, pas 1 h) — premières lignes :")
    tendance.show(8, truncate=False)
    # Chaque fenêtre journalière émise par Q3 doit compter autant d'heures que Q1 pour ce
    # jour (Q1 et Q3 lisent le flux indépendamment : un retard peut être accepté par l'une
    # et ignoré par l'autre). Les derniers jours ne sont pas encore émis en mode append :
    # leur fenêtre ne se ferme que lorsque le watermark dépasse sa fin.
    q1_jour = pred.groupBy(F.to_date("ts").alias("j")).agg(F.count("*").alias("n_q1"))
    cmp_jour = jour.select(F.to_date("debut").alias("j"), "nb_heures").join(q1_jour, "j", "left")
    n_fen = cmp_jour.count()
    n_fen_coherentes = cmp_jour.filter("nb_heures = n_q1").count()
    n_jours_q1 = q1_jour.count()
    print(f"Fenêtres journalières émises : {n_fen} / {n_jours_q1} jours observés ; "
          f"cohérentes avec Q1 : {n_fen_coherentes} ; non encore émises (fin du flux) : {n_jours_q1 - n_fen}")
    res["agregats"] = {"nb_fenetres_jour": n_fen, "nb_fenetres_6h": tendance.count(),
                       "jours_observes_q1": n_jours_q1, "fenetres_coherentes_avec_q1": n_fen_coherentes,
                       "fenetres_non_emises": n_jours_q1 - n_fen,
                       "jours_plus_congestionnes": [r.asDict() for r in jour.orderBy(
                           F.desc("heures_congestion_reelles")).limit(5).collect()],
                       "jours_plus_anomalies": [r.asDict() for r in jour.orderBy(
                           F.desc("nb_anomalies")).limit(5).collect()]}

    # ------------------------------------------------------------------ Figures
    p = pred.orderBy("ts").select("ts", "traffic_volume", "volume_predit", "alerte_congestion", "anomalie",
                                  "niveau_reel").toPandas()
    fen = p[(p.ts >= "2017-11-13") & (p.ts < "2017-11-27")]
    titre_fen = "13 au 26 novembre 2017, semaine de Thanksgiving"
    if fen.empty:  # simulation plus courte : on affiche les 14 premiers jours disponibles
        debut_fen = p.ts.min()
        fen = p[(p.ts >= debut_fen) & (p.ts < debut_fen + pd.Timedelta(days=14))]
        titre_fen = "14 premiers jours simulés"
    plt.figure(figsize=(12, 4.2))
    plt.plot(fen.ts, fen.traffic_volume, color="black", lw=1, label="Observé (flux)")
    plt.plot(fen.ts, fen.volume_predit, color="#2e86c1", lw=1, label="Prédit en continu")
    al = fen[fen.alerte_congestion == 1]
    plt.scatter(al.ts, al.volume_predit, color="#e67e22", s=10, zorder=3, label="Alerte congestion prévue")
    an = fen[fen.anomalie == 1]
    plt.scatter(an.ts, an.traffic_volume, color="#c0392b", marker="x", s=40, zorder=4, label="Anomalie")
    seuil = C.charger_json("seuils_congestion.json")["seuils"][2]
    plt.axhline(seuil, color="#c0392b", ls="--", lw=0.7, label=f"Seuil congestion ({seuil:.0f})")
    plt.ylabel("Véh/h")
    plt.title(f"Flux temps réel simulé : prédictions et alertes ({titre_fen})")
    plt.legend(fontsize=7, loc="upper left", ncol=3)
    plt.grid(alpha=0.3)
    sauver_fig("07_flux_predictions_alertes.png")

    j = jour.toPandas()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(j.debut, j.heures_congestion_reelles, width=0.8, color="#c0392b", alpha=0.6,
           label="Heures congestionnées (réel)")
    ax.plot(j.debut, j.heures_congestion_prevues, color="#2e4053", marker="o", ms=3,
            label="Heures congestionnées (prévu)")
    ax.set_ylabel("Heures par jour")
    ax2 = ax.twinx()
    ax2.plot(j.debut, j.volume_moyen, color="#27ae60", lw=1, label="Volume moyen journalier")
    ax2.set_ylabel("Volume moyen (véh/h)")
    ax.set_title("Agrégats journaliers calculés en continu (fenêtres tumbling de 1 jour)")
    ax.set_ylim(0, 12.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", ncol=3)
    sauver_fig("07_agregats_journaliers.png")

    t = [x["batchId"] for x in progression["predictions"] if x["numInputRows"] > 0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].bar(t, [x["numInputRows"] for x in lots], color="#85929e")
    ax[0].set_xlabel("Micro-lot")
    ax[0].set_ylabel("Lignes en entrée")
    ax[0].set_title("Lignes traitées par micro-lot (Q1)")
    ax[1].plot(t, [x["triggerExecution_ms"] / 1000 for x in lots], marker="o", ms=3, color="#2e86c1")
    ax[1].set_xlabel("Micro-lot")
    ax[1].set_ylabel("Durée (s)")
    ax[1].set_title("Durée d'exécution des micro-lots (Q1)")
    sauver_fig("07_performances_micro_lots.png")

    C.sauver_json(res, "07_evaluation_streaming.json")
    C.arreter_spark(spark)


if __name__ == "__main__":
    main()
