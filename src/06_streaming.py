"""
Étape 6 — Traitement en continu avec Spark Structured Streaming.

Architecture :

   simulateur  --(fichiers JSON)-->  SOURCE fichiers  -->  nettoyage + dédoublonnage
                                                           (watermark 12 h)
                                                     -->  enrichissement (jointures flux /
                                                           tables statiques : fériés, climat,
                                                           historique des volumes, profil)
                                                     -->  modèles Spark ML sauvegardés
                                                           (régression + classification)
                                                     -->  niveaux, alertes, anomalies
   Requêtes (sinks) :
     Q1 « predictions »   : chaque observation enrichie -> Parquet (mode append)
     Q2 « alertes »       : congestion prévue ou anomalie -> console (mode append)
     Q3 « agregats_jour » : fenêtres fixes (tumbling) de 1 jour -> Parquet (append + watermark)
     Q4 « tendance_6h »   : fenêtres glissantes 6 h / pas 1 h -> Parquet (append + watermark)
   Déclencheur : toutes les 5 secondes (micro-lots). Chaque requête a son checkpoint
   (tolérance aux pannes, reprise exactement une fois).

Exécution :
   spark-submit src/06_streaming.py --avec-simulateur            (tout-en-un)
 ou, dans deux terminaux (lancer d'abord l'application, puis le simulateur) :
   spark-submit src/06_streaming.py --duree-max 600
   spark-submit src/05_simulateur_flux.py

Sur Databricks (calcul serverless) : le déclencheur périodique (processingTime) n'est pas
autorisé. Les mêmes requêtes sont alors relancées en boucle avec le déclencheur
« availableNow » : chaque passage traite tous les fichiers arrivés depuis le précédent
(par micro-lots de 10 fichiers) puis s'arrête ; les checkpoints assurent la reprise
exacte d'un passage à l'autre (état des fenêtres, watermark, fichiers déjà lus). La
sortie console n'étant pas visible sur serverless, Q2 écrit les alertes en Parquet.
"""
import argparse
import importlib.util
import json
import os
import shutil
import threading
import time

from pyspark.ml import PipelineModel
from pyspark.ml.feature import Bucketizer
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

import config as C
from features import SCHEMA_BRUT, ajouter_calendrier, ajouter_lags, nettoyer

SCHEMA_FLUX = StructType(SCHEMA_BRUT.fields + [StructField("ts_emission", StringType())])
WATERMARK = "12 hours"
DECLENCHEUR = "5 seconds"


def charger_simulateur():
    spec = importlib.util.spec_from_file_location(
        "simulateur", os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_simulateur_flux.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def construire_flux(spark):
    """Construit le DataFrame de streaming enrichi (sans le démarrer)."""
    # ---------------------------------------------------------------- tables statiques
    climat = spark.read.parquet(C.PARQUET_CLIMAT).cache()
    feries = spark.read.parquet(C.PARQUET_FERIES).cache()
    historique = spark.read.parquet(C.PARQUET_HISTORIQUE).cache()
    profil = spark.read.parquet(C.PARQUET_PROFIL).cache()
    pluie_max = C.charger_json("02_preparation.json")["plafond_pluie_mm_h"]
    seuils = C.charger_json("seuils_congestion.json")["seuils"]
    sigma = {int(h): s for h, s in C.charger_json("seuils_anomalie.json").items()}

    modele_reg = PipelineModel.load(C.MODELE_REGRESSION)
    modele_clf = PipelineModel.load(C.MODELE_CLASSIFICATION)

    # ---------------------------------------------------------------- source
    brut = (spark.readStream.schema(SCHEMA_FLUX)
            .option("maxFilesPerTrigger", 10)         # au plus 10 fichiers (~60 h) par micro-lot
            .json(C.DIR_FLUX_ENTREE))

    # ---------------------------------------------------------------- nettoyage
    obs = nettoyer(brut, climat, pluie_max)
    # Watermark : on accepte des données jusqu'à 12 h de retard (temps d'événement) ;
    # au-delà elles sont ignorées et l'état associé est libéré.
    obs = obs.withWatermark("ts", WATERMARK).dropDuplicates(["ts"])

    # ---------------------------------------------------------------- enrichissement
    obs = ajouter_calendrier(obs, feries)
    obs = ajouter_lags(obs, historique, profil)

    # ---------------------------------------------------------------- modèles
    obs = modele_reg.transform(obs)
    obs = obs.withColumn("volume_predit", F.greatest(F.lit(0.0), F.col("volume_predit")))  # volume >= 0
    obs = modele_clf.transform(obs)
    splits = [-float("inf")] + seuils + [float("inf")]
    obs = Bucketizer(splits=splits, inputCol="traffic_volume", outputCol="niveau_reel").transform(obs)
    obs = Bucketizer(splits=splits, inputCol="volume_predit", outputCol="niveau_via_regression").transform(obs)

    # Tables de correspondance sous forme de tableaux indexés (niveau -> libellé, heure -> sigma)
    noms = F.array(*[F.lit(n) for n in C.NOMS_NIVEAUX])
    sigmas = F.array(*[F.lit(float(sigma[h])) for h in range(24)])
    obs = (obs
           .withColumn("residu", F.col("traffic_volume") - F.col("volume_predit"))
           .withColumn("score_anomalie", F.col("residu") / F.element_at(sigmas, F.col("heure") + 1))
           .withColumn("anomalie", (F.abs("score_anomalie") > 3).cast("int"))
           .withColumn("alerte_congestion", (F.col("niveau_predit") == 3).cast("int"))
           .withColumn("libelle_predit", F.element_at(noms, F.col("niveau_predit").cast("int") + 1))
           .withColumn("libelle_reel", F.element_at(noms, F.col("niveau_reel").cast("int") + 1))
           # latence : délai entre l'émission du fichier par le simulateur et le
           # déclenchement du micro-lot qui le traite (current_timestamp = début du lot)
           .withColumn("ts_traitement", F.current_timestamp())
           .withColumn("latence_s", F.col("ts_traitement").cast("double")
                       - F.to_timestamp("ts_emission").cast("double")))

    return obs.select(
        "ts", "date", "heure", "jour_semaine", "est_ferie", "weather_main", "temp_c", "snow_1h",
        "lag_1h", "lag_24h", "lag_168h", "nb_lags_imputes",
        "traffic_volume", F.round("volume_predit", 1).alias("volume_predit"), "residu", "score_anomalie",
        "anomalie", "niveau_reel", "niveau_predit", "niveau_via_regression", "libelle_reel", "libelle_predit",
        "alerte_congestion", "ts_emission", "ts_traitement", "latence_s",
    )


def demarrer_requetes(flux, disponible=False):
    """Démarre les 4 requêtes (puits) sur le flux enrichi.

    disponible=False : déclencheur périodique (micro-lot toutes les 5 s), exécution continue.
    disponible=True  : déclencheur « availableNow » (Databricks serverless) : la requête
                       traite les fichiers disponibles puis s'arrête.
    """
    def sortie(nom):
        return os.path.join(C.DIR_FLUX_SORTIES, nom)

    def ckpt(nom):
        return os.path.join(C.DIR_FLUX_CHECKPOINTS, nom)

    def declencher(w):
        return w.trigger(availableNow=True) if disponible else w.trigger(processingTime=DECLENCHEUR)

    # Q1 — observations enrichies (puits fichiers Parquet)
    q1 = declencher(flux.writeStream.queryName("predictions").format("parquet").outputMode("append")
                    .option("path", sortie("predictions"))
                    .option("checkpointLocation", ckpt("predictions"))).start()

    # Q2 — alertes temps réel (puits console ; Parquet sur Databricks)
    alertes = (flux.filter("alerte_congestion = 1 OR anomalie = 1")
               .select("ts", "traffic_volume", "volume_predit", "libelle_predit", "libelle_reel",
                       F.round("score_anomalie", 1).alias("score_anomalie"), "anomalie", "weather_main"))
    w2 = alertes.writeStream.queryName("alertes").outputMode("append") \
        .option("checkpointLocation", ckpt("alertes"))
    if C.SUR_DATABRICKS:
        w2 = w2.format("parquet").option("path", sortie("alertes"))
    else:
        w2 = w2.format("console").option("truncate", False).option("numRows", 15)
    q2 = declencher(w2).start()

    # Q3 — agrégats journaliers (fenêtre fixe / tumbling)
    jour = (flux.groupBy(F.window("ts", "1 day").alias("fenetre"))
            .agg(F.count("*").alias("nb_heures"),
                 F.round(F.avg("traffic_volume"), 1).alias("volume_moyen"),
                 F.max("traffic_volume").alias("volume_max"),
                 F.sum("traffic_volume").alias("volume_total"),
                 F.sum((F.col("niveau_reel") == 3).cast("int")).alias("heures_congestion_reelles"),
                 F.sum("alerte_congestion").alias("heures_congestion_prevues"),
                 F.sum("anomalie").alias("nb_anomalies"),
                 F.round(F.avg(F.abs("residu")), 1).alias("mae"))
            .select(F.col("fenetre.start").alias("debut"), F.col("fenetre.end").alias("fin"), "*")
            .drop("fenetre"))
    q3 = declencher(jour.writeStream.queryName("agregats_jour").format("parquet").outputMode("append")
                    .option("path", sortie("agregats_jour"))
                    .option("checkpointLocation", ckpt("agregats_jour"))).start()

    # Q4 — tendance sur fenêtres glissantes de 6 h (pas de 1 h)
    tendance = (flux.groupBy(F.window("ts", "6 hours", "1 hour").alias("fenetre"))
                .agg(F.count("*").alias("nb_heures"),
                     F.round(F.avg("traffic_volume"), 1).alias("volume_moyen_6h"),
                     F.round(F.avg("volume_predit"), 1).alias("volume_predit_moyen_6h"),
                     F.max("niveau_reel").alias("niveau_max"))
                .select(F.col("fenetre.start").alias("debut"), F.col("fenetre.end").alias("fin"), "*")
                .drop("fenetre"))
    q4 = declencher(tendance.writeStream.queryName("tendance_6h").format("parquet").outputMode("append")
                    .option("path", sortie("tendance_6h"))
                    .option("checkpointLocation", ckpt("tendance_6h"))).start()
    return [q1, q2, q3, q4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--avec-simulateur", action="store_true", help="lance le simulateur dans un thread")
    p.add_argument("--jours", type=int, default=60)
    p.add_argument("--intervalle", type=float, default=0.5)
    p.add_argument("--duree-max", type=int, default=900, help="durée maximale en secondes")
    a = p.parse_args()

    spark = C.get_spark("06-Streaming", shuffle_partitions=4)
    # L'exécution adaptative (AQE) ne s'applique pas aux requêtes de streaming : on la
    # désactive explicitement pour éviter un avertissement à chaque requête.
    C.regler_option(spark, "spark.sql.adaptive.enabled", "false")
    C.titre("Traitement en continu — Spark Structured Streaming")

    # Repart d'un état propre (entrée, sorties et checkpoints) pour une démonstration
    # reproductible. En mode « deux terminaux », lancer ce script AVANT le simulateur.
    for d in (C.DIR_FLUX_ENTREE, C.DIR_FLUX_SORTIES, C.DIR_FLUX_CHECKPOINTS):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(C.DIR_FLUX_ENTREE, exist_ok=True)

    flux = construire_flux(spark)
    print("Schéma du flux enrichi :")
    flux.printSchema()

    simulateur = None
    if a.avec_simulateur:
        sim = charger_simulateur()
        simulateur = threading.Thread(target=sim.simuler,
                                      kwargs=dict(jours=a.jours, intervalle=a.intervalle, reinitialiser=False),
                                      daemon=True)

    # Suivi de la progression (métriques de chaque micro-lot)
    noms = ["predictions", "alertes", "agregats_jour", "tendance_6h"]
    progression = {n: [] for n in noms}
    vus = {n: set() for n in noms}
    toutes = []          # toutes les requêtes lancées (plusieurs passages sur Databricks)
    t0 = time.time()

    def en_dict(pr):
        # PySpark local renvoie de simples dictionnaires ; Spark Connect (Databricks) renvoie
        # des objets StreamingQueryProgress dont seule la forme JSON (str) contient tous les
        # champs (numInputRows, eventTime, stateOperators...).
        d = pr
        if type(pr) is not dict:
            for texte in (getattr(pr, "json", None), str(pr)):
                if callable(texte):
                    texte = texte()
                if isinstance(texte, str):
                    try:
                        d = json.loads(texte)
                        break
                    except ValueError:
                        pass
        # Totaux du micro-lot recalculés à partir des sources si besoin (même règle que Spark)
        sources = d.get("sources") or []
        for cle in ("numInputRows", "inputRowsPerSecond", "processedRowsPerSecond"):
            if d.get(cle) is None and sources:
                d[cle] = sum((s.get(cle) or 0) for s in sources)
        return d

    def collecter():
        for q in toutes:
            for pr in map(en_dict, q.recentProgress):
                if pr["batchId"] in vus[q.name] or pr.get("numInputRows") is None:
                    continue
                vus[q.name].add(pr["batchId"])
                progression[q.name].append({
                    "batchId": pr["batchId"], "horodatage": pr["timestamp"],
                    "numInputRows": pr["numInputRows"],
                    "inputRowsPerSecond": pr.get("inputRowsPerSecond"),
                    "processedRowsPerSecond": pr.get("processedRowsPerSecond"),
                    "triggerExecution_ms": pr["durationMs"].get("triggerExecution"),
                    "watermark": pr.get("eventTime", {}).get("watermark"),
                    "lignes_etat": sum(o.get("numRowsTotal", 0) for o in pr.get("stateOperators", [])),
                    "lignes_tardives_ignorees": sum(o.get("numRowsDroppedByWatermark", 0)
                                                    for o in pr.get("stateOperators", [])),
                })

    def verifier(requetes):
        for q in requetes:
            if q.exception():
                raise RuntimeError(f"Requête {q.name} en échec : {q.exception()}")

    fin_normale = False
    try:
        if C.SUR_DATABRICKS:
            # Passages successifs « availableNow » tant que le simulateur produit des fichiers
            if simulateur is not None:
                simulateur.start()
            passage = 0
            while True:
                actif = simulateur is not None and simulateur.is_alive()
                passage += 1
                requetes = demarrer_requetes(flux, disponible=True)
                toutes.extend(requetes)
                for q in requetes:
                    q.awaitTermination()
                verifier(requetes)
                collecter()
                n = sum(p["numInputRows"] for p in progression["predictions"])
                print(f"[suivi] passage {passage:3d}  t={time.time() - t0:5.0f}s  "
                      f"lignes lues au total={n}")
                if not actif:
                    fin_normale = simulateur is not None
                    break
                if time.time() - t0 > a.duree_max:
                    break
                time.sleep(5)
        else:
            requetes = demarrer_requetes(flux, disponible=False)
            toutes.extend(requetes)
            print("Requêtes démarrées :", [q.name for q in requetes])
            if simulateur is not None:
                simulateur.start()
            q1 = requetes[0]
            while time.time() - t0 < a.duree_max:
                time.sleep(5)
                collecter()
                verifier(requetes)
                dernier = q1.lastProgress
                if dernier:
                    print(f"[suivi] t={time.time() - t0:5.0f}s  lot={dernier['batchId']:4d}  "
                          f"lignes={dernier['numInputRows']:4d}  watermark={dernier.get('eventTime', {}).get('watermark')}")
                if simulateur is not None and not simulateur.is_alive():
                    print("Simulateur terminé : traitement des dernières données...")
                    for q in requetes:
                        q.processAllAvailable()
                    fin_normale = True
                    break
        if simulateur is not None and not fin_normale:
            print("ATTENTION : durée maximale atteinte avant la fin de la simulation -> résultats "
                  "partiels (augmenter --duree-max).")
    finally:
        collecter()
        for q in toutes:
            if q.isActive:
                q.stop()
        with open(os.path.join(C.DIR_METRIQUES, "06_streaming_progression.json"), "w", encoding="utf-8") as f:
            json.dump(progression, f, ensure_ascii=False, indent=2)
        print("Progression enregistrée dans outputs/metriques/06_streaming_progression.json")
        C.arreter_spark(spark)


if __name__ == "__main__":
    main()
