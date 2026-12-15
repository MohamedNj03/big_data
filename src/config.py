"""
Configuration commune du projet « Prédiction du trafic urbain et détection de la congestion ».

Ce module centralise :
  - les chemins des données, des modèles et des résultats ;
  - les constantes du projet (date de coupure train/test, graine aléatoire, ...) ;
  - la création de la SparkSession ;
  - quelques utilitaires (sauvegarde JSON, affichage de titres).
"""
import json
import os

from pyspark.sql import SparkSession

# --------------------------------------------------------------------------------------
# Environnement d'exécution
# --------------------------------------------------------------------------------------
# Le même code tourne en local (Docker, spark-submit) et sur Databricks. Databricks
# définit toujours la variable DATABRICKS_RUNTIME_VERSION (clusters et serverless).
SUR_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

# --------------------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------------------
# Racine du projet : dossier parent de src/. Sur Databricks, le projet est copié dans un
# Volume Unity Catalog (/Volumes/...) ; la variable PROJET_BASE_DIR permet de forcer
# explicitement la racine si besoin.
BASE_DIR = os.environ.get("PROJET_BASE_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_BRUTES = os.path.join(BASE_DIR, "data", "Metro_Interstate_Traffic_Volume.csv")

DIR_OUT = os.path.join(BASE_DIR, "outputs")
DIR_FIGURES = os.path.join(DIR_OUT, "figures")
DIR_METRIQUES = os.path.join(DIR_OUT, "metriques")
DIR_MODELES = os.path.join(DIR_OUT, "modeles")
DIR_DONNEES = os.path.join(DIR_OUT, "donnees")
DIR_STREAMING = os.path.join(DIR_OUT, "streaming")

# Données préparées (sorties de 02_preparation.py)
PARQUET_PREPARE = os.path.join(DIR_DONNEES, "trafic_prepare.parquet")
# Tables de référence « statiques » réutilisées en streaming (jointures flux / statique)
PARQUET_HISTORIQUE = os.path.join(DIR_DONNEES, "ref_historique_volumes.parquet")
PARQUET_PROFIL = os.path.join(DIR_DONNEES, "ref_profil_hebdomadaire.parquet")
PARQUET_FERIES = os.path.join(DIR_DONNEES, "ref_jours_feries.parquet")
PARQUET_CLIMAT = os.path.join(DIR_DONNEES, "ref_climat_mensuel.parquet")

# Modèles sauvegardés
MODELE_REGRESSION = os.path.join(DIR_MODELES, "regression_volume")
MODELE_CLASSIFICATION = os.path.join(DIR_MODELES, "classification_congestion")

# Répertoires du traitement en continu
DIR_FLUX_ENTREE = os.path.join(DIR_STREAMING, "entree")          # fichiers déposés par le simulateur
DIR_FLUX_SORTIES = os.path.join(DIR_STREAMING, "sorties")        # puits (sinks) parquet
DIR_FLUX_CHECKPOINTS = os.path.join(DIR_STREAMING, "checkpoints")

# --------------------------------------------------------------------------------------
# Constantes du projet
# --------------------------------------------------------------------------------------
SEED = 42
# Découpage temporel : on apprend sur le passé et on teste sur la dernière année
# (01/10/2017 -> 30/09/2018). Ce découpage évite toute fuite d'information du futur.
DATE_COUPURE = "2017-10-01"

# Noms des niveaux de congestion (l'ordre correspond aux indices 0..3)
NOMS_NIVEAUX = ["Fluide", "Modéré", "Dense", "Congestionné"]


def creer_dossiers():
    for d in (DIR_FIGURES, DIR_METRIQUES, DIR_MODELES, DIR_DONNEES, DIR_STREAMING):
        os.makedirs(d, exist_ok=True)


def get_spark(app_name: str, shuffle_partitions: int = 8) -> SparkSession:
    """Crée (ou récupère) une SparkSession locale configurée pour le projet.

    - fuseau horaire UTC : les horodatages du jeu de données sont des heures locales
      « naïves » ; travailler en UTC évite les décalages liés aux changements d'heure
      lors des calculs de décalages horaires (lags) ;
    - peu de partitions de shuffle : le jeu de données est petit (48 204 lignes), la
      valeur par défaut (200) créerait beaucoup de petites tâches inutiles.
    """
    creer_dossiers()
    if SUR_DATABRICKS:
        return _session_databricks(shuffle_partitions)
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.driver.memory", "4g")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _session_databricks(shuffle_partitions: int) -> SparkSession:
    """Session Spark sur Databricks.

    Databricks fournit déjà la session (`spark`) : on la récupère au lieu d'en créer une.
    La mémoire du driver est gérée par la plateforme, et sur le calcul serverless
    certaines options ne sont pas modifiables : chaque réglage est donc appliqué
    « si possible ». Le calcul serverless ne permet pas non plus de mettre les
    DataFrames en cache : `cache()` devient alors sans effet (les données sont relues,
    ce qui ne change pas les résultats, seulement le temps de calcul).
    """
    # Spark ML (validation croisée) a besoin d'un répertoire temporaire dans un Volume
    # Unity Catalog sur le calcul serverless / partagé.
    tmp_ml = os.path.join(DIR_OUT, "tmp_sparkml")
    os.makedirs(tmp_ml, exist_ok=True)
    os.environ.setdefault("SPARKML_TEMP_DFS_PATH", tmp_ml)
    spark = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()
    for cle, valeur in (("spark.sql.session.timeZone", "UTC"),
                        ("spark.sql.shuffle.partitions", str(shuffle_partitions)),
                        ("spark.sql.adaptive.enabled", "true")):
        try:
            spark.conf.set(cle, valeur)
        except Exception:  # option non modifiable sur ce type de calcul
            pass
    _desactiver_cache()
    return spark


def _desactiver_cache():
    classes = []
    from pyspark.sql import DataFrame
    classes.append(DataFrame)
    try:
        from pyspark.sql.connect.dataframe import DataFrame as DataFrameConnect
        classes.append(DataFrameConnect)
    except Exception:
        pass
    for cls in classes:
        cls.cache = lambda self: self


def arreter_spark(spark: SparkSession):
    """Arrête la session en local ; sur Databricks la session appartient au notebook."""
    if not SUR_DATABRICKS:
        spark.stop()


def regler_option(spark: SparkSession, cle: str, valeur: str):
    """Modifie une option Spark si l'environnement le permet."""
    try:
        spark.conf.set(cle, valeur)
    except Exception:
        if not SUR_DATABRICKS:
            raise


def sauver_json(obj, nom_fichier: str):
    creer_dossiers()
    chemin = os.path.join(DIR_METRIQUES, nom_fichier)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    print(f"  -> métriques sauvegardées : {os.path.relpath(chemin, BASE_DIR)}")


def charger_json(nom_fichier: str):
    with open(os.path.join(DIR_METRIQUES, nom_fichier), encoding="utf-8") as f:
        return json.load(f)


def titre(texte: str):
    print("\n" + "=" * 90)
    print(f"  {texte}")
    print("=" * 90)
