"""
Ingénierie des caractéristiques partagée entre le traitement par lots (batch) et le
traitement en continu (Structured Streaming).

Principe important : toutes les transformations ci-dessous sont des opérations
« ligne à ligne » ou des jointures avec des tables statiques. Elles fonctionnent donc
à l'identique sur un DataFrame statique et sur un DataFrame de streaming (cf. cours :
« le code ne change pas entre batch et streaming »). Cela garantit que le modèle reçoit
en production exactement les mêmes caractéristiques que pendant l'apprentissage.
"""
import math

from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

# --------------------------------------------------------------------------------------
# Schéma des observations brutes (identique au CSV UCI). Il est imposé à la lecture en
# streaming car Structured Streaming n'infère pas le schéma des sources fichiers.
# --------------------------------------------------------------------------------------
SCHEMA_BRUT = StructType([
    StructField("holiday", StringType()),
    StructField("temp", DoubleType()),
    StructField("rain_1h", DoubleType()),
    StructField("snow_1h", DoubleType()),
    StructField("clouds_all", DoubleType()),
    StructField("weather_main", StringType()),
    StructField("weather_description", StringType()),
    StructField("date_time", StringType()),
    StructField("traffic_volume", DoubleType()),
])

# Gravité des conditions météo : utilisée pour choisir UNE observation par heure lorsque
# plusieurs conditions météo sont enregistrées pour la même heure (doublons du jeu UCI).
GRAVITE_METEO = {
    "Squall": 9, "Thunderstorm": 8, "Snow": 7, "Rain": 6, "Drizzle": 5,
    "Fog": 4, "Smoke": 3, "Mist": 3, "Haze": 3, "Clouds": 1, "Clear": 0,
}

# Décalages temporels (en heures) utilisés comme variables explicatives
LAGS = {"lag_1h": 1, "lag_2h": 2, "lag_24h": 24, "lag_168h": 168}

FEATURES_CALENDRIER = [
    "heure", "jour_semaine", "mois", "est_weekend", "est_ferie", "heure_pointe",
    "heure_sin", "heure_cos", "jour_sin", "jour_cos",
]
FEATURES_METEO = ["temp_c", "rain_1h", "snow_1h", "clouds_all"]
FEATURES_LAGS = list(LAGS.keys())


# --------------------------------------------------------------------------------------
# Nettoyage
# --------------------------------------------------------------------------------------
def colonne_gravite(col_meteo: str = "weather_main"):
    expr = F.lit(2)  # valeur par défaut pour une catégorie inconnue
    for nom, g in GRAVITE_METEO.items():
        expr = F.when(F.col(col_meteo) == nom, F.lit(g)).otherwise(expr)
    return expr


def nettoyer(df: DataFrame, climat: DataFrame, pluie_max: float) -> DataFrame:
    """Nettoie les observations brutes.

    - date_time -> horodatage `ts` (un enregistrement sans horodatage valide est écarté) ;
    - température : Kelvin -> Celsius ; les valeurs à 0 K (capteur défaillant) ou
      absentes sont remplacées par la température moyenne du mois (table `climat`) ;
    - précipitations : la valeur aberrante (9 831 mm/h) est plafonnée à `pluie_max`
      (maximum plausible observé sur la période d'apprentissage) ; une mesure de pluie
      ou de neige absente est considérée comme nulle ;
    - volume converti en double (variable cible).
    Ces règles protègent aussi le flux temps réel contre des messages incomplets.
    """
    df = df.withColumn("ts", F.to_timestamp(F.col("date_time").cast("string")))
    df = df.filter(F.col("ts").isNotNull())
    df = df.withColumn("mois", F.month("ts"))
    df = df.join(F.broadcast(climat), on="mois", how="left")
    temp_absente_ou_invalide = F.col("temp").isNull() | (F.col("temp") < 200)
    pluie = F.coalesce(F.col("rain_1h").cast("double"), F.lit(0.0))
    df = (
        df.withColumn("temp_invalide", temp_absente_ou_invalide.cast("int"))
        .withColumn(
            "temp_c",
            F.when(temp_absente_ou_invalide, F.col("temp_moy_mois"))
            .otherwise(F.round(F.col("temp") - 273.15, 2)),
        )
        .withColumn("rain_1h", F.when(pluie > pluie_max, F.lit(float(pluie_max))).otherwise(pluie))
        .withColumn("snow_1h", F.coalesce(F.col("snow_1h").cast("double"), F.lit(0.0)))
        .withColumn("clouds_all", F.col("clouds_all").cast("double"))
        .withColumn("traffic_volume", F.col("traffic_volume").cast("double"))
        .drop("temp_moy_mois")
    )
    return df


# --------------------------------------------------------------------------------------
# Caractéristiques calendaires
# --------------------------------------------------------------------------------------
def ajouter_calendrier(df: DataFrame, feries: DataFrame) -> DataFrame:
    """Ajoute les variables calendaires.

    `feries` contient la liste des dates fériées (colonne `date`). Dans le jeu UCI, le nom
    du jour férié n'est renseigné que pour l'observation de minuit : on propage donc
    l'information à toute la journée via cette table.
    """
    df = (
        df.withColumn("date", F.to_date("ts"))
        .withColumn("heure", F.hour("ts"))
        .withColumn("jour_semaine", F.dayofweek("ts"))  # 1 = dimanche ... 7 = samedi
        .withColumn("mois", F.month("ts"))
        .withColumn("annee", F.year("ts"))
    )
    df = df.join(F.broadcast(feries.select("date", F.lit(1).alias("_ferie"))), on="date", how="left")
    df = (
        df.withColumn("est_ferie", F.coalesce(F.col("_ferie"), F.lit(0)))
        .drop("_ferie")
        .withColumn("est_weekend", F.col("jour_semaine").isin(1, 7).cast("int"))
        .withColumn(
            "heure_pointe",
            ((F.col("est_weekend") == 0) & (F.col("est_ferie") == 0)
             & (F.col("heure").between(6, 8) | F.col("heure").between(15, 18))).cast("int"),
        )
        # encodage cyclique : 23h et 0h sont proches, dimanche et samedi aussi
        .withColumn("heure_sin", F.sin(2 * math.pi * F.col("heure") / 24))
        .withColumn("heure_cos", F.cos(2 * math.pi * F.col("heure") / 24))
        .withColumn("jour_sin", F.sin(2 * math.pi * (F.col("jour_semaine") - 1) / 7))
        .withColumn("jour_cos", F.cos(2 * math.pi * (F.col("jour_semaine") - 1) / 7))
    )
    return df


# --------------------------------------------------------------------------------------
# Variables retardées (lags)
# --------------------------------------------------------------------------------------
def ajouter_lags(df: DataFrame, historique: DataFrame, profil: DataFrame) -> DataFrame:
    """Ajoute le volume observé 1 h, 2 h, 24 h et 168 h (une semaine) auparavant.

    Les lags sont calculés par JOINTURE sur l'horodatage décalé (et non par simple
    décalage de lignes) car la série comporte des heures manquantes : un décalage de
    lignes donnerait une valeur fausse après un trou.

    `historique` : (ts, traffic_volume) des observations archivées.
    `profil`     : volume moyen par (jour_semaine, heure) calculé sur l'apprentissage.
    Lorsqu'une observation passée est absente, le lag est imputé par le profil moyen de
    l'heure correspondante ; le nombre de lags imputés est conservé (`nb_lags_imputes`).
    """
    hist = historique.select(F.col("ts").alias("_ts_h"), F.col("traffic_volume").alias("_v_h"))
    prof = profil.select(
        F.col("jour_semaine").alias("_j_p"), F.col("heure").alias("_h_p"), F.col("volume_profil").alias("_v_p")
    )
    df = df.withColumn("nb_lags_imputes", F.lit(0))
    for nom, k in LAGS.items():
        cle = f"_cle_{nom}"
        df = df.withColumn(cle, F.col("ts") - F.expr(f"INTERVAL {k} HOURS"))
        h = hist.toDF(f"_ts_{nom}", f"_v_{nom}")
        df = df.join(F.broadcast(h), df[cle] == h[f"_ts_{nom}"], "left")
        p = prof.toDF(f"_j_{nom}", f"_h_{nom}", f"_p_{nom}")
        df = df.join(
            F.broadcast(p),
            (F.dayofweek(df[cle]) == p[f"_j_{nom}"]) & (F.hour(df[cle]) == p[f"_h_{nom}"]),
            "left",
        )
        df = df.withColumn(nom, F.coalesce(F.col(f"_v_{nom}"), F.col(f"_p_{nom}")).cast("double"))
        df = df.withColumn("nb_lags_imputes",
                           F.col("nb_lags_imputes") + F.col(f"_v_{nom}").isNull().cast("int"))
        df = df.drop(cle, f"_ts_{nom}", f"_v_{nom}", f"_j_{nom}", f"_h_{nom}", f"_p_{nom}")
    return df


# --------------------------------------------------------------------------------------
# Étapes Spark ML de préparation du vecteur de caractéristiques
# --------------------------------------------------------------------------------------
def etapes_vecteur(prefixe: str, avec_lags: bool, lineaire: bool):
    """Construit les étapes (Transformers/Estimators) qui produisent le vecteur
    `<prefixe>_features` à partir des colonnes préparées.

    - `weather_main` (catégorielle) : StringIndexer puis OneHotEncoder ;
    - modèles linéaires : l'heure et le jour sont aussi encodés en one-hot (une
      relation linéaire avec l'heure brute n'a pas de sens) et les variables sont
      standardisées (StandardScaler) ;
    - modèles à base d'arbres : les variables numériques sont utilisées telles quelles.

    Le préfixe garantit des noms de colonnes uniques lorsque plusieurs modèles sont
    appliqués successivement au même flux.
    """
    p = prefixe
    etapes = [
        StringIndexer(inputCol="weather_main", outputCol=f"{p}_meteo_idx", handleInvalid="keep"),
    ]
    entrees_ohe = [f"{p}_meteo_idx"]
    sorties_ohe = [f"{p}_meteo_ohe"]
    numeriques = FEATURES_CALENDRIER + FEATURES_METEO + (FEATURES_LAGS if avec_lags else [])
    if lineaire:
        entrees_ohe += ["heure", "jour_semaine"]
        sorties_ohe += [f"{p}_heure_ohe", f"{p}_jour_ohe"]
        numeriques = [c for c in numeriques if c not in ("heure", "jour_semaine")]
    etapes.append(OneHotEncoder(inputCols=entrees_ohe, outputCols=sorties_ohe, handleInvalid="keep"))
    assembleur = VectorAssembler(
        inputCols=numeriques + sorties_ohe,
        outputCol=f"{p}_features_bruts" if lineaire else f"{p}_features",
        handleInvalid="keep",
    )
    etapes.append(assembleur)
    if lineaire:
        etapes.append(StandardScaler(inputCol=f"{p}_features_bruts", outputCol=f"{p}_features",
                                     withMean=False, withStd=True))
    noms_features = numeriques + sorties_ohe
    return etapes, f"{p}_features", noms_features
