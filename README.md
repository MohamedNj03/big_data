# Prédiction du trafic urbain et détection de la congestion en temps réel

Projet Big Data — PySpark, Spark ML et Spark Structured Streaming
Jeu de données : *Metro Interstate Traffic Volume* (UCI Machine Learning Repository, ID 492),
48 204 observations horaires sur l'autoroute I-94 (Minneapolis – Saint Paul), oct. 2012 → sept. 2018.

## Contenu

```
├── data/Metro_Interstate_Traffic_Volume.csv   jeu de données UCI (brut)
├── src/
│   ├── config.py                    chemins, constantes, création de la SparkSession
│   ├── features.py                  nettoyage + caractéristiques communes batch / streaming
│   ├── 00_schema_architecture.py    schéma d'architecture (figure du rapport)
│   ├── 01_exploration.py            analyse exploratoire (EDA)
│   ├── 02_preparation.py            nettoyage, dédoublonnage, caractéristiques, découpage temporel
│   ├── 03_regression.py             prédiction du volume (LR, arbre, forêt, GBT + validation croisée)
│   ├── 04_congestion.py             niveaux de congestion (K-Means) + classification + détection
│   ├── 05_simulateur_flux.py        producteur : rejoue 60 jours de l'année de test comme un flux de fichiers
│   ├── 06_streaming.py              application Structured Streaming (4 requêtes, watermark, modèles)
│   └── 07_evaluation_streaming.py   évaluation du flux (qualité, cohérence, latence, retards)
├── outputs/
│   ├── figures/       graphiques produits par les scripts (utilisés dans le rapport)
│   ├── metriques/     résultats chiffrés au format JSON
│   ├── modeles/       PipelineModel Spark ML sauvegardés (régression, classification)
│   ├── donnees/       données préparées et tables de référence (Parquet)
│   ├── streaming/     entrée du flux, sorties (Parquet), checkpoints
│   └── logs/          journaux d'exécution de chaque étape (écrits par run_all)
├── rapport/Rapport_Projet_Trafic.docx (+ .pdf)
├── presentation/                    slides de soutenance (.pptx + .pdf) et guide de soutenance en derja (.docx + .pdf)
├── databricks/                      notebook d'exécution sur Databricks + archive du code et des données
├── Dockerfile, docker-compose.yml, docker/   environnement d'exécution (image officielle Spark 3.5.3)
└── run_all.ps1 / run_all.sh                  exécution de toute la chaîne
```

## Exécution

### Option 1 — Docker (recommandée : fonctionne à l'identique sous Windows, Linux et macOS)

Prérequis : Docker Desktop démarré, avec au moins 6 Go de mémoire alloués à Docker (le driver
Spark utilise 4 Go, valeur modifiable dans `docker/spark-defaults.conf`). L'image se base sur
l'image officielle `spark:3.5.3-python3`.

Windows PowerShell (environ 30 minutes sur 4 cœurs, un peu plus dans un dossier synchronisé par OneDrive) :
```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```
Linux / macOS / Git Bash :
```bash
./run_all.sh
```

Une étape isolée :
```bash
docker compose run --rm spark spark-submit src/03_regression.py
```

Les scripts doivent être exécutés dans l'ordre 01 → 07 : chaque étape réutilise les sorties de la
précédente (données préparées, modèles, seuils).

### Streaming dans deux terminaux (pour observer l'arrivée des données en direct)

Terminal 1 — lancer d'abord l'application (elle vide l'entrée, les sorties et les checkpoints) :
```bash
docker compose run --rm --name trafic-stream spark spark-submit src/06_streaming.py --duree-max 600
```
Terminal 2 — une fois les requêtes démarrées, lancer le simulateur dans le même conteneur :
```bash
docker exec -it trafic-stream spark-submit src/05_simulateur_flux.py --jours 60 --intervalle 0.5
```
L'application s'arrête après `--duree-max` secondes ; on peut ensuite lancer l'évaluation :
```bash
docker compose run --rm spark spark-submit src/07_evaluation_streaming.py
```

### Option 2 — PySpark installé localement (Linux / macOS)

```bash
pip install -r requirements.txt        # Java 11 ou 17 requis
spark-submit --driver-memory 4g src/01_exploration.py   # puis 02, 03, 04, 06 --avec-simulateur, 07
```
Sous Windows sans Docker, Spark a besoin de `winutils.exe` / `hadoop.dll` (variable `HADOOP_HOME`)
pour écrire des fichiers (Parquet, checkpoints) ; c'est la raison du choix de Docker.

### Option 3 — Databricks (Free Edition, calcul serverless)

Le même code s'exécute sur Databricks sans modifier les traitements : `src/config.py` détecte
la plateforme (variable `DATABRICKS_RUNTIME_VERSION`) et adapte seulement la session Spark et les
chemins.
1. *Workspace → Import* : importer `databricks/Executer_Projet_Databricks.ipynb`.
2. Exécuter la première cellule (création du volume `workspace.default.projet_trafic`).
3. *Catalog → workspace → default → projet_trafic → Upload to this volume* : déposer
   `databricks/projet_databricks.zip` (code + données).
4. *Run all* : le notebook décompresse le projet dans le volume et lance les étapes 00 à 07
   (environ 1 h sur le calcul serverless gratuit), puis affiche les métriques, les alertes et les figures.

Adaptations imposées par le calcul serverless (gérées automatiquement) :
* la session Spark est fournie par la plateforme ; `cache()` est sans effet et Spark ML utilise un
  répertoire temporaire du volume (`SPARKML_TEMP_DFS_PATH`) pour la validation croisée ;
* le déclencheur périodique n'est pas autorisé : les requêtes de streaming sont relancées en boucle
  avec `availableNow` (les checkpoints assurent la continuité) et les alertes Q2 sont écrites en Parquet ;
* la taille d'un modèle est limitée à 100 Mo : la plus grande forêt aléatoire est tronquée à cette
  taille, d'où des métriques très proches mais pas strictement identiques à l'exécution locale.

## Résumé des choix

| Étape | Choix principal |
|---|---|
| Préparation | 1 observation par heure (condition météo la plus sévère), 0 K → moyenne du mois, pluie aberrante plafonnée, jours fériés propagés à la journée ; paramètres de nettoyage estimés sur l'apprentissage |
| Caractéristiques | calendrier (heure, jour, pointe, encodage cyclique), météo, volumes à t-1h, t-2h, t-24h, t-168h obtenus par jointure temporelle |
| Évaluation | découpage temporel : apprentissage jusqu'au 30/09/2017, test sur la dernière année ; validation croisée par blocs annuels |
| Régression | baselines + régression linéaire, arbre, forêt aléatoire, GBT (Pipeline Spark ML) ; modèle retenu par validation croisée |
| Congestion | 4 niveaux définis par K-Means (silhouette), prédits par classification (forêt aléatoire) ; anomalies = résidus > 3σ (σ calibré hors échantillon) |
| Streaming | source fichiers, dédoublonnage avec watermark (12 h), jointures flux/statique, modèles sauvegardés, fenêtres fixes et glissantes, puits Parquet + console, checkpoints |
