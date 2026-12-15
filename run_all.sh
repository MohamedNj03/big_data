#!/usr/bin/env bash
# Exécute toute la chaîne du projet dans le conteneur Docker (Linux / macOS / Git Bash).
# La sortie de chaque étape est affichée et enregistrée dans outputs/logs/.
# Durée totale : environ 30 minutes sur une machine à 4 cœurs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs/logs

lancer() {
  local nom=$1
  shift
  echo
  echo ">>> $*"
  "$@" 2>&1 | tee "outputs/logs/${nom}.log"
}

EXEC=(docker compose run --rm -T spark)   # -T : pas de pseudo-terminal (compatible Git Bash / CI)
lancer 00_build docker compose build
lancer 00_schema_architecture "${EXEC[@]}" python3 src/00_schema_architecture.py
lancer 01_exploration "${EXEC[@]}" spark-submit src/01_exploration.py
lancer 02_preparation "${EXEC[@]}" spark-submit src/02_preparation.py
lancer 03_regression "${EXEC[@]}" spark-submit src/03_regression.py
lancer 04_congestion "${EXEC[@]}" spark-submit src/04_congestion.py
lancer 06_streaming "${EXEC[@]}" spark-submit src/06_streaming.py --avec-simulateur --jours 60 --intervalle 0.5
lancer 07_evaluation_streaming "${EXEC[@]}" spark-submit src/07_evaluation_streaming.py
echo
echo "Terminé : résultats dans outputs/ (figures, metriques, modeles, streaming, logs)"
