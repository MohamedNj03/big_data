"""
Étape 5 — Simulateur de flux temps réel (producteur).

Rejoue les observations BRUTES de la période de test (à partir du 01/10/2017) comme si
elles étaient émises en continu par les capteurs de l'autoroute :
  * les observations sont regroupées en petits lots de `--heures-par-fichier` heures ;
  * chaque lot est écrit sous forme d'un fichier JSON (une observation par ligne) dans
    outputs/streaming/entree/, un fichier toutes les `--intervalle` secondes ;
  * l'écriture est ATOMIQUE (fichier temporaire puis renommage) pour que Spark ne lise
    jamais un fichier à moitié écrit (exigence de la source « fichiers ») ;
  * les doublons du jeu brut sont conservés (le flux doit les éliminer) ;
  * une fraction `--taux-retard` des heures est volontairement envoyée en RETARD afin de
    tester la gestion des événements tardifs (watermark) : la moitié avec un léger retard
    (1 à 4 lots, soit 6 à 24 h : réseau lent), l'autre moitié avec un très fort retard
    (20 à 40 lots, soit 5 à 10 jours : capteur qui renvoie ses données après une panne) ;
  * chaque enregistrement reçoit un horodatage d'émission `ts_emission` qui permet de
    mesurer la latence ;
  * les noms de fichiers contiennent un identifiant d'exécution : une nouvelle simulation
    ne réécrit jamais un fichier déjà lu par Spark (la source « fichiers » ignore un
    chemin déjà traité).

Utilisation autonome (dans un second terminal, APRÈS avoir lancé 06_streaming.py) :
    spark-submit src/05_simulateur_flux.py --jours 60 --intervalle 0.5
Le script peut aussi être lancé automatiquement par 06_streaming.py (--avec-simulateur).
"""
import argparse
import csv
import json
import os
import random
import shutil
import time
from collections import defaultdict
from datetime import datetime, timedelta

import config as C

FORMAT = "%Y-%m-%d %H:%M:%S"


def preparer_repertoires(reinitialiser: bool):
    if reinitialiser and os.path.exists(C.DIR_FLUX_ENTREE):
        shutil.rmtree(C.DIR_FLUX_ENTREE)
    os.makedirs(C.DIR_FLUX_ENTREE, exist_ok=True)
    os.makedirs(os.path.join(C.DIR_STREAMING, "tmp"), exist_ok=True)


def simuler(debut=C.DATE_COUPURE, jours=60, heures_par_fichier=6, intervalle=0.5, taux_retard=0.03,
            seed=C.SEED, reinitialiser=False, verbeux=True):
    random.seed(seed)
    preparer_repertoires(reinitialiser)
    t_debut = datetime.strptime(debut, "%Y-%m-%d")
    t_fin = t_debut + timedelta(days=jours)

    # 1. Lecture des observations brutes de la période simulée
    par_heure = defaultdict(list)
    with open(C.DATA_BRUTES, newline="", encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            ts = datetime.strptime(ligne["date_time"], FORMAT)
            if t_debut <= ts < t_fin:
                par_heure[ts].append(ligne)

    # 2. Affectation de chaque heure à un lot (avec retards aléatoires)
    lots = defaultdict(list)
    retards = []
    for ts in sorted(par_heure):
        lot = int((ts - t_debut).total_seconds() // 3600) // heures_par_fichier
        if random.random() < taux_retard:
            leger = random.random() < 0.5
            decalage = random.randint(1, 4) if leger else random.randint(20, 40)
            retards.append({"ts": ts.strftime(FORMAT), "type": "léger" if leger else "fort",
                            "retard_lots": decalage,
                            "retard_heures_approx": decalage * heures_par_fichier})
            lot += decalage
        lots[lot].extend(par_heure[ts])

    nb_lignes = sum(len(v) for v in lots.values())
    if verbeux:
        print(f"[simulateur] {len(par_heure)} heures / {nb_lignes} enregistrements bruts "
              f"({debut} + {jours} j) -> {len(lots)} fichiers ; {len(retards)} heures envoyées en retard")

    journal = {"debut": debut, "jours": jours, "heures_par_fichier": heures_par_fichier,
               "intervalle_s": intervalle, "taux_retard": taux_retard,
               "nb_heures_distinctes": len(par_heure), "nb_enregistrements": nb_lignes,
               "nb_fichiers": len(lots), "retards": retards}
    with open(os.path.join(C.DIR_STREAMING, "journal_simulateur.json"), "w", encoding="utf-8") as f:
        json.dump(journal, f, ensure_ascii=False, indent=2)

    # 3. Émission des fichiers au rythme choisi
    tmp = os.path.join(C.DIR_STREAMING, "tmp")
    id_execution = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    for i, num in enumerate(sorted(lots)):
        emission = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        nom = f"lot_{id_execution}_{num:05d}.json"
        chemin_tmp = os.path.join(tmp, nom)
        with open(chemin_tmp, "w", encoding="utf-8") as f:
            for ligne in lots[num]:
                rec = {
                    "holiday": ligne["holiday"],
                    "temp": float(ligne["temp"]),
                    "rain_1h": float(ligne["rain_1h"]),
                    "snow_1h": float(ligne["snow_1h"]),
                    "clouds_all": float(ligne["clouds_all"]),
                    "weather_main": ligne["weather_main"],
                    "weather_description": ligne["weather_description"],
                    "date_time": ligne["date_time"],
                    "traffic_volume": float(ligne["traffic_volume"]),
                    "ts_emission": emission,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        try:
            os.replace(chemin_tmp, os.path.join(C.DIR_FLUX_ENTREE, nom))  # dépôt atomique
        except OSError:  # système de fichiers sans renommage atomique (ex. certains montages)
            shutil.move(chemin_tmp, os.path.join(C.DIR_FLUX_ENTREE, nom))
        if verbeux and (i % 20 == 0 or i == len(lots) - 1):
            print(f"[simulateur] fichier {i + 1}/{len(lots)} émis ({nom}, {len(lots[num])} lignes)")
        time.sleep(intervalle)
    if verbeux:
        print("[simulateur] fin de l'émission")
    return journal


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Simulateur de flux de trafic")
    p.add_argument("--debut", default=C.DATE_COUPURE)
    p.add_argument("--jours", type=int, default=60)
    p.add_argument("--heures-par-fichier", type=int, default=6)
    p.add_argument("--intervalle", type=float, default=0.5, help="secondes entre deux fichiers")
    p.add_argument("--taux-retard", type=float, default=0.03)
    p.add_argument("--reinitialiser", action="store_true",
                   help="vider le répertoire d'entrée avant l'émission (à éviter si le flux est déjà lancé)")
    a = p.parse_args()
    simuler(a.debut, a.jours, a.heures_par_fichier, a.intervalle, a.taux_retard, reinitialiser=a.reinitialiser)
