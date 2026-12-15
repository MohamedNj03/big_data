"""
Génère le schéma d'architecture de la solution (figure du rapport).
Script indépendant de Spark : python src/00_schema_architecture.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SORTIE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "figures")
os.makedirs(SORTIE, exist_ok=True)

fig, ax = plt.subplots(figsize=(13, 6.4))
ax.set_xlim(0, 13)
ax.set_ylim(0.2, 6.4)
ax.axis("off")


def boite(x, y, l, h, titre, texte, couleur):
    ax.add_patch(FancyBboxPatch((x, y), l, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=couleur, ec="#2c3e50", lw=1))
    ax.text(x + l / 2, y + h - 0.22, titre, ha="center", va="top", fontsize=9.5, weight="bold", color="#1b2631")
    ax.text(x + l / 2, y + h - 0.55, texte, ha="center", va="top", fontsize=7.6, color="#1b2631", linespacing=1.35)


def fleche(x1, y1, x2, y2, txt=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color="#34495e", lw=1.2))
    if txt:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, txt, ha="center", fontsize=7, color="#34495e")


# Bandeau batch
ax.text(0.15, 6.15, "TRAITEMENT PAR LOTS (historique 2012-2017)", fontsize=10, weight="bold", color="#1f618d")
boite(0.15, 4.2, 2.2, 1.65, "CSV UCI", "48 204 obs. horaires\nvolume, météo,\njours fériés", "#d6eaf8")
boite(2.85, 4.2, 2.4, 1.65, "01-02 Préparation", "EDA (Spark SQL)\ndédoublonnage\nnettoyage, fériés\nlags par jointure", "#d6eaf8")
boite(5.75, 4.2, 2.5, 1.65, "03 Régression", "Pipeline Spark ML\nLR, arbre, forêt, GBT\nCrossValidator\n(plis temporels)", "#d6eaf8")
boite(8.75, 4.2, 2.5, 1.65, "04 Congestion", "K-Means -> 4 niveaux\nBucketizer\nclassification (forêt)\nanomalies (3 sigma)", "#d6eaf8")
boite(11.4, 4.4, 1.45, 1.2, "Modèles", "PipelineModel\nsauvegardés", "#fdebd0")
fleche(2.35, 5.0, 2.85, 5.0)
fleche(5.25, 5.0, 5.75, 5.0, "Parquet")
fleche(8.25, 5.0, 8.75, 5.0)
fleche(11.25, 5.0, 11.4, 5.0)

# Bandeau streaming
ax.text(0.15, 3.35, "TRAITEMENT EN CONTINU (Structured Streaming, 60 jours de l'année de test rejoués)", fontsize=10,
        weight="bold", color="#922b21")
boite(0.15, 0.35, 2.2, 2.75, "05 Simulateur", "lots JSON de 6 h\ntoutes les 0,5 s\ndoublons conservés\n3 % de retards\ndépôt atomique", "#fadbd8")
boite(2.85, 0.35, 2.4, 2.75, "Source fichiers", "readStream.json\nschéma imposé\nwatermark 12 h\ndropDuplicates(ts)\ndéclencheur 5 s", "#fadbd8")
boite(5.75, 0.35, 2.5, 2.75, "Enrichissement", "jointures flux/statique :\nfériés, climat,\nhistorique (lags),\nprofil hebdomadaire\n+ modèles ML chargés", "#fadbd8")
boite(8.75, 0.35, 4.1, 2.75, "Requêtes / puits", "", "#fadbd8")
for i, (t, c) in enumerate([("Q1 prédictions -> Parquet (append)", "#ffffff"),
                            ("Q2 alertes -> console (append)", "#ffffff"),
                            ("Q3 fenêtres 1 jour -> Parquet", "#ffffff"),
                            ("Q4 fenêtres glissantes 6 h -> Parquet", "#ffffff")]):
    ax.add_patch(FancyBboxPatch((8.95, 2.25 - i * 0.5), 3.7, 0.38, boxstyle="round,pad=0.02", fc=c, ec="#922b21", lw=0.8))
    ax.text(10.8, 2.44 - i * 0.5, t, ha="center", va="center", fontsize=8)
fleche(2.35, 1.7, 2.85, 1.7, "fichiers")
fleche(5.25, 1.7, 5.75, 1.7)
fleche(8.25, 1.7, 8.75, 1.7)
fleche(12.1, 4.4, 7.0, 3.1, "")
ax.text(9.0, 3.95, "modèles + seuils chargés", fontsize=7.5, color="#34495e")
ax.text(10.8, 0.48, "checkpoints -> tolérance aux pannes", ha="center", fontsize=7, style="italic", color="#922b21")
plt.tight_layout()
plt.savefig(os.path.join(SORTIE, "00_architecture.png"), dpi=150)
print("figure : outputs/figures/00_architecture.png")
