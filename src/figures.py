"""Figures du rapport : comparaison brute / CLAHE / white balance.

Usage: python src/figures.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
VARIANTS = ["raw", "clahe", "wb"]
LABELS = {"raw": "Brut", "clahe": "CLAHE", "wb": "Balance des blancs"}
COLORS = {"raw": "#888888", "clahe": "#2e86ab", "wb": "#c44536"}
METRICS = [("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"),
           ("precision", "Precision"), ("recall", "Recall")]


def main() -> None:
    rows = {r["variant"]: r for r in csv.DictReader((OUT / "summary.csv").open(encoding="utf-8"))}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) les 4 metriques cote a cote
    ax = axes[0]
    x = range(len(METRICS))
    w = 0.25
    for i, v in enumerate(VARIANTS):
        vals = [float(rows[v][m]) for m, _ in METRICS]
        ax.bar([p + (i - 1) * w for p in x], vals, w, label=LABELS[v], color=COLORS[v])
    ax.set_xticks(list(x))
    ax.set_xticklabels([l for _, l in METRICS])
    ax.set_ylim(0.35, 0.75)
    ax.set_title("Jeu de test (501 images)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # (b) courbes d'entrainement mAP50
    ax = axes[1]
    for v in VARIANTS:
        r = list(csv.DictReader((OUT / v / "results.csv").open(encoding="utf-8")))
        ax.plot([float(x["epoch"]) for x in r],
                [float(x["metrics/mAP50(B)"]) for x in r],
                label=LABELS[v], color=COLORS[v])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP50 (val)")
    ax.set_title("Apprentissage (val, seed=0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=150)
    print(f"-> {OUT / 'comparison.png'}")


if __name__ == "__main__":
    main()
