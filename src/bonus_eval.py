"""Bonus: generalisation des 3 modeles sur un jeu externe independant.

Chaque modele est evalue sur la variante correspondante du jeu externe
(mem protocole que le jeu principal).

Usage: python src/bonus_eval.py [raw clahe wb ...]
"""
import csv
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = {v: ROOT / "data" / "bonus" / v / "data.yaml" for v in ("raw", "clahe", "wb")}


def main() -> None:
    variants = sys.argv[1:] or list(DATA)
    rows = []
    for v in variants:
        weights = ROOT / "results" / v / "weights" / "best.pt"
        if not weights.exists():
            print(f"skip {v}: {weights} introuvable")
            continue
        r = YOLO(str(weights)).val(data=str(DATA[v]), split="test", imgsz=640, batch=8,
                                   device="cpu", verbose=False,
                                   project=str(ROOT / "results" / "bonus"), name=v,
                                   exist_ok=True, save_json=False)
        rows.append({
            "variant": v,
            "mAP50": round(float(r.box.map50), 4),
            "mAP50-95": round(float(r.box.map), 4),
            "precision": round(float(r.box.mp), 4),
            "recall": round(float(r.box.mr), 4),
        })
        print(f"{v}: mAP50={rows[-1]['mAP50']} mAP50-95={rows[-1]['mAP50-95']} "
              f"P={rows[-1]['precision']} R={rows[-1]['recall']}", flush=True)

    if not rows:
        raise SystemExit("Aucun run a evaluer.")

    out = ROOT / "results"
    with open(out / "bonus_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0])
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    for row in rows:
        print("| " + " | ".join(str(row[c]) for c in cols) + " |")
    print(f"\n-> {out / 'bonus_summary.csv'}")


if __name__ == "__main__":
    main()
