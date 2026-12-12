"""Évalue les runs entraînés sur le même jeu de test et compare les prétraitements.

Usage: python src/evaluate.py [raw clahe wb ...]
"""
import csv
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = {
    "raw": ROOT / "data" / "merged" / "data.yaml",
    "clahe": ROOT / "data" / "variants" / "clahe" / "data.yaml",
    "wb": ROOT / "data" / "variants" / "wb" / "data.yaml",
}


def main() -> None:
    variants = sys.argv[1:] or list(DATA)
    rows, per_class = [], {}
    for v in variants:
        weights = ROOT / "results" / v / "weights" / "best.pt"
        if not weights.exists():
            print(f"skip {v}: {weights} introuvable")
            continue
        r = YOLO(str(weights)).val(data=str(DATA[v]), split="test", imgsz=640, batch=8,
                                     device="cpu", verbose=False)
        rows.append({
            "variant": v,
            "mAP50": round(float(r.box.map50), 4),
            "mAP50-95": round(float(r.box.map), 4),
            "precision": round(float(r.box.mp), 4),
            "recall": round(float(r.box.mr), 4),
        })
        # noms lus dans data.yaml: r.names n'est pas toujours complet.
        # names peut etre une liste (data.yaml genere) ou un dict
        n = yaml.safe_load(DATA[v].read_text(encoding="utf-8"))["names"]
        names = list(n.values()) if isinstance(n, dict) else list(n)
        per_class[v] = {c: round(float(a), 4) for c, a in zip(names, r.box.ap50)}

    if not rows:
        raise SystemExit("Aucun run à évaluer.")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0])
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    for row in rows:
        print("| " + " | ".join(str(row[c]) for c in cols) + " |")

    if per_class:
        names = list(next(iter(per_class.values())))
        print("\nmAP50 par classe:")
        print("| classe | " + " | ".join(per_class) + " |")
        print("|---" * (len(per_class) + 1) + "|")
        for n in names:
            print(f"| {n} | " + " | ".join(str(per_class[v].get(n, "")) for v in per_class) + " |")

    print(f"\n-> {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
