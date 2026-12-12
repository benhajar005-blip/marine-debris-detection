"""Figure XAI/qualitatif : memes images de test, predictions des 3 modeles.

Usage: python src/predict_compare.py [nb_images]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ["raw", "clahe", "wb"]
LABELS = {"raw": "Brut", "clahe": "CLAHE", "wb": "Balance des blancs"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def main() -> None:
    all_imgs = sorted((ROOT / "data" / "merged" / "test" / "images").glob("*.jpg"))
    step = max(1, len(all_imgs) // (N + 2))
    imgs = all_imgs[::step][:N]
    models = {v: YOLO(str(ROOT / "results" / v / "weights" / "best.pt")) for v in VARIANTS}

    rows = []
    for f in imgs:
        cells = []
        for v in VARIANTS:
            src = ROOT / "data" / ("merged" if v == "raw" else f"variants/{v}") / "test" / "images" / f.name
            r = models[v].predict(str(src), imgsz=640, conf=0.25, verbose=False)[0]
            cells.append(cv2.resize(r.plot(), (480, 270)))
        row = np.hstack(cells)
        strip = np.full((28, row.shape[1], 3), 255, np.uint8)
        for i, v in enumerate(VARIANTS):
            cv2.putText(strip, LABELS[v], (10 + i * 480, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        rows.append(np.vstack([strip, row]))

    out = ROOT / "results" / "predictions_compare.png"
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
