"""Génère les deux variantes prétraitées du dataset fusionné: CLAHE et white balance.
Les labels sont recopiés à l'identique (le prétraitement ne change pas la géométrie).

Usage: python src/preprocess.py [--only clahe|wb] [--samples 6]
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
MERGED = ROOT / "data" / "merged"
VARIANTS = ROOT / "data" / "variants"
SPLITS = ["train", "val", "test"]

METHODS = {}


def method(name):
    def deco(fn):
        METHODS[name] = fn
        return fn
    return deco


@method("clahe")
def clahe(img: np.ndarray) -> np.ndarray:
    """CLAHE sur le canal L de LAB (contraste local sans dériver les couleurs)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


@method("wb")
def white_balance(img: np.ndarray) -> np.ndarray:
    """Balance des blancs par hypothèse gray-world (moyennes de canaux égalisées)."""
    img = img.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)
    means[means == 0] = 1e-6
    out = img * (means.mean() / means)
    return np.clip(out, 0, 255).astype(np.uint8)


def run(name: str) -> None:
    fn = METHODS[name]
    out_root = VARIANTS / name
    for split in SPLITS:
        src_i, src_l = MERGED / split / "images", MERGED / split / "labels"
        dst_i, dst_l = out_root / split / "images", out_root / split / "labels"
        dst_i.mkdir(parents=True, exist_ok=True)
        if not dst_l.exists():
            shutil.copytree(src_l, dst_l)
        for i, f in enumerate(sorted(src_i.glob("*.jpg"))):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                continue
            cv2.imwrite(str(dst_i / f.name), fn(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
            if (i + 1) % 2000 == 0:
                print(f"  {name}/{split}: {i + 1}")
        print(f"{name}/{split}: {len(list(dst_i.glob('*.jpg')))} images")
    (out_root / "data.yaml").write_text(
        yaml.safe_dump({
            "path": str(out_root.resolve()),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "nc": 7,
            "names": ["plastic", "metal", "fabric", "fishing_gear", "paper", "rubber", "other"],
        }, sort_keys=False),
        encoding="utf-8",
    )
    print(f"-> {out_root / 'data.yaml'}")


def montage(n: int) -> None:
    """Côte à côte brut / CLAHE / white balance pour un rapport."""
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    files = sorted((MERGED / "val" / "images").glob("*.jpg"))[:n]
    rows = []
    for f in files:
        img = cv2.imread(str(f))
        rows.append(np.hstack([img, clahe(img), white_balance(img)]))
    cv2.imwrite(str(out / "preprocess_montage.jpg"), np.vstack(rows))
    print(f"-> {out / 'preprocess_montage.jpg'} (colonnes: brut | CLAHE | white balance)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(METHODS), default=None)
    ap.add_argument("--samples", type=int, default=6, help="nb d'images pour le montage")
    args = ap.parse_args()
    for name in ([args.only] if args.only else list(METHODS)):
        print(f"== {name}")
        run(name)
    montage(args.samples)


if __name__ == "__main__":
    main()
