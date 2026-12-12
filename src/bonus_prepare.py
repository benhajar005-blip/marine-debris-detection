"""Prépare le jeu externe shivamb/underwater-trash-detection pour le bonus.

Leurs classes: 0=plastic, 1=bio, 2=rov -> on ne garde que plastic (classe 0 chez nous aussi) ;
bio et rov deviennent du fond. Images en liens durs pour le brut, pretraites pour clahe/wb.

Usage: python src/bonus_prepare.py
"""
from pathlib import Path

import cv2
import yaml

from preprocess import clahe, white_balance

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "cand1" / "test"
OUT = ROOT / "data" / "bonus"
NAMES = ["plastic", "metal", "fabric", "fishing_gear", "paper", "rubber", "other"]
METHODS = {"raw": None, "clahe": clahe, "wb": white_balance}


def convert_label(src: Path, dst: Path) -> None:
    lines = []
    if src.exists():
        for line in src.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            # leur 0 = plastic (= notre 0) ; 1 = bio, 2 = rov -> ignore (pas des dechets)
            if parts and parts[0] == "0":
                lines.append(" ".join(parts))
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    imgs = sorted(SRC.glob("*.jpg"))
    assert imgs, f"aucune image dans {SRC}"
    for variant, fn in METHODS.items():
        vdir = OUT / variant
        (vdir / "test" / "images").mkdir(parents=True, exist_ok=True)
        (vdir / "test" / "labels").mkdir(parents=True, exist_ok=True)
        for i, img_path in enumerate(imgs):
            dst = vdir / "test" / "images" / img_path.name
            if fn is None:
                if not dst.exists():
                    dst.hardlink_to(img_path)
            else:
                img = cv2.imread(str(img_path))
                if img is not None:
                    cv2.imwrite(str(dst), fn(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
            convert_label(img_path.with_suffix(".txt"),
                          vdir / "test" / "labels" / img_path.name.replace(".jpg", ".txt"))
            if (i + 1) % 400 == 0:
                print(f"  {variant}: {i + 1}/{len(imgs)}", flush=True)
        (vdir / "data.yaml").write_text(yaml.safe_dump({
            "path": str(vdir.resolve()),
            "train": "test/images", "val": "test/images", "test": "test/images",
            "nc": 7, "names": NAMES,
        }, sort_keys=False), encoding="utf-8")
        print(f"-> {variant}: {len(imgs)} images", flush=True)


if __name__ == "__main__":
    main()
