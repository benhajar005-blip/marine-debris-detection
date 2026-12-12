"""Fusionne TrashCan (COCO, material_version) + Underwater Plastic Pollution (YOLO)
en un seul dataset YOLO, avec harmonisation des classes vers une taxonomie de matières.

Usage: python src/merge.py [--limit N]
"""
import argparse
import json
import shutil
from pathlib import Path

import kagglehub
import yaml


def resolve(slug: str, sub: str) -> Path:
    """Dataset deja attache via 'Add data' d'abord (instantane), sinon kagglehub."""
    hits = sorted(Path("/kaggle/input").glob(f"*/{sub}"))
    if hits:
        return hits[0]
    try:
        p = Path(kagglehub.dataset_download(slug)) / sub
        if p.exists():
            return p
    except Exception as e:
        print(f"kagglehub: {e}")
    raise SystemExit(f"Dataset '{sub}' introuvable -> Add data > {slug}, ou active Internet")


TC = resolve("mexwell/trashcan-1-0", "dataset")
UPP = resolve("arnavs19/underwater-plastic-pollution-detection", "underwater_plastics")
OUT = Path(__file__).resolve().parent.parent / "data" / "merged"

CLASSES = ["plastic", "metal", "fabric", "fishing_gear", "paper", "rubber", "other"]

# TrashCan material_version -> matière. Les classes animale/plante/rov sont
# abandonnées: elles deviennent du fond (négatifs) pour le détecteur de déchets.
TC_MAP = {
    "trash_plastic": 0,
    "trash_metal": 1,
    "trash_fabric": 2,
    "trash_fishing_gear": 3,
    "trash_paper": 4,
    "trash_rubber": 5,
    "trash_etc": 6,
    "trash_wood": 6,
}
TC_DROP = {"animal_crab", "animal_eel", "animal_etc", "animal_fish",
           "animal_shells", "animal_starfish", "plant", "rov"}

UPP_MAP = {
    "pbottle": 0, "gbottle": 0, "pbag": 0, "plastic": 0,
    "can": 1, "metal": 1,
    "Mask": 2, "glove": 2,
    "net": 3,
    "tire": 5,
    "misc": 6, "electronics": 6, "cellphone": 6, "rod": 6, "sunglasses": 6,
}

# split fusionné -> (TrashCan split, Underwater Plastic split)
SPLITS = {"train": ("train", "train"), "val": ("val", "valid"), "test": (None, "test")}


def coco_to_yolo(tc_split: str, out_split: Path, limit: int | None) -> int:
    """Convertit un split COCO TrashCan en YOLO. Retourne le nb d'images écrites."""
    ann_file = TC / "material_version" / f"instances_{tc_split}_trashcan.json"
    src_dir = TC / "material_version" / tc_split
    coco = json.loads(ann_file.read_text(encoding="utf-8"))

    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {i["id"]: i for i in coco["images"]}

    boxes: dict[int, list[str]] = {i: [] for i in imgs}
    dropped = 0
    for a in coco["annotations"]:
        name = cats[a["category_id"]]
        if name in TC_DROP:
            dropped += 1
            continue
        cls = TC_MAP[name]
        img = imgs[a["image_id"]]
        x, y, w, h = a["bbox"]
        cx, cy = (x + w / 2) / img["width"], (y + h / 2) / img["height"]
        nw, nh = w / img["width"], h / img["height"]
        # clip + dégénère -> saut
        if nw <= 0 or nh <= 0:
            continue
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        nw, nh = min(nw, 1.0), min(nh, 1.0)
        boxes[a["image_id"]].append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    (out_split / "labels").mkdir(parents=True, exist_ok=True)
    n = 0
    for iid, img in imgs.items():
        if limit is not None and n >= limit:
            break
        src = src_dir / img["file_name"]
        if not src.exists():
            continue
        stem = "tc_" + Path(img["file_name"]).stem
        shutil.copy2(src, out_split / "images" / f"{stem}.jpg")
        (out_split / "labels" / f"{stem}.txt").write_text("\n".join(boxes[iid]), encoding="utf-8")
        n += 1
    print(f"  TrashCan/{tc_split}: {n} images, {dropped} annotations non-déchet ignorées")
    return n


def yolo_to_yolo(upp_split: str, out_split: Path, limit: int | None) -> int:
    """Recopie un split Underwater Plastic Pollution en réindexant les classes."""
    src_i, src_l = UPP / upp_split / "images", UPP / upp_split / "labels"
    (out_split / "labels").mkdir(parents=True, exist_ok=True)
    names = yaml.safe_load((UPP / "data.yaml").read_text(encoding="utf-8"))["names"]
    n = 0
    for img in sorted(src_i.glob("*.jpg")):
        if limit is not None and n >= limit:
            break
        lab = src_l / (img.stem + ".txt")
        if not lab.exists():
            continue
        lines = []
        for line in lab.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            lines.append(" ".join([str(UPP_MAP[names[int(parts[0])]])] + parts[1:]))
        shutil.copy2(img, out_split / "images" / ("upp_" + img.name))
        (out_split / "labels" / ("upp_" + img.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        n += 1
    print(f"  UPP/{upp_split}: {n} images")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max images par split (smoke test)")
    args = ap.parse_args()

    for split, (tc_s, upp_s) in SPLITS.items():
        out = OUT / split
        (out / "images").mkdir(parents=True, exist_ok=True)
        n = 0
        if tc_s:
            n += coco_to_yolo(tc_s, out, args.limit)
        if upp_s:
            n += yolo_to_yolo(upp_s, out, args.limit if tc_s is None else (args.limit - n if args.limit else None))
        print(f"{split}: {n} images au total")

    (OUT / "data.yaml").write_text(
        yaml.safe_dump({
            "path": str(OUT.resolve()),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "nc": len(CLASSES),
            "names": CLASSES,
        }, sort_keys=False),
        encoding="utf-8",
    )
    print(f"-> {OUT}/data.yaml ({len(CLASSES)} classes: {', '.join(CLASSES)})")


if __name__ == "__main__":
    main()
