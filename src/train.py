"""Entraîne YOLOv8n sur une variante du dataset (raw | clahe | wb).
Seed fixe et identique sur les 3 runs pour que la comparaison soit honnête.

Usage: python src/train.py <raw|clahe|wb> [--epochs 50] [--imgsz 640] [--limit N]
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = {
    "raw": ROOT / "data" / "merged" / "data.yaml",
    "clahe": ROOT / "data" / "variants" / "clahe" / "data.yaml",
    "wb": ROOT / "data" / "variants" / "wb" / "data.yaml",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=DATA)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="nb max d'images d'entraînement (smoke test)")
    ap.add_argument("--backup-every", type=int, default=5,
                    help="pousse les poids vers un dataset Kaggle prive toutes les N epoques (0 = off)")
    args = ap.parse_args()

    def backup(note: str) -> None:
        """Sauvegarde vers Kaggle : une session perdue ne coute plus rien."""
        r = subprocess.run([sys.executable, str(ROOT / "src" / "backup.py"), args.variant, note],
                           capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip())

    data = DATA[args.variant]
    if args.limit:
        sub = ROOT / "data" / f"_sub_{args.limit}"
        cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
        for split, k in [("train", args.limit), ("val", max(args.limit // 4, 1))]:
            src_img = Path(cfg["path"]) / cfg[split]
            src_lab = src_img.parent / "labels"
            dst_img, dst_lab = sub / split / "images", sub / split / "labels"
            dst_img.mkdir(parents=True, exist_ok=True)
            dst_lab.mkdir(parents=True, exist_ok=True)
            for f in sorted(src_img.glob("*.jpg"))[:k]:
                shutil.copy2(f, dst_img / f.name)
                lab = src_lab / (f.stem + ".txt")
                if lab.exists():
                    shutil.copy2(lab, dst_lab / (f.stem + ".txt"))
        cfg.update(path=str(sub.resolve()), test="val/images")
        data = sub / "data.yaml"
        data.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"subset: {data}")

    t0 = time.time()
    # reprise automatique si une session a été coupée — seulement si le run
    # sauvegardé a bien les mêmes epochs/imgsz (sinon on reprendrait un ancien
    # run avec ses vieux hyperparamètres)
    run_dir = ROOT / "results" / args.variant
    last = run_dir / "weights" / "last.pt"
    resume = False
    if last.exists() and (run_dir / "args.yaml").exists():
        saved = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
        resume = saved.get("epochs") == args.epochs and saved.get("imgsz") == args.imgsz
    if resume:
        print(f"reprise depuis {last}")
    model = YOLO(str(last) if resume else args.model)

    if args.backup_every:
        def _cb(trainer):
            ep = trainer.epoch + 1
            if ep % args.backup_every == 0:
                backup(f"epoch {ep}")
        model.add_callback("on_fit_epoch_end", _cb)

    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=0,            # identique pour les 3 variantes
        workers=2,
        project=str(ROOT / "results"),
        name=args.variant,
        exist_ok=True,
        device="0" if torch.cuda.is_available() else "cpu",
        patience=20,
        resume=resume,
    )
    print(f"== {args.variant}: {time.time() - t0:.0f}s -> results/{args.variant}/weights/best.pt")
    backup("final")


if __name__ == "__main__":
    main()
