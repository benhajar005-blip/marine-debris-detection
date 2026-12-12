"""Sauvegarde / restauration des poids vers un dataset Kaggle prive.

Une session perdue ne coute plus rien : les poids partent toutes les N epoques.

Usage:
    python src/backup.py <variant> [note]   # pousse les poids
    python src/backup.py --restore          # rapatrie les poids apres une session perdue
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # /kaggle/working
DS_ID = f"{os.environ.get('KAGGLE_USERNAME', '')}/marine-debris-weights"
FOLDER = ROOT / "_backup"


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"  {' '.join(cmd[:3])}... rc={r.returncode} "
          f"{(r.stdout + r.stderr).strip().replace(chr(10), ' ')[-220:]}")
    return r


def push(variant: str, note: str) -> None:
    if not os.environ.get("KAGGLE_USERNAME"):
        print("backup: pas de credentials Kaggle, ignore")
        return
    w = ROOT / "results" / variant / "weights"
    if not w.exists():
        print(f"backup: pas de poids pour {variant}")
        return

    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "dataset-metadata.json").write_text(json.dumps({
        "id": DS_ID,
        "title": "Marine debris YOLO weights",
        "licenses": [{"name": "CC0-1.0"}],
    }), encoding="utf-8")

    dst = FOLDER / variant
    dst.mkdir(exist_ok=True)
    for f in ("best.pt", "last.pt"):
        if (w / f).exists():
            shutil.copy2(w / f, dst / f)
    args_yaml = ROOT / "results" / variant / "args.yaml"
    if args_yaml.exists():
        shutil.copy2(args_yaml, dst / "args.yaml")   # indispensable pour la reprise

    # sans etat local (.created ne survivrait pas a une session) :
    # le dataset existe -> version, sinon -> create
    r = _run(["kaggle", "datasets", "version", "-p", str(FOLDER), "-m", note, "-r", "zip"])
    if r.returncode != 0:
        r = _run(["kaggle", "datasets", "create", "-p", str(FOLDER), "-r", "zip"])  # prive par defaut
    if r.returncode != 0:
        print(f"[backup] ECHEC pour {variant}/{note}")


def restore() -> None:
    if not os.environ.get("KAGGLE_USERNAME"):
        print("restore: pas de credentials Kaggle")
        return
    d = ROOT / "_restore"
    d.mkdir(exist_ok=True)
    # -d ou positionnel selon la version de la CLI
    r = _run(["kaggle", "datasets", "download", DS_ID, "-p", str(d), "--unzip"])
    if r.returncode:
        r = _run(["kaggle", "datasets", "download", "-d", DS_ID, "-p", str(d), "--unzip"])
    if r.returncode:
        raise SystemExit("dataset introuvable (aucun backup ?)")

    for f in d.rglob("*.pt"):
        variant = f.parent.name
        if variant not in ("raw", "clahe", "wb"):
            continue
        dst = ROOT / "results" / variant / "weights"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / f.name)
        print(f"  restaure results/{variant}/weights/{f.name}")
    for f in d.rglob("args.yaml"):
        variant = f.parent.name
        if variant in ("raw", "clahe", "wb"):
            dst = ROOT / "results" / variant
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / "args.yaml")
            print(f"  restaure results/{variant}/args.yaml")
    print("-> relance ensuite la cellule d'entraînement : reprise automatique")


if __name__ == "__main__":
    if "--restore" in sys.argv:
        restore()
    else:
        push(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "manual")
