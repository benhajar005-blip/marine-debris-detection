"""Genere kaggle.ipynb : notebook Kaggle auto-contenu (scripts ecrits par %%writefile)."""
import json
from pathlib import Path

SRC = Path("src")
CLASSES = "['plastic', 'metal', 'fabric', 'fishing_gear', 'paper', 'rubber', 'other']"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    md(
        "# Détection de déchets marins — Kaggle Notebook\n"
        "\n"
        "1. **Settings → Accelerator → GPU (T4 x2)**\n"
        "2. **Settings → Internet → On** (requis pour pip + téléchargement des datasets)\n"
        "3. Exécute les cellules dans l'ordre.\n"
        "\n"
        "Pipeline : TrashCan + Underwater Plastic fusionnés → brut / CLAHE / white balance → YOLOv8n → comparaison sur le même jeu de test.\n"
        "\n"
        "Les 4 scripts sont écrits dans `src/` par les cellules `%%writefile`, aucun upload nécessaire.\n"
        "\n"
        "**Sauvegarde automatique** : les poids sont poussés vers un dataset Kaggle privé\n"
        "(`marine-debris-weights`) toutes les 5 époques + à la fin de chaque variante.\n"
        "Si la session meurt, exécute la cellule `--restore` puis relance l'entraînement : reprise automatique.\n"
        "\n"
        "**À la fin** : Output panel → télécharge `results.zip` sur ton PC."
    ),
    code("!pip install -q ultralytics opencv-python-headless kagglehub pyyaml kaggle\n"
         "import ultralytics, torch\n"
         "print('ultralytics', ultralytics.__version__, '| CUDA:', torch.cuda.is_available(),\n"
         "      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"),
    code("import os\nos.makedirs('src', exist_ok=True)\nprint('src/ pret')"),
]

for name in ["merge.py", "preprocess.py", "train.py", "evaluate.py", "backup.py"]:
    body = (SRC / name).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile src/{name}\n" + body))

cells += [
    code("# OPTIONNEL — a executer UNIQUEMENT si une session a perdu les poids.\n"
         "# Rapatrie les poids depuis le dataset prive marine-debris-weights,\n"
         "# puis relance la cellule d'entrainement : reprise automatique.\n"
         "!python src/backup.py --restore"),
    code("import kagglehub\n"
         "for slug in ['mexwell/trashcan-1-0', 'arnavs19/underwater-plastic-pollution-detection']:\n"
         "    print(slug, '->', kagglehub.dataset_download(slug))"),
    code("%cd /kaggle/working\n!python src/merge.py"),
    code("%cd /kaggle/working\n!python src/preprocess.py"),
    code(
        "# 3 runs, meme seed=0, memes hyperparametres -> comparaison honnete.\n"
        "# Session coupee ? re-run cette cellule : reprise automatique.\n"
        "%cd /kaggle/working\n"
        "VARIANTS = ['raw', 'clahe', 'wb']\n"
        "EPOCHS, IMGSZ, BATCH = 30, 640, 16\n"
        "for v in VARIANTS:\n"
        "    !python src/train.py {v} --epochs {EPOCHS} --imgsz {IMGSZ} --batch {BATCH}"
    ),
    code("%cd /kaggle/working\n!python src/evaluate.py"),
    code("# Kaggle sauvegarde /kaggle/working automatiquement : poids dans l'onglet Output\n"
         "!zip -qr results.zip results\n"
         "print('Telecharge results.zip depuis l\\'onglet Output a droite')"),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

Path("kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("kaggle.ipynb:", len(cells), "cells")
