"""Build the two zip files to upload as Kaggle datasets (run locally).

    python3 -X utf8 scripts/kaggle_bundle.py
    # -> kaggle_upload/offload-code.zip  (offload/, scripts/, configs/, tests/, requirements*, *.md)
    # -> kaggle_upload/offload-data.zip  (data/processed/, data/tokenizers/)

Upload each as a new private dataset (kaggle.com -> Datasets -> New Dataset), or with the
Kaggle CLI: kaggle datasets create -p <folder with the zip and dataset-metadata.json>.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["offload", "scripts", "configs", "tests", "requirements.txt", "requirements-gpu.txt", "README.md",
        "KAGGLE.md"]
DATA = ["data/processed", "data/tokenizers"]


def bundle(name: str, items: list[str], out: Path) -> Path:
    z = out / f"{name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for it in items:
            p = ROOT / it
            files = [p] if p.is_file() else [q for q in p.rglob("*") if q.is_file()]
            for q in files:
                if "__pycache__" in q.parts or q.suffix == ".pyc":
                    continue
                f.write(q, q.relative_to(ROOT).as_posix())
    return z


def main() -> None:
    out = ROOT / "kaggle_upload"
    out.mkdir(exist_ok=True)
    for name, items in (("offload-code", CODE), ("offload-data", DATA)):
        z = bundle(name, items, out)
        print(f"{z}  {z.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
