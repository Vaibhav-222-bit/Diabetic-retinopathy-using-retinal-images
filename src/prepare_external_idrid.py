"""Validate and import labeled IDRiD minority-class images.

Only images with an exact ``<id_code>.jpg`` match in the supplied label CSV
are imported. Files with names such as ``<id_code>test.jpg`` are excluded
because their labels are not explicitly tied to that filename.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "data/external/idrid_archive"
IMAGE_ROOT = SOURCE_ROOT / "Imagenes/Imagenes"
LABELS = SOURCE_ROOT / "idrid_labels.csv"
OUTPUT_ROOT = ROOT / "data/processed/idrid_minority"
MANIFEST = OUTPUT_ROOT / "manifest.csv"
TARGET_LABELS = {1: "Mild", 3: "Severe", 4: "Proliferate_DR"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if not LABELS.exists() or not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Expected IDRiD labels and images under {SOURCE_ROOT}"
        )

    frame = pd.read_csv(LABELS, usecols=["id_code", "diagnosis"])
    frame["id_code"] = frame["id_code"].astype(str).str.strip()
    frame["diagnosis"] = frame["diagnosis"].astype(int)
    if frame["id_code"].duplicated().any():
        raise ValueError("The external label CSV contains duplicate image IDs.")
    unknown = sorted(set(frame["diagnosis"]) - set(range(5)))
    if unknown:
        raise ValueError(f"Unexpected external diagnosis values: {unknown}")

    selected = frame[frame["diagnosis"].isin(TARGET_LABELS)].copy()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    seen_hashes: dict[str, str] = {}
    duplicate_exclusions = []

    for row in selected.itertuples(index=False):
        source = IMAGE_ROOT / f"{row.id_code}.jpg"
        if not source.exists():
            raise FileNotFoundError(f"Missing exact labeled image: {source}")
        try:
            with Image.open(source) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"Unreadable external image: {source}") from exc

        digest = sha256(source)
        if digest in seen_hashes:
            duplicate_exclusions.append(
                {
                    "source_id": row.id_code,
                    "duplicate_of": Path(seen_hashes[digest]).stem,
                    "sha256": digest,
                }
            )
            continue
        seen_hashes[digest] = str(source)

        class_name = TARGET_LABELS[int(row.diagnosis)]
        destination_dir = OUTPUT_ROOT / class_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / f"idrid_{row.id_code}.jpg"
        shutil.copy2(source, destination)
        records.append(
            {
                "id_code": f"idrid_{row.id_code}",
                "diagnosis": int(row.diagnosis),
                "class_name": class_name,
                "source_dataset": "IDRiD",
                "source_id": row.id_code,
                "source_path": str(source.relative_to(ROOT)),
                "sha256": digest,
            }
        )

    manifest = pd.DataFrame(records).sort_values(["diagnosis", "id_code"])
    manifest.to_csv(MANIFEST, index=False)
    summary = {
        "source": "IDRiD",
        "selected_classes": TARGET_LABELS,
        "selected_images": int(len(manifest)),
        "class_counts": {
            str(key): int(value)
            for key, value in manifest["diagnosis"].value_counts().sort_index().items()
        },
        "test_named_files_excluded": int(
            len(list(IMAGE_ROOT.glob("*test.jpg")))
        ),
        "duplicate_exclusions": duplicate_exclusions,
        "manifest": str(MANIFEST.relative_to(ROOT)),
    }
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
