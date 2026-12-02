from pathlib import Path
import pandas as pd
from PIL import Image

CSV_PATH = Path("data/raw/train.csv")
IMAGE_ROOT = Path("data/raw/gaussian_filtered_images/gaussian_filtered_images")

print("=" * 60)
print("DIABETIC RETINOPATHY DATASET AUDIT")
print("=" * 60)

# ---------------------------------------------------------
# 1. CSV
# ---------------------------------------------------------
df = pd.read_csv(CSV_PATH)

print("\n[1] CSV")
print("Columns:", df.columns.tolist())
print("Rows:", len(df))
print(df.head())

required = {"id_code", "diagnosis"}
missing_cols = required - set(df.columns)

if missing_cols:
    raise ValueError(f"Missing CSV columns: {missing_cols}")

# ---------------------------------------------------------
# 2. Class distribution
# ---------------------------------------------------------
print("\n[2] CLASS DISTRIBUTION")
class_counts = df["diagnosis"].value_counts().sort_index()
print(class_counts)

print("\nClass percentages:")
print((class_counts / len(df) * 100).round(2))

# ---------------------------------------------------------
# 3. Files
# ---------------------------------------------------------
all_files = list(IMAGE_ROOT.rglob("*"))
png_files = [p for p in all_files if p.suffix.lower() == ".png"]

print("\n[3] FILE COUNTS")
print("All files:", len([p for p in all_files if p.is_file()]))
print("PNG images:", len(png_files))
print("Non-PNG files:")
for p in all_files:
    if p.is_file() and p.suffix.lower() != ".png":
        print(" ", p.relative_to(IMAGE_ROOT))

# ---------------------------------------------------------
# 4. CSV IDs vs image filenames
# ---------------------------------------------------------
csv_ids = set(df["id_code"].astype(str).str.strip())
image_ids = {p.stem for p in png_files}

missing_images = sorted(csv_ids - image_ids)
extra_images = sorted(image_ids - csv_ids)

print("\n[4] CSV ↔ IMAGE MATCHING")
print("CSV IDs:", len(csv_ids))
print("Image IDs:", len(image_ids))
print("Missing images:", len(missing_images))
print("Extra images:", len(extra_images))

if missing_images:
    print("\nFirst missing IDs:")
    print(missing_images[:20])

if extra_images:
    print("\nFirst extra images:")
    print(extra_images[:20])

# ---------------------------------------------------------
# 5. Folder/class structure
# ---------------------------------------------------------
print("\n[5] FOLDER DISTRIBUTION")

folder_counts = {}

for p in png_files:
    folder = p.parent.name
    folder_counts[folder] = folder_counts.get(folder, 0) + 1

for folder, count in sorted(folder_counts.items()):
    print(f"{folder}: {count}")

# ---------------------------------------------------------
# 6. Check image readability and dimensions
# ---------------------------------------------------------
print("\n[6] IMAGE VALIDITY")

bad_images = []
dimensions = {}

for i, path in enumerate(png_files, 1):
    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            size = img.size
            dimensions[size] = dimensions.get(size, 0) + 1

    except Exception as e:
        bad_images.append((str(path), str(e)))

    if i % 500 == 0:
        print(f"Checked {i}/{len(png_files)} images...")

print("Unreadable/corrupt images:", len(bad_images))

if bad_images:
    print("\nFirst bad images:")
    for item in bad_images[:10]:
        print(item)

print("\nImage dimensions:")
for size, count in sorted(dimensions.items()):
    print(f"{size}: {count}")

# ---------------------------------------------------------
# 7. Mapping diagnosis to folder
# ---------------------------------------------------------
print("\n[7] DIAGNOSIS LABELS")
print("Diagnosis values:", sorted(df["diagnosis"].unique().tolist()))

expected_folders = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferate_DR",
}

print("\nExpected mapping:")
for label, folder in expected_folders.items():
    print(f"{label} -> {folder}")

# ---------------------------------------------------------
# 8. Final result
# ---------------------------------------------------------
print("\n" + "=" * 60)

if (
    len(missing_images) == 0
    and len(extra_images) == 0
    and len(bad_images) == 0
    and set(df["diagnosis"].unique()) == set(expected_folders.keys())
):
    print("DATASET AUDIT: PASSED")
else:
    print("DATASET AUDIT: NEEDS ATTENTION")

print("=" * 60)
