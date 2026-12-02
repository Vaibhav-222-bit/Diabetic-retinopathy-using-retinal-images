import os
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split


# =========================
# PATHS
# =========================
CSV_PATH = "data/raw/train.csv"
IMAGE_DIR = "data/raw/gaussian_filtered_images/gaussian_filtered_images"


# =========================
# SETTINGS
# =========================
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 4
VAL_SIZE = 0.2
SEED = 42


# =========================
# TRANSFORMS
# =========================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================
# DATASET
# =========================
class DRDataset(Dataset):

    def __init__(self, dataframe, image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_id = row["id_code"]
        label = int(row["diagnosis"])

        image_path = os.path.join(
            self.image_dir,
            {
                0: "No_DR",
                1: "Mild",
                2: "Moderate",
                3: "Severe",
                4: "Proliferate_DR"
            }[label],
            image_id + ".png"
        )

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# =========================
# LOAD CSV
# =========================
df = pd.read_csv(CSV_PATH)

print("Total images:", len(df))


# =========================
# STRATIFIED SPLIT
# =========================
train_df, val_df = train_test_split(
    df,
    test_size=VAL_SIZE,
    stratify=df["diagnosis"],
    random_state=SEED
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# =========================
# SHOW DISTRIBUTION
# =========================
print("\nTraining distribution:")
print(train_df["diagnosis"].value_counts().sort_index())

print("\nValidation distribution:")
print(val_df["diagnosis"].value_counts().sort_index())


# =========================
# DATASETS
# =========================
train_dataset = DRDataset(
    train_df,
    IMAGE_DIR,
    train_transform
)

val_dataset = DRDataset(
    val_df,
    IMAGE_DIR,
    val_transform
)


# =========================
# CLASS-BALANCED SAMPLER
# =========================
class_counts = train_df["diagnosis"].value_counts().sort_index()

class_weights = 1.0 / class_counts

sample_weights = train_df["diagnosis"].map(
    class_weights
).values

sample_weights = torch.DoubleTensor(sample_weights.copy())

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)


# =========================
# DATALOADERS
# =========================
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)


# =========================
# TEST BATCH
# =========================
if __name__ == "__main__":

    images, labels = next(iter(train_loader))

    print("\nFirst batch:")
    print("Images:", images.shape)
    print("Labels:", labels.shape)
    print("Labels:", labels.tolist())

    print("\nDataLoader test PASSED")
