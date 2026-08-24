import csv
import os
import glob
from typing import List, Dict

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from monai.networks.nets import UNet
from monai.losses import DiceLoss
from monai.data import Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    MapLabelValued,
    ConcatItemsd,
    ScaleIntensityd,
    RandSpatialCropd,
    CenterSpatialCropd,
    RandAffined,
    RandGaussianNoised,
    ToTensord,
)


BASE_ARCHIVE = os.path.join("data", "archive")
MAX_EPOCHS = 200
BEST_MODEL_PATH = "best_model.pth"
TRAINING_LOG_PATH = "training_log.csv"


def find_dataset_dirs(base_archive: str):
    """Auto-detect training and validation directories under the archive folder.

    Returns a tuple (train_dir, val_dir) where either may be None if not found.
    """
    if not os.path.isdir(base_archive):
        raise FileNotFoundError(f"Archive folder not found: {base_archive}")

    train_dir = None
    val_dir = None
    for name in sorted(os.listdir(base_archive)):
        path = os.path.join(base_archive, name)
        if not os.path.isdir(path):
            continue
        lname = name.lower()
        if ("train" in lname or "training" in lname) and train_dir is None:
            train_dir = path
        elif ("val" in lname or "valid" in lname) and val_dir is None:
            val_dir = path

    return train_dir, val_dir


def build_patient_dicts(root_dir: str, allow_unlabeled: bool = False) -> List[Dict]:
    """Scan patient folders and build a list of dicts mapping modality keys to file paths.

    Expects each patient to contain the four MRI modalities (FLAIR, T1, T1ce, T2)
    and a segmentation file containing 'seg' in the filename. Case-insensitive.
    """
    print(f"DEBUG: Scanning directory: {root_dir}")
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Data root not found: {root_dir}")

    def find_modality_file(base_path: str, suffix: str):
        for ext in (".nii", ".nii.gz"):
            path = f"{base_path}{suffix}{ext}"
            if os.path.exists(path):
                return path
        return None

    patients = []
    flair_files = sorted(glob.glob(os.path.join(root_dir, "**", "*_flair.nii"), recursive=True))
    flair_files += sorted(glob.glob(os.path.join(root_dir, "**", "*_flair.nii.gz"), recursive=True))
    print(f"DEBUG: Found {len(flair_files)} flair candidates.")

    for flair_path in flair_files:
        base = flair_path.rsplit("_flair", 1)[0]

        t1 = find_modality_file(base, "_t1")
        t1ce = find_modality_file(base, "_t1ce")
        t2 = find_modality_file(base, "_t2")
        label = find_modality_file(base, "_seg") or find_modality_file(base, "_label")

        if all((t1, t1ce, t2)) and (label is not None or allow_unlabeled):
            patient_dict = {
                "flair": flair_path,
                "t1": t1,
                "t1ce": t1ce,
                "t2": t2,
            }
            if label is not None:
                patient_dict["label"] = label
            patients.append(patient_dict)
            if label is None:
                print(f"DEBUG: Added unlabeled validation patient for base {base}")
        else:
            print(f"DEBUG: Incomplete patient found for base {base}: t1={bool(t1)}, t1ce={bool(t1ce)}, t2={bool(t2)}, label={bool(label)}")

    print(f"DEBUG: Found {len(patients)} matching patients.")
    return patients


def get_transforms():
    # Load each file, ensure channel-first, concat the 4 modalities into 'image', scale intensities,
    # then use heavy augmentation and crop a spatial patch of size 96x96x96 to avoid OOM on limited VRAM.
    keys = ["flair", "t1", "t1ce", "t2", "label"]
    train_transforms = Compose(
        [
            LoadImaged(keys=keys),
            EnsureChannelFirstd(keys=keys),
            MapLabelValued(keys=["label"], orig_labels=[4], target_labels=[3]),
            ConcatItemsd(keys=["flair", "t1", "t1ce", "t2"], name="image"),
            ScaleIntensityd(keys=["image"]),
            RandAffined(
                keys=["image", "label"],
                prob=0.5,
                translate_range=(10, 10, 10),
            ),
            RandGaussianNoised(keys=["image"], prob=0.5),
            RandSpatialCropd(keys=["image", "label"], roi_size=(96, 96, 96), random_size=False),
            ToTensord(keys=["image", "label"]),
        ]
    )
    return train_transforms


def get_validation_transforms():
    labeled_keys = ["flair", "t1", "t1ce", "t2", "label"]
    unlabeled_keys = ["flair", "t1", "t1ce", "t2"]

    labeled_transform = Compose(
        [
            LoadImaged(keys=labeled_keys),
            EnsureChannelFirstd(keys=labeled_keys),
            MapLabelValued(keys=["label"], orig_labels=[4], target_labels=[3]),
            ConcatItemsd(keys=["flair", "t1", "t1ce", "t2"], name="image"),
            ScaleIntensityd(keys=["image"]),
            CenterSpatialCropd(keys=["image", "label"], roi_size=(96, 96, 96)),
            ToTensord(keys=["image", "label"]),
        ]
    )

    unlabeled_transform = Compose(
        [
            LoadImaged(keys=unlabeled_keys),
            EnsureChannelFirstd(keys=unlabeled_keys),
            ConcatItemsd(keys=["flair", "t1", "t1ce", "t2"], name="image"),
            ScaleIntensityd(keys=["image"]),
            CenterSpatialCropd(keys=["image"], roi_size=(96, 96, 96)),
            ToTensord(keys=["image"]),
        ]
    )

    def transform(data):
        if data.get("label") is None:
            return unlabeled_transform(data)
        return labeled_transform(data)

    return transform


def make_dataloader(
    data_root: str,
    transforms=None,
    batch_size: int = 1,
    num_workers: int = 4,
    shuffle: bool = False,
    allow_unlabeled: bool = False,
):
    items = build_patient_dicts(data_root, allow_unlabeled=allow_unlabeled)
    if len(items) == 0:
        raise RuntimeError(f"No patients found under {data_root}. Check dataset path and naming.")

    transforms = transforms if transforms is not None else get_transforms()
    ds = Dataset(data=items, transform=transforms)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)
    return loader


def evaluate(model: torch.nn.Module, loader: DataLoader, loss_fn, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    loss_count = 0
    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            outputs = model(images)
            labels = batch.get("label")
            if labels is not None:
                labels = labels.to(device, non_blocking=True).long()
                loss = loss_fn(outputs, labels)
                total_loss += loss.item()
                loss_count += 1
            else:
                print("Evaluating without ground truth")
    return total_loss / float(loss_count) if loss_count > 0 else float("nan")


def train(train_root: str = None, val_root: str = None, epochs: int = MAX_EPOCHS):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # allow caller to pass explicit train_root, otherwise auto-detect
    if train_root is None:
        train_root, inferred_val_root = find_dataset_dirs(BASE_ARCHIVE)
        val_root = inferred_val_root if val_root is None else val_root
        print(f"Auto-detected train: {train_root}, val: {val_root}")
    else:
        if not os.path.isdir(train_root):
            raise FileNotFoundError(f"Provided train_root does not exist: {train_root}")
        if val_root is None:
            _, inferred_val_root = find_dataset_dirs(BASE_ARCHIVE)
            val_root = inferred_val_root
            print(f"Auto-detected validation root: {val_root}")
        elif not os.path.isdir(val_root):
            raise FileNotFoundError(f"Provided val_root does not exist: {val_root}")

    train_loader = make_dataloader(train_root, batch_size=1, num_workers=4, shuffle=True)
    val_loader = None
    if val_root is not None:
        try:
            val_loader = make_dataloader(
                val_root,
                transforms=get_validation_transforms(),
                batch_size=1,
                num_workers=4,
                shuffle=False,
                allow_unlabeled=True,
            )
        except RuntimeError as exc:
            print(f"Warning: validation data could not be loaded: {exc}")
            print("Validation will be skipped. Please verify that the validation directory contains valid patient folders.")
            val_loader = None

    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)

    # --- INSERT WARM-START LOGIC HERE ---
    if os.path.exists("brats_unet_v1.pth"):
        model.load_state_dict(torch.load("brats_unet_v1.pth", map_location=device))
        print("Warm-starting from existing brats_unet_v1.pth weights...")
    # ------------------------------------

    loss_fn = DiceLoss(to_onehot_y=True, softmax=True)
    optimizer = AdamW(model.parameters(), lr=1e-4)
    scheduler = None
    if val_loader is not None:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            threshold=1e-4,
            verbose=True,
        )

    best_val_loss = float("inf")

    log_exists = os.path.exists(TRAINING_LOG_PATH)
    if not log_exists:
        with open(TRAINING_LOG_PATH, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["Epoch", "Train Loss", "Val Loss"])

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True).long()

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            print(f"Epoch {epoch+1}/{epochs} Step {step} Loss {loss.item():.6f}")

        avg_train_loss = epoch_loss / float(step)
        print(f"Epoch {epoch+1}/{epochs} Average Train Loss {avg_train_loss:.6f}")

        val_loss = float("nan")
        if val_loader is not None:
            val_loss = evaluate(model, val_loader, loss_fn, device)
            scheduler.step(val_loss)
            print(f"Epoch {epoch+1}/{epochs} Validation Loss {val_loss:.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(f"Saved new best model to {BEST_MODEL_PATH} (val_loss={best_val_loss:.6f})")
        else:
            print("No validation loader available, skipping validation, scheduler, and best-model checkpointing.")

        with open(TRAINING_LOG_PATH, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([epoch + 1, f"{avg_train_loss:.6f}", f"{val_loss:.6f}" if not isinstance(val_loss, str) else val_loss])

    print("Training complete")
    return model


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--train-root", type=str, default=None, help="Path to training data root (patient folders)")
    p.add_argument("--val-root", type=str, default=None, help="Path to validation data root (patient folders)")
    p.add_argument(
        "--max-epochs",
        "--epochs",
        dest="epochs",
        type=int,
        default=MAX_EPOCHS,
        help="Number of training epochs",
    )
    args = p.parse_args()

    model = train(train_root=args.train_root, val_root=args.val_root, epochs=args.epochs)

    # save trained model weights
    model_path = "brats_unet_v1.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Saved model weights to {model_path}")

