import os
import glob
from typing import Optional

import torch
import numpy as np
import nibabel as nib
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ConcatItemsd,
    NormalizeIntensityd,
    ToTensord,
)


VALIDATION_ROOT = os.path.join("data", "archive", "BraTS2020_ValidationData")
WEIGHTS_PATH = "brats_unet_v1.pth"
OUTPUT_PATH = "prediction_output.nii.gz"


def find_first_patient(validation_root: str) -> Optional[str]:
    if not os.path.isdir(validation_root):
        raise FileNotFoundError(f"Validation root not found: {validation_root}")
    for name in sorted(os.listdir(validation_root)):
        path = os.path.join(validation_root, name)
        if os.path.isdir(path):
            return path
    return None


def find_modalities(patient_dir: str) -> dict:
    files = {"flair": None, "t1": None, "t1ce": None, "t2": None}
    for f in glob.glob(os.path.join(patient_dir, "**"), recursive=True):
        if not os.path.isfile(f):
            continue
        name = os.path.basename(f).lower()
        if name.endswith((".nii", ".nii.gz")):
            if "flair" in name and files["flair"] is None:
                files["flair"] = f
            elif "t1ce" in name and files["t1ce"] is None:
                files["t1ce"] = f
            elif "t1" in name and "t1ce" not in name and files["t1"] is None:
                files["t1"] = f
            elif "t2" in name and files["t2"] is None:
                files["t2"] = f
    if not all(files.values()):
        missing = [k for k, v in files.items() if v is None]
        raise RuntimeError(f"Missing modalities for patient {patient_dir}: {missing}")
    return files


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    patient = find_first_patient(VALIDATION_ROOT)
    if patient is None:
        raise RuntimeError(f"No patient folders found in {VALIDATION_ROOT}")
    print("Selected patient:", patient)

    mods = find_modalities(patient)

    keys = ["flair", "t1", "t1ce", "t2"]
    data_dict = {k: mods[k] for k in keys}

    transforms = Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        ConcatItemsd(keys=keys, name="image"),
        NormalizeIntensityd(keys=["image"]),
        ToTensord(keys=["image"]),
    ])

    data = transforms(data_dict)
    image = data["image"]  # tensor C,H,W,D

    # preserve affine from one of the modality files for saving
    ref_nii = nib.load(mods["flair"]) 
    affine = ref_nii.affine

    # prepare model
    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)

    if not os.path.isfile(WEIGHTS_PATH):
        raise FileNotFoundError(f"Weights file not found: {WEIGHTS_PATH}")

    state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # run full-volume inference
    with torch.no_grad():
        img = image.unsqueeze(0).to(device)  # add batch dim
        outputs = sliding_window_inference(inputs=img, roi_size=(96, 96, 96), sw_batch_size=1, predictor=model)
        preds = torch.argmax(outputs, dim=1)  # B,H,W,D
        pred = preds[0].cpu().numpy().astype(np.uint8)

    # save prediction using same affine
    out_nii = nib.Nifti1Image(pred, affine)
    nib.save(out_nii, OUTPUT_PATH)
    print(f"Saved prediction to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
