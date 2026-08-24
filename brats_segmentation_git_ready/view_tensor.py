import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np

# 1. Route to the exact patient you used in infer.py
patient_dir = "data/archive/BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData/BraTS20_Validation_001"
t1ce_path = f"{patient_dir}/BraTS20_Validation_001_t1ce.nii"
mask_path = "prediction_output.nii.gz"

# 2. Load the 3D Tensors into memory
print("[*] Loading Tensors...")
t1ce_volume = nib.load(t1ce_path).get_fdata()
mask_volume = nib.load(mask_path).get_fdata()

# 3. Select a Z-axis slice (Middle of the brain)
slice_idx = 75 

brain_slice = t1ce_volume[:, :, slice_idx]
tumor_slice = mask_volume[:, :, slice_idx]

# 4. Filter the mask so we only see the tumor, not the background zeros
tumor_masked = np.ma.masked_where(tumor_slice == 0, tumor_slice)

# 5. Render the overlay
plt.figure(figsize=(8, 8))
plt.imshow(brain_slice, cmap="gray")
plt.imshow(tumor_masked, cmap="jet", alpha=0.6) # Overlay tumor in color
plt.title(f"Axial Brain Slice (Z={slice_idx}) with U-Net Prediction")
plt.axis("off")

print("[*] Rendering graphical output...")
plt.show()