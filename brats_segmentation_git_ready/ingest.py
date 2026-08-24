import nibabel as nib
import matplotlib.pyplot as plt

# 1. Load the 3D NIfTI file
file_path = 'sample_t1.nii.gz'
print(f"Loading {file_path}...")
nifti_img = nib.load(file_path)

# 2. Extract the Voxel Array
voxel_data = nifti_img.get_fdata()
print("\n--- Tensor Structure ---")
print("Voxel Grid Shape (Z, Y, X):", voxel_data.shape)

# 3. Extract the Affine Matrix
affine_matrix = nifti_img.affine
print("\n--- Physical Coordinates ---")
print("Affine Matrix:\n", affine_matrix)

# 4. Visualize the Middle Slice (Axial Plane)
# We find the middle of the Z-axis (depth) by dividing the shape by 2
mid_slice_idx = voxel_data.shape[0] // 2 
plt.imshow(voxel_data[mid_slice_idx, :, :], cmap='gray')
plt.title(f"Brain Cross-Section (Slice {mid_slice_idx})")
plt.axis('off')
plt.show()