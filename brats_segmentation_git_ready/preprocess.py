"""
3D Medical Image Segmentation Pipeline using MONAI Transforms

This script demonstrates a complete preprocessing pipeline for 3D medical images
using MONAI's dictionary-based transforms. The pipeline includes:
1. Loading NIfTI files
2. Ensuring channel-first format
3. Resampling to isotropic 1.0mm x 1.0mm x 1.0mm spacing
4. Z-score intensity normalization based on non-zero voxels
"""

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    NormalizeIntensityd,
)
import torch
import os


def create_segmentation_pipeline():
    """
    Create a MONAI Compose pipeline for medical image segmentation.
    
    Returns:
        Compose: A MONAI Compose pipeline with dictionary-based transforms
    """
    pipeline = Compose([
        # Step 1: Load NIfTI files
        LoadImaged(keys=['image', 'label']),
        
        # Step 2: Ensure channel dimension is first
        EnsureChannelFirstd(keys=['image', 'label']),
        
        # Step 3: Resample to isotropic 1.0mm x 1.0mm x 1.0mm spacing
        # Using bilinear interpolation for images and nearest-neighbor for labels
        Spacingd(
            keys=['image'],
            pixdim=(1.0, 1.0, 1.0),
            mode='bilinear',
        ),
        Spacingd(
            keys=['label'],
            pixdim=(1.0, 1.0, 1.0),
            mode='nearest',
        ),
        
        # Step 4: Normalize intensity using Z-score (only for image key)
        # Uses only non-zero background voxels for mean/std calculation
        NormalizeIntensityd(
            keys=['image'],
            nonzero=True,
            channel_wise=True,
        ),
    ])
    
    return pipeline


def test_pipeline_with_sample_data():
    """
    Test the segmentation pipeline with sample mock data.
    """
    # Define the workspace path
    workspace_path = '/home/ameya/Ameya/brats_segmentation'
    
    # Create mock data dictionary
    # Using the sample NIfTI file that exists in the workspace
    mock_data = {
        'image': os.path.join(workspace_path, 'sample_t1.nii.gz'),
        'label': os.path.join(workspace_path, 'sample_t1.nii.gz'),
    }
    
    print("=" * 70)
    print("3D Medical Image Segmentation Pipeline Test")
    print("=" * 70)
    print(f"\nInput mock data dictionary:")
    print(f"  image: {mock_data['image']}")
    print(f"  label: {mock_data['label']}")
    print()
    
    # Create the pipeline
    pipeline = create_segmentation_pipeline()
    print("Pipeline created successfully with the following transforms:")
    print("  1. LoadImaged - Load NIfTI files")
    print("  2. EnsureChannelFirstd - Ensure channel dimension is first")
    print("  3. Spacingd - Resample to 1.0mm x 1.0mm x 1.0mm spacing")
    print("  4. NormalizeIntensityd - Z-score normalization on non-zero voxels")
    print()
    
    # Execute the pipeline
    try:
        print("Executing pipeline...")
        processed_data = pipeline(mock_data)
        
        # Extract and print results
        image_tensor = processed_data['image']
        label_tensor = processed_data['label']
        
        print("\n" + "=" * 70)
        print("PIPELINE EXECUTION RESULTS")
        print("=" * 70)
        print(f"\nImage tensor shape: {image_tensor.shape}")
        print(f"  - Channels: {image_tensor.shape[0]}")
        print(f"  - Depth (Z): {image_tensor.shape[1]}")
        print(f"  - Height (Y): {image_tensor.shape[2]}")
        print(f"  - Width (X): {image_tensor.shape[3]}")
        print(f"Image data type: {image_tensor.dtype}")
        print(f"Image value range: [{image_tensor.min():.4f}, {image_tensor.max():.4f}]")
        
        print(f"\nLabel tensor shape: {label_tensor.shape}")
        print(f"Label data type: {label_tensor.dtype}")
        print(f"Label unique values: {torch.unique(label_tensor).tolist()}")
        
        print(f"\nImage tensor (first few values):\n{image_tensor[0, :3, :3, :3]}")
        
        print("\n" + "=" * 70)
        print("Pipeline execution completed successfully!")
        print("=" * 70)
        
        return processed_data
        
    except Exception as e:
        print(f"\nError during pipeline execution: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("\nNote: Ensure MONAI is installed with: pip install monai[nibabel]")
        raise


if __name__ == '__main__':
    # Test the pipeline with sample data
    processed_data = test_pipeline_with_sample_data()
