"""
Build a MONAI Dataset for multi-modal BraTS-like data and print batch shapes.

This script:
- Parses the ./data folder for two patient folders
- Builds `data_dicts` where each entry is {'image': [flair,t1,t1ce,t2], 'label': seg}
- Constructs a MONAI Compose pipeline with LoadImaged, EnsureChannelFirstd, Spacingd
- Creates a MONAI Dataset and PyTorch DataLoader (batch_size=1)
- Iterates once and prints the final shapes of 'image' and 'label' tensors
"""

import os
import glob
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Spacingd
from monai.data import Dataset
from torch.utils.data import DataLoader
import torch


def build_data_dicts(data_root='./data', max_patients=2):
    data_dicts = []

    # Find patient folders under data_root
    pat_dirs = sorted([d for d in glob.glob(os.path.join(data_root, '*')) if os.path.isdir(d)])
    pat_dirs = pat_dirs[:max_patients]

    for p in pat_dirs:
        # Find modality files using patterns
        flair = glob.glob(os.path.join(p, '*_flair.nii*'))
        t1 = glob.glob(os.path.join(p, '*_t1.nii*'))
        t1ce = glob.glob(os.path.join(p, '*_t1ce.nii*'))
        t2 = glob.glob(os.path.join(p, '*_t2.nii*'))
        seg = glob.glob(os.path.join(p, '*_seg.nii*'))

        # Require that all modalities exist for the mock patient
        if not (flair and t1 and t1ce and t2 and seg):
            print(f"Skipping {p}: missing one or more modality files")
            continue

        images = [flair[0], t1[0], t1ce[0], t2[0]]
        label = seg[0]

        data_dicts.append({'image': images, 'label': label})

    return data_dicts


def create_pipeline():
    transforms = Compose([
        LoadImaged(keys=['image', 'label']),
        EnsureChannelFirstd(keys=['image', 'label']),
        Spacingd(keys=['image', 'label'], pixdim=(1.0, 1.0, 1.0), mode=('bilinear', 'nearest')),
    ])
    return transforms


def main():
    data_root = './data'
    data_dicts = build_data_dicts(data_root=data_root, max_patients=2)

    if not data_dicts:
        raise RuntimeError('No patient data found in ./data. Ensure files exist.')

    print('Constructed data_dicts:')
    for d in data_dicts:
        print(' - image:', d['image'])
        print('   label:', d['label'])

    pipeline = create_pipeline()
    dataset = Dataset(data=data_dicts, transform=pipeline)
    loader = DataLoader(dataset, batch_size=1)

    # Iterate once and print shapes
    for batch in loader:
        # MONAI returns numpy arrays here (since we didn't add ToTensord),
        # convert to torch tensors explicitly to print "tensor" shapes
        image = torch.as_tensor(batch['image'])
        label = torch.as_tensor(batch['label'])

        print('\nBatch keys:', list(batch.keys()))
        print('Aggregated image tensor shape:', image.shape)
        print('Aggregated label tensor shape:', label.shape)
        break


if __name__ == '__main__':
    main()
