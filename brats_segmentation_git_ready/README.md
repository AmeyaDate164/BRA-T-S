# BraTS 3D Tumor Segmentation

This project builds a volumetric brain tumor segmentation pipeline for MRI data using a 3D U-Net implemented with MONAI. It includes a training pipeline, inference script, and a simple web UI/API demo for showcasing segmentation results.

## Highlights

- 3D MRI segmentation for BraTS-style data
- MONAI-based 3D U-Net training pipeline
- FastAPI inference API
- Streamlit frontend for interactive demo
- Supports inference on NIfTI inputs and result visualization workflow

## Project structure

- `train.py` — training pipeline and dataset loading
- `infer.py` — full-volume inference script
- `model.py` — model smoke-test / model design exploration
- `api.py` — FastAPI service for prediction endpoint
- `app.py` — Streamlit interface for frontend demo
- `dataset.py` / `preprocess.py` — dataset preparation utilities
- `data/archive/` — BraTS archive root (not committed by default)

## Data requirements

Place the BraTS dataset under:

```bash
data/archive/
```

For example:

```bash
data/archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/
```

The project expects patient folders containing MRI modalities such as:

- `*_flair.nii` or `*_flair.nii.gz`
- `*_t1.nii` or `*_t1.nii.gz`
- `*_t1ce.nii` or `*_t1ce.nii.gz`
- `*_t2.nii` or `*_t2.nii.gz`
- segmentation labels like `*_seg.nii*`

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train the model

```bash
python train.py --train-root data/archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData --val-root data/archive/BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData
```

## Run inference

```bash
python infer.py
```

This saves a prediction volume to `prediction_output.nii.gz`.

## Start the demo API

```bash
python api.py
```

## Start the Streamlit UI

```bash
streamlit run app.py
```

Then upload a NIfTI file in the app and trigger inference.

## Notes

- The trained model weights and dataset are intentionally excluded from Git by default.
- For a public GitHub showcase, keep only the code, configuration, and documentation in the repository.
- Large files like training data and `.pth` checkpoints should be stored separately or via Git LFS.

## License

This project is provided for educational and research demonstration purposes.
