---
title: SurfaceGuard AI
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# SurfaceGuard AI

Industrial surface defect segmentation using a trained PyTorch U-Net with an EfficientNet-B3 encoder.

## Model details

- Architecture: `segmentation_models_pytorch.Unet`
- Encoder: EfficientNet-B3
- Input channels: 3 (RGB)
- Output classes: 5 (background + defect_a, defect_b, defect_c, defect_d)
- Model input size: 128 × 800
- Normalization: ImageNet mean and standard deviation
- Inference: four-way horizontal/vertical flip test-time augmentation

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Place `unet_efficientnet_b3_best.pth` beside `app.py`.

## Deploy

This Space uses the Docker SDK to run Streamlit, which is the current Hugging Face deployment route for Streamlit apps.

The checkpoint is approximately 53 MB. Upload it with the other project files. For Git uploads, use Git LFS if prompted.

## Preprocessing note

The training notebook reads images as RGB, converts values to [0, 1], and applies ImageNet normalization. This app resizes uploads to 128 × 800 before normalization. Confirm that this matches the source image dimensions and evaluate on held-out examples before relying on predictions.
