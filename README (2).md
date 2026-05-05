---
title: Diabetic Retinopathy Detection
emoji: 🔬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.20.0"
app_file: app.py
pinned: false
license: apache-2.0
tags:
  - medical-imaging
  - ophthalmology
  - diabetic-retinopathy
  - vision-transformer
  - retfound
  - gradcam
---

# 🔬 Diabetic Retinopathy Detection — RETFound-Green ViT

> **Clinical Disclaimer:** This is a research prototype, **not** a certified medical device. Never use it as a substitute for a qualified ophthalmologist.

---

## What it does

Upload a retinal fundus photograph and get:

| Output | Description |
|---|---|
| **Graham-processed image** | What the model actually sees — illumination-normalized via Ben Graham's local contrast method |
| **GradCAM saliency map** | Jet-coloured overlay highlighting which retinal regions drove the DR score |
| **Grade probability chart** | Soft probability distribution across all 5 APTOS grades |
| **Prediction summary** | Predicted grade (0–4), raw score, and referral recommendation |

---

## DR Grading Scale (APTOS 2019)

| Grade | Label | Clinical meaning |
|---|---|---|
| 0 | No DR | No signs of diabetic retinopathy |
| 1 | Mild DR | Microaneurysms only |
| 2 | Moderate DR | More than just microaneurysms but less than severe |
| 3 | Severe DR | Many hemorrhages/exudates; neovascularisation risk |
| 4 | Proliferative DR | Neovascularisation / vitreous hemorrhage; urgent referral |

---

## Model

| Property | Value |
|---|---|
| Architecture | `vit_small_patch14_reg4_dinov2` (timm) |
| Backbone | RETFound-Green — ophthalmic foundation model pre-trained on green-channel fundus images |
| Input size | 384 × 384 |
| Output | Continuous score in [0, 4] → rounded to grade |
| Training data | APTOS 2019 Blindness Detection (3,662 images) |
| Loss | SmoothL1Loss (β = 0.5) |
| Metric | Quadratic weighted Cohen's κ |

### Training strategy
- **Warm-up phase** (epochs 0–4): freeze all except last 3 blocks + norm layer
- **Stage 1 unfreeze** (epoch 5): unfreeze blocks 9–11 + norm, LR → 1e-5
- **Full unfreeze** (epoch 10): all layers, LR → 5e-6
- **Scheduler**: CosineAnnealingLR over 15 epochs

---

## Preprocessing pipeline

```
Raw JPEG/PNG
     │
     ▼
Crop black borders  (threshold > 7 gray level)
     │
     ▼
Circle crop         (inscribed disc mask, square pad → crop again)
     │
     ▼
Resize to 384 × 384
     │
     ▼
Ben Graham normalisation
    img_norm = clip(4·img − 4·GaussianBlur(img, σ=10) + 128, 0, 255)
     │
     ▼
Normalise to [-1, 1]  (mean=0.5, std=0.5 per channel)
```

This normalization removes illumination gradients and is the single biggest
preprocessing improvement for APTOS-style fundus images.

---

## GradCAM for ViT

Standard CNN GradCAM doesn't work on transformers. This implementation:

1. Hooks the **last transformer block's output** (B × N_tokens × C)
2. Backpropagates the scalar DR score
3. Weights each patch token activation by its gradient mean over the channel dim
4. Reshapes the (27 × 27) patch grid → upsample to 384 × 384 with bicubic interpolation
5. Applies JET colormap + 55/45 blend with the Graham-processed image

---

## Repo structure

```
dr-detection-hf/
├── app.py              ← Gradio interface (entry point)
├── model.py            ← GreenRegressor architecture
├── preprocess.py       ← Graham preprocessing pipeline
├── gradcam.py          ← ViT GradCAM implementation
├── requirements.txt
├── README.md
└── vit_green_best.pth  ← trained weights (upload separately)
```

---

## Adding your weights

1. Train using the provided pipeline (or download from the accompanying Kaggle notebook)
2. Place `vit_green_best.pth` in the root of this Space
3. The app auto-detects it via `CHECKPOINT_PATH` env var (default: `"vit_green_best.pth"`)

Alternatively, set `CHECKPOINT_PATH` in Space secrets to point at a different file.

---

## Citation

If you use RETFound-Green, please cite the original paper:

```bibtex
@article{zhou2023foundation,
  title={A foundation model for generalizable disease detection from retinal images},
  author={Zhou, Yukun and others},
  journal={Nature},
  year={2023}
}
```
