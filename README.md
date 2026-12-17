# LumiVision: Deep Learning-Based Low-Light Image Enhancement

LumiVision is a comparative study of traditional image enhancement and deep learning approaches for low-light image enhancement. It evaluates four classical image processing methods, a custom Convolutional Neural Network (CNN), and a lightweight U-Net trained from scratch.

The project also investigates whether applying noise reduction before enhancement improves image quality.

## Research Objectives

- Compare traditional image enhancement techniques with deep learning models.
- Develop and evaluate a custom CNN and a lightweight U-Net.
- Investigate the effect of noise reduction on enhancement performance.
- Evaluate image quality using PSNR, SSIM, MAE, and MSE.
- Compare different denoising strengths using image-level analysis and paired statistical tests.

## Methods

### Traditional Enhancement

- Histogram Equalization
- Contrast Limited Adaptive Histogram Equalization (CLAHE)
- Gamma Correction
- Retinex

### Deep Learning

- Custom CNN
- Lightweight U-Net

Both deep learning models are trained from scratch using paired low-light and normal-light images.

### Noise Reduction

OpenCV Fast Non-Local Means Denoising is evaluated as an optional preprocessing step.

Tested strengths:
- h = 3
- h = 5
- h = 7

The Streamlit application allows users to enable or disable noise reduction and adjust its strength.

## Dataset

This project uses the LOL-v1 paired low-light image dataset.

Dataset source: [Original RetinexNet repository](https://github.com/weichen582/RetinexNet)

Dataset organization:

```text
datasets/
└── LOL/
    ├── our485/
    │   ├── low/
    │   └── high/
    └── eval15/
        ├── low/
        └── high/
```

- Training pairs: 485
- Held-out evaluation pairs: 15
- Image dimensions in the original dataset: 600 × 400

Matching filenames are required between low-light and normal-light folders. The evaluation pairs are kept separate from model training.

## Experimental Setup

| Parameter | Configuration |
|---|---|
| Dataset | LOL-v1 |
| Training images | 485 paired images |
| Evaluation images | 15 paired images |
| Training resolution | 128 × 128 |
| Epochs | 20 |
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | L1 Loss |
| Validation split | 10% of training pairs |
| Deep learning models | CNN and U-Net |

Training was performed using GPU acceleration in Google Colab. Evaluation was performed locally using CPU inference.

## Evaluation Metrics

- **PSNR:** Measures pixel-level reconstruction quality. Higher values are better.
- **SSIM:** Measures structural similarity. Higher values are better.
- **MAE:** Measures mean absolute pixel error. Lower values are better.
- **MSE:** Measures mean squared pixel error. Lower values are better.

All quality metrics are calculated against the corresponding normal-light reference images.

## Preliminary Results

The following results are averages over the 15 held-out evaluation images.

### CNN Results

| Configuration | PSNR ↑ | SSIM ↑ | MAE ↓ | MSE ↓ |
|---|---:|---:|---:|---:|
| Without denoising | 18.18173 | 0.70670 | 0.11506 | 0.02089 |
| Denoising h=3 | **18.35670** | 0.73081 | **0.11338** | **0.02048** |
| Denoising h=5 | 18.34608 | **0.73118** | 0.11375 | 0.02057 |
| Denoising h=7 | 18.30902 | 0.71826 | 0.11419 | 0.02071 |

### U-Net Results

| Configuration | PSNR ↑ | SSIM ↑ | MAE ↓ | MSE ↓ |
|---|---:|---:|---:|---:|
| Without denoising | 16.51177 | 0.67252 | 0.13266 | 0.02822 |
| Denoising h=3 | 16.63623 | **0.68314** | **0.13095** | **0.02776** |
| Denoising h=5 | **16.63829** | 0.68056 | 0.13120 | 0.02782 |
| Denoising h=7 | 16.63209 | 0.67240 | 0.13143 | 0.02787 |

### Preliminary Observations

- CNN achieved higher image quality metrics than U-Net in these experiments.
- Denoising improved all four average quality metrics for both deep learning models.
- CNN with h=3 achieved the highest PSNR and lowest MAE and MSE among the tested CNN configurations.
- CNN with h=5 achieved the highest SSIM.
- U-Net with h=3 achieved the highest SSIM, lowest MAE, and lowest MSE.
- The effects of denoising varied across traditional enhancement methods.

## Statistical Analysis

Individual image results were compared using paired Wilcoxon signed-rank tests.

A total of 72 tests were performed across six enhancement methods, three denoising strengths, and four quality metrics.

A Bonferroni-adjusted significance threshold of approximately 0.000694 was used for exploratory interpretation.

For CNN and U-Net, SSIM improvements at h=3 met this adjusted threshold. CNN at h=5 also met the threshold.

These findings are preliminary and should be validated on larger evaluation datasets.

## Streamlit Application

LumiVision includes an interactive application for testing low-light image enhancement.

Features:
- Upload low-light images.
- Select from traditional and deep learning methods.
- Enable or disable noise reduction.
- Adjust denoising strength.
- Compare original and enhanced images.
- Download enhanced images.

Run the application:

```bash
python -m streamlit run app.py
```

## Installation

Python 3.11 is recommended.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Training

Train the CNN:

```bash
python train.py --model cnn --epochs 20
```

Train the U-Net:

```bash
python train.py --model unet --epochs 20
```

The best validation checkpoints are saved in the `checkpoints/` directory.

## Evaluation

Evaluate the seven enhancement methods without and with default denoising strength h=5:

```bash
python evaluate.py
```

Evaluate other denoising strengths:

```bash
python evaluate.py --denoise-strength 3
python evaluate.py --denoise-strength 7
```

Compare all tested strengths:

```bash
python compare_strengths.py
```

Run image-level analysis and paired Wilcoxon tests:

```bash
python per_image_analysis.py
```

## Project Structure

```text
LumiVision/
├──LOLdataset/
├── our485/
│   ├── low/
│   └── high/
└── eval15/
    ├── low/
    └── high/
├── checkpoints/
├── results/
├── app.py
├── data.py
├── models.py
├── traditional.py
├── train.py
├── evaluate.py
├── compare_strengths.py
├── per_image_analysis.py
├── test_denoise.py
├── requirements.txt
└── README.md
```

## Limitations and Future Work

- Evaluation currently uses only 15 held-out LOL-v1 image pairs.
- Models are trained using 128 × 128 resized images.
- Results may not generalize to other low-light datasets or real-world camera conditions.
- Denoising can introduce smoothing and additional computational cost.
- Processing-time measurements are preliminary and are not rigorous hardware benchmarks.
- Further evaluation on larger datasets, additional noise conditions, and repeated timing measurements is needed.

## Reproducibility and Dataset Use

The dataset, trained checkpoints, and experimental outputs are separate project assets. Users should obtain LOL-v1 from its original source and review its terms before use or redistribution.

Review the licenses of all dependencies before distribution.
