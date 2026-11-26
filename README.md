# Statistically calibrated bi-temporal change detection

This repository provides a reproducible research workflow for paired satellite images. The software is implemented and can be exercised on a small generated dataset. **No LEVIR-CD experiment or performance result is included yet.**

## What is included

- Matched image-pair/mask loader for `A/`, `B/`, `label/`, `list/` folders.
- Image-level calibration split and synchronized train-only flips.
- A compact Siamese U-Net fallback written in PyTorch. It is not BIT-CD.
- Training, validation checkpoint selection, probability maps, conformal upper-tail p-values, Bonferroni, and Benjamini-Hochberg.
- Pixel and connected-component object metrics and image visualizations.
- Synthetic end-to-end workflow and unit tests.

BIT-CD's official repository documents Python 3.6, PyTorch 1.6, and torchvision 0.7. That old stack does not match this Python 3.13 environment, so this project uses the local fallback model and does not redistribute BIT-CD code. See [the original BIT-CD repository](https://github.com/justchenhao/BIT_CD) and [the LEVIR-CD page](https://justchenhao.github.io/LEVIR/) for their code, data, license, and academic-use conditions.

## Windows PowerShell setup

The existing `.venv` is local and ignored by Git. For a fresh environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation depends on the available operating system/GPU. The current tested environment has CPU-only PyTorch. For a supported CUDA build, install the matching PyTorch command from [pytorch.org](https://pytorch.org/get-started/locally/). Python 3.11 is recommended for broad wheel support; the existing runtime is Python 3.13.7.

## Quick start: synthetic data

Run unit tests, then the full two-epoch software demonstration:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_pipeline.py --synthetic --epochs 2 --size 64
```

This generates 20 toy image pairs at `data_splits/synthetic/`, trains a small model, and writes outputs to `outputs/run/`. The resulting maps and metrics verify software wiring only; they are not satellite observations or research findings. Use `--out outputs/my_run` for another run.

## LEVIR-CD data setup

1. Download the academic-use dataset from the official [LEVIR-CD page](https://justchenhao.github.io/LEVIR/) (Google Drive or Baidu Drive links are maintained by the dataset authors).
2. Extract it so these paths exist under `data_splits/LEVIR-CD/`:

   ```text
   A/                 before images
   B/                 after images
   label/             binary masks (white/255 means changed)
   list/train.txt     image file names, one per line
   list/val.txt
   list/test.txt
   ```

   Names in each list must match files in all three folders. The loader accepts PNG/JPG/TIFF. The official BIT/LEVIR-style organization uses `A`, `B`, `label`, and split lists. Check the terms on the official page: the data are for academic use and not commercial use.
3. Create a held-out calibration subset from official training names, at the original image-pair level:

   ```powershell
   .\.venv\Scripts\python.exe scripts\create_splits.py data_splits\LEVIR-CD --seed 7 --calibration-fraction 0.15
   ```

   This preserves original `train.txt` and writes `train_model.txt` plus `calibration.txt`. The pipeline trains only on `train_model`; calibration is reserved for null scores. Do not reuse calibration images for validation or test.
4. Start with a brief smoke run, then set a larger image size and epoch count:

   ```powershell
   .\.venv\Scripts\python.exe scripts\run_pipeline.py --data data_splits/LEVIR-CD --out outputs/levir --size 256 --epochs 30
   ```

The authors describe 637 pairs of 1024×1024 images. Resizing to 256×256 lowers memory needs and detail. The provided quick pipeline resizes whole scenes; for serious training, patch sampling must happen *after* splitting by original image ID.

## Outputs

- `outputs/<run>/checkpoints/best.pt`, `training_history.json`
- `outputs/<run>/calibration/unchanged_scores.npy`
- `outputs/<run>/conformal/*.npz` with image ID, probability, p-value, and mask
- `outputs/<run>/fdr/*.npy` rejection masks
- `outputs/<run>/evaluation/per_image_metrics.json`
- `outputs/<run>/figures/` example maps and BH FDR/power curves
- `outputs/<run>/run_metadata.json` records model, seed, device, data type, and caveats

Use `python scripts/run_pipeline.py --help` to inspect options. Outputs, data, and model checkpoints are ignored by Git.

## Interpretation and scientific limits

For unchanged calibration scores (S_i), this implementation calculates (p=(1+\#\{i:S_i\ge s\})/(n+1)). It pools unchanged **pixels** over calibration images. The smallest possible p-value is `1/(n+1)`. Exchangeability would need calibration and tested null units to be exchangeable. Adjacent pixels are spatially dependent, and pooled pixels also share scene-specific effects; this does not establish exchangeability. Therefore the p-values are exploratory and neither split-conformal validity nor FDR control is claimed for this pixel-level design.

BH is applied separately to each test image's pixels at q=0.05, 0.10, and 0.20; Bonferroni is also included. Its usual FDR guarantee depends on independence or suitable positive dependence, not arbitrary spatial dependence. Reported “empirical FDR” is the average per-image false discovery proportion, a finite-sample descriptive estimate across available test images, not a guarantee. A single image's false discovery proportion is not itself the expectation in the formal FDR definition. Region-level valid testing is future work; object scores are not incorrectly presented as region p-values.

## Google Colab

1. Open a GPU runtime, clone your repository, and mount Drive:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content
   !git clone https://github.com/tanishkkajoshi5/change-detection-fdr.git
   %cd /content/change-detection-fdr
   !pip install -r requirements.txt
   import torch
   print(torch.cuda.is_available())
   ```

2. Put the extracted dataset in `/content/drive/MyDrive/change-detection-fdr/data_splits/LEVIR-CD/` using the layout above. Keep large images and checkpoints in Drive. Copy or clone the code to the Colab runtime and run:

   ```python
   !python scripts/create_splits.py /content/drive/MyDrive/change-detection-fdr/data_splits/LEVIR-CD
   !python scripts/run_pipeline.py --data /content/drive/MyDrive/change-detection-fdr/data_splits/LEVIR-CD --out /content/drive/MyDrive/change-detection-fdr/outputs/levir --size 256 --epochs 30
   ```

   For a code-only trial, use `--synthetic --out /content/drive/MyDrive/change-detection-fdr/outputs/synthetic`. Colab's local disk is temporary; use Drive paths for input and outputs. Never upload dataset files or large checkpoints to ordinary GitHub storage.

## Project map

Core module inputs/outputs and caveats are documented in [`docs/data_contract.md`](docs/data_contract.md). Configuration examples are in `configs/`; automated tests are in `tests/`; the paper draft is in `report/paper.tex`. The `.ipynb` guides in `notebooks/` are runnable in Colab.
