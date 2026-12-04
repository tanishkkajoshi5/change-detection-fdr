# Statistically Calibrated Bi-Temporal Change Detection with Conformal Prediction and False Discovery Rate Control

## 1. Project Overview

Remote sensing change detection is the process of identifying changes in geographical areas using satellite images captured at different points in time.

This project explores a statistically calibrated approach to bi-temporal change detection by combining deep learning, conformal prediction, and multiple hypothesis testing procedures.

Given two satellite images of the same geographical location captured at different times, the system identifies changed pixels and evaluates whether the detected changes can be controlled using statistical procedures.

The project combines:

- Deep Learning for pixel-level change detection.
- Conformal Prediction for generating statistically calibrated p-values.
- Benjamini–Hochberg (BH) procedure for False Discovery Rate (FDR) control.
- Bonferroni correction for conservative multiple hypothesis testing.
- Quantitative evaluation to compare conventional and statistically calibrated detection methods.

**Dataset:** LEVIR-CD  
**Deep Learning Model:** Siamese U-Net (implemented fallback architecture)  
**Framework:** PyTorch  
**Execution Environment:** Google Colab with NVIDIA Tesla T4 GPU

---

## 2. Objectives

The main objectives of this project are:

1. Develop a deep learning model to detect changes between two satellite images.
2. Generate pixel-level change probability maps.
3. Apply conformal calibration using unchanged observations.
4. Convert model scores into conformal p-values.
5. Apply BH and Bonferroni procedures to control false discoveries.
6. Compare statistically calibrated detection against conventional threshold-based detection.
7. Evaluate performance using Precision, Recall, F1-score, IoU, and empirical False Discovery Proportion.

---

## 3. Dataset

The project uses the **LEVIR-CD (Large-scale Building Change Detection) dataset**, which contains pairs of high-resolution remote sensing images captured at different times.

Each image pair consists of:

- **Image A:** Satellite image captured at the earlier time.
- **Image B:** Satellite image captured at the later time.
- **Label:** Ground-truth binary change mask.

The dataset contains 637 image pairs, divided as follows:

| Split | Image Pairs |
|---|---:|
| Training | 445 |
| Validation | 64 |
| Testing | 128 |
| Total | 637 |

The original training split was further divided into:

| Subset | Image Pairs |
|---|---:|
| Model Training | 378 |
| Calibration | 67 |
| Total | 445 |

The calibration subset is used to obtain scores from unchanged pixels. It is kept separate from model training and validation.

All images are resized to 256 × 256 pixels for model processing.

**Important:** The dataset is not included in this repository. Users must download LEVIR-CD separately and organise it according to the data contract in `docs/data_contract.md`.

---

## 4. Methodology

The complete methodology consists of five major stages.

### 4.1 Data Preprocessing

The input consists of two satellite images of the same geographical location.

The images are:
- Loaded as corresponding image pairs.
- Resized to 256 × 256 pixels.
- Converted into tensors.
- Normalised to the range [0, 1].
- Paired with their corresponding binary change masks.

The dataset is divided into training, validation, calibration, and testing subsets to prevent information leakage between the different stages.

### 4.2 Deep Learning-Based Change Detection

A Siamese U-Net architecture is used to identify changes between two satellite images.

A Siamese network processes two input images using shared feature-extraction weights. This allows the network to learn meaningful representations of both images.

The extracted features are compared and passed through a decoder to generate a pixel-level change map.

The output is a probability map in which each pixel represents the predicted probability of change.

A sigmoid function converts the model output into probabilities between 0 and 1.

**Model note:** The original BIT-CD implementation was considered during project development, but the final experiments reported here use the implemented Siamese U-Net fallback architecture. The reported results must therefore be attributed to Siamese U-Net, not BIT-CD.

### 4.3 Conformal Prediction

Conformal prediction is used to convert model scores into p-values by comparing test observations against a separate calibration set.

The calibration set consists of unchanged pixels identified using the ground-truth masks.

Let:

- $s_i^{cal}$ represent calibration nonconformity scores from unchanged pixels.
- $s_j$ represent the test nonconformity score.
- $n$ represent the number of calibration observations.

The conformal p-value is calculated as:

$$
p_j =
\frac{
1+\sum_{i=1}^{n}\mathbf{1}(s_i^{cal}\geq s_j)
}{
n+1
}
$$

Here, $\mathbf{1}$ is an indicator function that equals 1 when the condition is true and 0 otherwise.

A small p-value indicates that the test pixel is unusual compared with the calibration distribution of unchanged pixels.

This allows the system to identify pixels that are more likely to represent changes.

### 4.4 False Discovery Rate Control

When testing thousands or millions of pixels, some unchanged pixels may incorrectly be classified as changed.

Multiple hypothesis testing procedures are therefore applied to control false discoveries.

#### A. Benjamini–Hochberg Procedure

The BH procedure controls the False Discovery Rate under suitable statistical assumptions.

Steps:

1. Sort the p-values in ascending order.
2. Let $p_{(1)}, p_{(2)}, \ldots, p_{(m)}$ be the sorted p-values.
3. Select a target FDR level $q$.
4. Find the largest index $k$ satisfying:

$$
p_{(k)} \leq \frac{k}{m}q
$$

5. Reject the null hypotheses corresponding to the first $k$ sorted p-values.

The parameter $q$ controls the target false discovery level.

#### B. Bonferroni Correction

Bonferroni correction is a more conservative multiple testing procedure.

The rejection threshold is:

$$
p_j \leq \frac{\alpha}{m}
$$

where:

- $\alpha$ is the significance level.
- $m$ is the total number of hypotheses.

Bonferroni correction reduces false positives but may also reduce the number of correctly detected changes.

### 4.5 Evaluation

The project compares four approaches:

1. Fixed threshold of 0.5.
2. Validation-selected threshold.
3. Conformal Prediction + BH.
4. Conformal Prediction + Bonferroni.

The evaluation uses:

- Precision
- Recall
- F1-score
- Intersection over Union (IoU)
- Empirical False Discovery Proportion

---

## 5. Experimental Setup

| Parameter | Configuration |
|---|---|
| Dataset | LEVIR-CD |
| Input Image Size | 256 × 256 |
| Model | Siamese U-Net |
| Framework | PyTorch |
| Training Epochs | 30 |
| Hardware | NVIDIA Tesla T4 GPU |
| Random Seed | 7 |
| Training Samples | 378 |
| Calibration Samples | 67 |
| Validation Samples | 64 |
| Testing Samples | 128 |
| FDR Levels | 0.05, 0.10, 0.20 |

The validation set is used to select the conventional probability threshold.

The calibration set is used for conformal calibration.

The test set is used for final performance evaluation.

---

## 6. Experimental Results

The following table presents the mean per-image test metrics obtained from the 128 test image pairs.

| Method | q | Precision | Recall | F1-score | IoU | Empirical FDP |
|---|---:|---:|---:|---:|---:|---:|
| Fixed Threshold | — | 0.6208 | 0.6490 | **0.6233** | **0.5595** | 0.2854 |
| Validation Threshold | — | 0.6486 | 0.6156 | 0.6192 | 0.5561 | 0.2576 |
| Conformal + BH | 0.05 | 0.5738 | 0.2490 | 0.3110 | 0.3143 | 0.0356 |
| Conformal + BH | 0.10 | 0.6068 | 0.3492 | 0.4002 | 0.3922 | 0.0651 |
| Conformal + BH | 0.20 | 0.5821 | 0.4607 | 0.4653 | 0.4446 | 0.1367 |
| Conformal + Bonferroni | 0.05 | 0.4605 | 0.0101 | 0.0195 | 0.0883 | 0.0004 |
| Conformal + Bonferroni | 0.10 | 0.4755 | 0.0132 | 0.0252 | 0.0913 | 0.0010 |
| Conformal + Bonferroni | 0.20 | 0.6077 | 0.0234 | 0.0435 | 0.1015 | 0.0017 |

**Note:** Values are mean per-image metrics, rounded to four decimal places. Empirical FDP is the observed proportion of false discoveries among rejected pixels, averaged across images. It is not a theoretical FDR guarantee.

### 6.1 Interpretation of Results

**Conventional threshold-based detection**

The fixed 0.5 threshold achieved the highest mean F1-score of 0.6233 and IoU of 0.5595.

The validation-selected threshold achieved a slightly lower F1-score of 0.6192.

**Conformal Prediction + BH**

The BH procedure reduced the observed empirical FDP as the target q level changed.

At q = 0.05, the empirical FDP was 0.0356, compared with 0.2854 for the fixed threshold.

However, this reduction came with lower recall and F1-score.

Increasing q from 0.05 to 0.20 increased recall from 0.2490 to 0.4607, showing the trade-off between detecting more changes and limiting false discoveries.

**Conformal Prediction + Bonferroni**

Bonferroni correction was highly conservative.

At q = 0.05, it achieved an empirical FDP of 0.0004 but a recall of only 0.0101.

This indicates that very few changed pixels were detected.

Overall, the results demonstrate a trade-off between detection performance and false discovery reduction.

---

## 7. Visual Results

The following figures are generated from the final experimental evaluation and are stored in `results/figures/`.

### 7.1 Training Performance

The model was trained for 30 epochs. The training loss decreased from 0.5094 in epoch 1 to 0.0497 in epoch 30. The validation F1-score (at threshold 0.5) was 0 for the first three epochs, fluctuated during training, and reached its highest value of 0.7702 at epoch 28.

**Training Loss**

![Training Loss](results/figures/training_loss.png)

**Validation F1-score**

![Validation F1](results/figures/validation_f1.png)

### 7.2 Statistical Evaluation

**F1-score Comparison**

Conventional thresholding achieves the highest F1-score, followed by Conformal + BH. Conformal + Bonferroni scores very low because it detects very few changed pixels.

![F1 Comparison](results/figures/f1_comparison.png)

**IoU Comparison**

![IoU Comparison](results/figures/iou_comparison.png)

**Empirical False Discovery Proportion vs q**

Both conformal procedures keep the observed false discovery proportion lower than the conventional thresholds (0.2854 and 0.2576). Conformal + BH rises with q, from 0.0356 at q = 0.05 to 0.1367 at q = 0.20. Conformal + Bonferroni stays below 0.002 throughout.

![FDR vs q](results/figures/fdr_vs_q.png)

**Detection Recall (Power) vs q**

Recall of Conformal + BH grows from 0.2490 to 0.4607 as q increases, while Conformal + Bonferroni stays near zero (0.0101 to 0.0234).

![Power / Recall vs q](results/figures/power_vs_q.png)

**Precision–Recall Comparison**

![Precision Recall](results/figures/precision_recall.png)

### 7.3 Example Change Detection

The figure below shows one test example: the before and after images, the ground-truth change mask, the predicted change probability, the conformal "1 − p-value" map, and the final BH rejection map. BH rejects the strongest building-change regions while leaving most unchanged background untouched, but it recovers only part of the ground-truth change area, consistent with the lower recall reported above.

![Example Change Maps](results/figures/pipeline_example_maps.png)

The visualisations compare conventional change detection with statistically calibrated detection methods.

---

## 8. Project Structure

```text
change-detection-fdr/
│
├── configs/
│   ├── dataset_config.yaml
│   ├── experiment_config.yaml
│   └── model_config.yaml
│
├── docs/
│   └── data_contract.md
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_baseline_training.ipynb
│   ├── 03_baseline_inference.ipynb
│   ├── 04_conformal_calibration.ipynb
│   ├── 05_fdr_control.ipynb
│   └── 06_final_evaluation.ipynb
│
├── report/
│   ├── paper.tex
│   └── references.bib
│
├── results/
│   ├── figures/
│   ├── metrics/
│   └── tables/
│
├── scripts/
│   ├── create_splits.py
│   ├── create_synthetic_data.py
│   └── run_pipeline.py
│
├── src/
│   └── change_detection/
│       ├── conformal.py
│       ├── data.py
│       ├── fdr.py
│       ├── metrics.py
│       ├── model.py
│       ├── training.py
│       └── visualize.py
│
├── tests/
│   ├── test_bh.py
│   ├── test_conformal.py
│   ├── test_dataset.py
│   └── test_metrics.py
│
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 9. Installation and Execution

### Requirements

- Python 3.10 or later, subject to dependency compatibility.
- PyTorch.
- NumPy.
- SciPy.
- Pillow.
- Matplotlib.
- PyYAML.

### Step 1: Clone the repository

```bash
git clone https://github.com/tanishkkajoshi5/change-detection-fdr.git

cd change-detection-fdr
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

For GPU execution, install a PyTorch build compatible with the available CUDA environment if the requirements file does not already provide one.

### Step 3: Download the dataset

Download the LEVIR-CD dataset separately and organise it as described in:

`docs/data_contract.md`

The expected directory structure is:

```text
LEVIR-CD/
│
├── A/
├── B/
└── label/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

Each list file contains the image filenames belonging to its respective split.

### Step 4: Create training and calibration splits

```bash
python scripts/create_splits.py /path/to/LEVIR-CD --seed 7 --calibration-fraction 0.15
```

### Step 5: Run the complete experiment

```bash
python scripts/run_pipeline.py \
    --data /path/to/LEVIR-CD \
    --out outputs/levir \
    --size 256 \
    --epochs 30
```

The pipeline trains the model, performs calibration, generates test predictions, applies multiple testing procedures, evaluates the results, and saves the experiment outputs.

### Step 6: Run unit tests

```bash
pytest -q
```

---

## Running with Synthetic Data

To run the pipeline without downloading the LEVIR-CD dataset:
"python scripts/run_pipeline.py --synthetic --epochs 3 --size 256"


## 10. Limitations and Research Considerations

Although the experimental results demonstrate the usefulness of combining conformal calibration with multiple testing procedures, some limitations must be considered.

1. **Spatial Dependence:** Satellite image pixels are spatially dependent. Nearby pixels often share similar characteristics. Standard conformal calibration and the classical BH procedure do not automatically provide formal pixel-level FDR guarantees under arbitrary spatial dependence.

2. **Calibration Assumptions:** Conformal prediction relies on exchangeability assumptions. Spatial dependence and differences between calibration and test distributions may affect calibration validity.

3. **Conservative Detection:** Bonferroni correction can be overly conservative when testing a very large number of pixels, resulting in low recall.

4. **Detection Trade-off:** Lower false discovery proportions may come at the cost of missing actual changes.

5. **Model Architecture:** The reported experiments use a Siamese U-Net fallback implementation rather than the original BIT-CD architecture.

6. **Dataset Generalisation:** The experiments are performed on LEVIR-CD. Performance on other geographical regions, satellite sensors, or datasets requires further evaluation.

Therefore, the empirical results should be interpreted as experimental observations rather than proof of formal spatial FDR control.

---

## 11. Future Scope

Potential improvements include:

- Exploring region-level change detection instead of testing every pixel independently.
- Investigating methods that account for spatial dependence.
- Evaluating alternative calibration strategies.
- Comparing additional deep learning architectures.
- Testing on multiple remote sensing datasets.
- Improving detection performance while maintaining low false discovery proportions.

---

## 12. Conclusion

This project presents an experimental framework for statistically calibrated bi-temporal remote sensing change detection.

A Siamese U-Net model is used to generate pixel-level change probabilities. Conformal prediction converts model scores into p-values using unchanged calibration observations. The Benjamini–Hochberg and Bonferroni procedures are then applied to study false discovery reduction.

The experiments demonstrate that statistical multiple testing procedures can substantially reduce observed false discoveries, but this comes with a trade-off in recall and overall detection performance.

The project highlights the importance of combining deep learning with statistical calibration when developing reliable remote sensing change detection systems.

---

## 13. Repository

**GitHub:** https://github.com/tanishkkajoshi5/change-detection-fdr

**Dataset:** LEVIR-CD

**Project Type:** Research / Deep Learning / Remote Sensing / Statistical Calibration

**Keywords:** Change Detection, Remote Sensing, Siamese U-Net, Conformal Prediction, P-values, False Discovery Rate, Benjamini–Hochberg, Bonferroni Correction, Satellite Imagery.
