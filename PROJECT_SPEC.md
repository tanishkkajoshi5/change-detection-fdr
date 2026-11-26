# COMPLETE PROJECT DEVELOPMENT SPECIFICATION

## Project title

**Statistically Calibrated Bi-Temporal Remote Sensing Change Detection with Conformal Prediction and False Discovery Rate Control**

## 1. YOUR ROLE

Act as a senior machine learning engineer, computer vision researcher, Python developer, and research assistant.

Your task is to BUILD a complete, working university research project inside the currently open VS Code workspace.

Do not merely explain how to build it. Create the actual folders, Python files, notebooks, configurations, tests, documentation, and report files.

I am a beginner in machine learning. Therefore:
- Use beginner-friendly Python.
- Write understandable code with meaningful variable names.
- Add comments explaining important operations.
- Explain the purpose of every major module.
- Avoid unnecessary advanced abstractions.
- Provide exact commands to run each stage.

Our deadline is one day. Prioritize a reliable working implementation and scientifically honest results.

## 2. PROJECT OBJECTIVE

The project detects changes between two satellite images of the same geographical area captured at different times.

Example:
- Image A: satellite image captured before construction.
- Image B: satellite image captured after construction.
- Output: a map highlighting newly constructed buildings or other changes.

The system must:

1. Load two temporally separated satellite images.
2. Predict pixel-level change probabilities using a deep learning model.
3. Use unchanged calibration observations to calculate conformal p-values.
4. Apply multiple-testing correction using Bonferroni and Benjamini-Hochberg (BH).
5. Produce binary change maps.
6. Evaluate conventional and statistically calibrated approaches.
7. Generate visual comparisons and quantitative results.
8. Provide a reproducible research workflow.

The main research contribution is the statistical calibration and false-discovery analysis, not simply training another image segmentation model.

## 3. DATASET

Use LEVIR-CD as the primary dataset.

Official dataset:
https://justchenhao.github.io/LEVIR/

Original BIT-CD repository:
https://github.com/justchenhao/BIT_CD

Inspect both sources and understand the actual dataset organization and model implementation.

Dataset requirements:
- Load before and after images correctly.
- Load their corresponding binary change masks.
- Preserve pair-to-mask correspondence.
- Handle image dimensions correctly.
- Normalize images appropriately.
- Support resizing if required by the model.
- Apply augmentation only to training samples.
- Preserve original image identifiers.
- Avoid data leakage between splits.

Use the official dataset splits where possible. Create a separate calibration subset from training data or another defensible image-level split, without using calibration data for model training or checkpoint selection.

Maintain separate:
- Training set
- Validation set
- Calibration set
- Test set

Split at the original image-pair or scene level before patch extraction. Never put patches from the same original image into different splits.

If official splits need modification, explain why and document the exact split procedure and random seed.

If the real dataset is unavailable, continue implementation with synthetic data. Never invent dataset download links.

## 4. BASELINE MODEL

Inspect the original BIT-CD implementation.

Determine:
- Architecture
- Dependencies
- Input dimensions
- Output dimensions
- Dataset format
- Training scripts
- Inference scripts
- Evaluation scripts

Use BIT-CD as the primary baseline if it can be made operational within the deadline.

Preserve the original copyright notices, license, and attribution. Do not remove its license or misrepresent the original authors' work.

If BIT-CD cannot run due to dependency or compatibility problems:
- Explain the problem.
- Implement a simpler Siamese U-Net fallback.
- Keep the model interface compatible with the rest of the project.
- Clearly identify which model was actually used.

Do not spend the entire day debugging an outdated dependency if a documented working fallback is available.

## 5. MODEL TRAINING AND INFERENCE

Implement:

- Dataset class
- Image preprocessing
- Training loop
- Validation loop
- Checkpoint saving
- Model loading
- Inference
- Baseline metrics

Use PyTorch where appropriate.

The model must output continuous change probabilities for each pixel.

For a two-class model, extract the probability for the changed class. Verify the actual output semantics and class index before implementation.

Use:
- Training data for parameter learning.
- Validation data for checkpoint selection and threshold tuning.
- Calibration data for conformal calibration only.
- Test data for final evaluation only.

Support:
- Google Colab GPU.
- Local VS Code execution.
- CPU debugging.

Save:
- Best model checkpoint.
- Training history.
- Validation metrics.
- Test probability maps.
- Calibration probability maps.
- Corresponding ground-truth masks.
- Image identifiers and experiment configuration.

Do not commit large checkpoints or arrays to ordinary GitHub storage.

## 6. CONFORMAL CALIBRATION

Implement conformal calibration as a separate module.

Null hypothesis:

H0: The testing unit has not changed.

Use unchanged calibration observations to construct a null score distribution.

For a test score s_j, implement:

p_j = (1 + count(s_i_cal >= s_j)) / (n + 1)

where:
- s_j is the test change score.
- s_i_cal are unchanged calibration scores.
- n is the number of calibration scores.

Interpretation:
- A high change score should produce a small p-value.
- A small p-value provides evidence against the no-change hypothesis.

Requirements:
- Extract unchanged calibration scores using calibration ground-truth masks.
- Preserve the correspondence between images, pixels, and masks.
- Implement efficient vectorized or chunked calculation.
- Avoid loading unnecessarily large arrays into memory.
- Ensure all p-values are within [0,1].
- Handle empty calibration data safely.
- Document the minimum possible p-value.
- Save p-value maps in their original spatial layout.
- Include unit tests with manually verifiable examples.

CRITICAL STATISTICAL REQUIREMENT:

Do not claim that pixel-level conformal calibration automatically guarantees valid spatial FDR control.

Spatially adjacent satellite pixels are dependent.

Explain:
- The exchangeability assumptions behind the conformal procedure.
- What is being treated as a calibration/testing unit.
- How spatial dependence affects validity.
- The distinction between marginal calibration validity and multiple-testing FDR control.

If pixels are used as units, state the limitations explicitly. Investigate image-level, block-level, or region-level calibration if feasible.

Do not claim a formal guarantee unless the assumptions and procedure justify it.

## 7. FALSE DISCOVERY RATE CONTROL

Implement the following methods separately.

### A. Fixed threshold

Classify pixels as changed when predicted change probability is at least 0.5.

### B. Validation-tuned threshold

Select the threshold using validation data only.

Never use test labels to select this threshold.

### C. Bonferroni correction

For m hypotheses and target level q, reject when:

p_j <= q/m

### D. Benjamini-Hochberg procedure

For m p-values:
1. Sort the p-values in ascending order.
2. Find the largest k satisfying:

p_(k) <= (k/m) * q

3. Reject all hypotheses whose p-values are at most p_(k).

Implement q values:
- 0.05
- 0.10
- 0.20

Implement BH as a reusable function that returns:
- Binary rejection decisions.
- Rejection threshold.
- Number of rejected hypotheses.
- Relevant metadata.

Test the implementation using small manually verifiable p-value examples.

Investigate the Benjamini-Heller or another justified region-level approach if appropriate to the project's research question.

Do not average pixel p-values and incorrectly describe the average as a valid region-level p-value.

If a defensible region-level method cannot be implemented in the available time, clearly mark it as future work.

Discuss the assumptions of BH. Do not automatically claim FDR guarantees under arbitrary spatial dependence.

## 8. EVALUATION

Implement the following metrics.

### Pixel-level metrics
- Precision
- Recall
- F1-score
- Intersection over Union
- Accuracy

### Statistical metrics
- Empirical False Discovery Rate
- Power / True Positive Rate
- FDR versus nominal q
- Power versus nominal q

Define:

FDR = E[V / max(R, 1)]

where:
- V = number of false discoveries.
- R = total number of rejected hypotheses.

Distinguish FDR from false positive rate.

Estimate empirical FDR across independent test images and/or repeated valid experimental runs. Clearly explain the experimental unit and limitations of estimating FDR from a single image.

### Object-level metrics

Implement:
- Connected component extraction.
- Object-level precision.
- Object-level recall.
- Object-level F1.
- A documented object-matching rule, such as an IoU matching threshold.

### Comparison methods

Compare:
1. Fixed threshold 0.5.
2. Validation-tuned threshold.
3. Bonferroni.
4. BH.
5. Conformal calibration + BH.
6. Region-level method, only if correctly implemented.

Create plots:
- FDR versus q.
- Power versus q.
- F1 comparison.
- IoU comparison.
- Original before/after image pairs.
- Ground truth masks.
- Predicted probability maps.
- Thresholded change maps.
- Conformal p-value maps.
- BH rejection maps.

Save figures inside figures/.

Do not fabricate any scores, metrics, or plots.

## 9. PROJECT STRUCTURE

Create the following modular structure:

change-detection-fdr/
│
├── README.md
├── PROJECT_SPEC.md
├── requirements.txt
├── .gitignore
│
├── baseline_BIT/
│
├── configs/
│   ├── dataset_config.yaml
│   ├── model_config.yaml
│   └── experiment_config.yaml
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_baseline_training.ipynb
│   ├── 03_baseline_inference.ipynb
│   ├── 04_conformal_calibration.ipynb
│   ├── 05_fdr_control.ipynb
│   └── 06_final_evaluation.ipynb
│
├── src/
│   ├── person1_baseline/
│   │   ├── dataset.py
│   │   ├── prepare_data.py
│   │   ├── create_splits.py
│   │   ├── train.py
│   │   ├── inference.py
│   │   └── evaluate_baseline.py
│   │
│   ├── person2_conformal/
│   │   ├── extract_null_scores.py
│   │   ├── calculate_pvalues.py
│   │   └── validate_calibration.py
│   │
│   ├── person3_fdr/
│   │   ├── bh.py
│   │   ├── bonferroni.py
│   │   ├── connected_components.py
│   │   └── region_testing.py
│   │
│   └── person4_evaluation/
│       ├── metrics.py
│       ├── empirical_fdr.py
│       ├── power.py
│       ├── object_f1.py
│       ├── compare_methods.py
│       └── plot_results.py
│
├── scripts/
│   ├── run_pipeline.py
│   ├── run_evaluation.py
│   └── visualize_results.py
│
├── tests/
│   ├── test_dataset.py
│   ├── test_conformal.py
│   ├── test_bh.py
│   └── test_metrics.py
│
├── data_splits/
│   └── LEVIR-CD/
│
├── outputs/
│   ├── baseline/
│   ├── calibration/
│   ├── conformal/
│   ├── fdr/
│   └── evaluation/
│
├── checkpoints/
├── figures/
└── report/
    ├── paper.tex
    └── references.bib

Create additional files only when useful.

Do not create empty files merely to make the directory look complete.

## 10. FOUR-PERSON TEAM DIVISION

Keep the four modules independent and easy to hand off.

Person 1: Dataset and baseline model
- Data loading.
- Data preprocessing.
- Image-level splits.
- Model integration.
- Training and inference.
- Probability map export.

Person 2: Conformal calibration
- Extract unchanged calibration scores.
- Calculate p-values.
- Validate calibration.
- Export p-value maps.

Person 3: FDR control
- Bonferroni.
- BH.
- Connected components.
- Region-level methodology investigation.
- Export binary rejection maps.

Person 4: Evaluation and report
- Metrics.
- Empirical FDR.
- Power.
- Object-level evaluation.
- Plots.
- Research report.

Define consistent data formats and filenames for every handoff.

At minimum, preserve:
- Image IDs.
- Array dimensions.
- Image ordering.
- Score ranges.
- Binary mask convention.
- Experiment configuration.
- Random seed.

Create a documentation page explaining the input and output of each module.

## 11. GOOGLE COLAB

Create notebooks that can run in Google Colab.

Include:
- Repository cloning.
- Drive mounting.
- GPU availability check.
- Dependency installation.
- Dataset path configuration.
- Model training.
- Model inference.
- Calibration.
- FDR processing.
- Evaluation.

Save large data, checkpoints, and outputs to Google Drive.

Use a configurable root path rather than hard-coding one person's Google Drive directory.

Example:

/content/drive/MyDrive/change-detection-fdr/

Explain which files must exist in Drive and where.

Colab runtime storage is temporary. Ensure important results are copied to Drive.

## 12. VS CODE

Provide exact Windows PowerShell commands for:
- Creating a virtual environment.
- Activating it.
- Installing dependencies.
- Running tests.
- Running synthetic examples.
- Running the actual pipeline.

Use a clean Python package/import structure.

Avoid personal machine-specific paths.

## 13. SYNTHETIC END-TO-END TEST

Create a small synthetic dataset that can test the complete pipeline without downloading LEVIR-CD.

Test:
1. Loading image pairs and masks.
2. Data preprocessing.
3. Model output shape.
4. Inference.
5. Conformal p-value calculation.
6. BH.
7. Bonferroni.
8. Metrics.
9. Plot generation.
10. Saving outputs.

Use synthetic data only to validate software functionality, not to claim real satellite change detection performance.

## 14. RESEARCH REPORT

Create report/paper.tex and report/references.bib.

Include:
1. Abstract.
2. Introduction.
3. Problem statement.
4. Objectives.
5. Related work.
6. Dataset.
7. Methodology.
8. Baseline architecture.
9. Conformal calibration.
10. FDR control.
11. Experimental setup.
12. Metrics.
13. Results.
14. Discussion.
15. Limitations.
16. Conclusion.
17. References.

Use real, verifiable academic references.

Do not invent publication details, experimental results, or citations.

Clearly distinguish completed experiments from planned experiments.

## 15. DEVELOPMENT PRIORITIES

Work in this order:

Priority 1:
- Inspect repository.
- Inspect environment.
- Create project structure.
- Set up dependencies.
- Create synthetic dataset.

Priority 2:
- Implement data loader.
- Integrate BIT or documented fallback.
- Implement inference.
- Export probability maps.

Priority 3:
- Implement conformal calibration.
- Implement BH and Bonferroni.
- Test statistical functions.

Priority 4:
- Implement metrics.
- Generate plots.
- Create Colab notebooks.

Priority 5:
- Write README.
- Write report template.
- Run end-to-end tests.
- Prepare final execution instructions.

If a dependency, dataset, or external download blocks one stage, continue with all independent work.

Do not waste the deadline on nonessential features.

## 16. FINAL QUALITY REQUIREMENTS

Before claiming completion:
- Run all relevant tests.
- Fix errors where possible.
- Verify module interfaces.
- Verify file paths.
- Verify that notebooks contain executable cells.
- Verify that generated outputs are saved correctly.
- Verify that no secrets or large data are tracked by Git.
- Verify that the README instructions match the actual files.
- Verify that the project works on synthetic data.

Never claim that an experiment ran unless it actually ran.

Never claim that a statistical guarantee holds unless its assumptions and procedure justify it.

Never silently replace BIT with another model.

Do not automatically push to GitHub. First show me the Git changes and ask for approval.

## 17. FINAL RESPONSE

When finished, give me:

1. What was implemented.
2. The files created and modified.
3. What tests passed.
4. What tests failed.
5. Whether BIT-CD or the fallback model was used.
6. Whether the real LEVIR-CD dataset was actually processed.
7. Whether GPU training was actually completed.
8. Which results are real and which are synthetic tests.
9. Exact commands to run the complete project.
10. Exact instructions to run it in Google Colab.
11. The remaining tasks requiring human input.
12. Any scientific limitations that must be disclosed in the presentation.

Start with repository inspection and continue through implementation. Do not stop after providing a plan.