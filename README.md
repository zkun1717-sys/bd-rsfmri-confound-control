# Bipolar disorder classification under confound control

Analysis code for *Evaluating resting-state fMRI classification performance for bipolar disorder under confound control*.

This repository compares four classifiers using nested cross-validation, adjusts regional imaging features for age, sex and head motion within training folds, and evaluates the models with a joint permutation test and exploratory regional rankings.

**Code availability.** The author has made the core analysis code publicly available in [release v1.0.0](https://github.com/zkun1717-sys/bd-rsfmri-confound-control/releases/tag/v1.0.0).

**Data availability.** The study dataset cannot be shared publicly. The analysis starts from a table of regional features. This repository contains no participant records, images, saved partitions, fitted models, historical outputs or atlas files. You can run the demonstration without access to study data. Agreement with the original study results has not been tested.

## Run a synthetic example

The four unit tests and synthetic demonstration passed on Windows with Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3, scikit-learn 1.6.1 and threadpoolctl 3.5.0. See [Scope and provenance](#scope-and-provenance) for the original study environment.

In a fresh Python 3.13 environment, run these commands from the repository root to use the tested demo versions. The general dependency list in `requirements.txt` leaves versions open.

```sh
python -m pip install numpy==2.1.3 scipy==1.15.3 pandas==2.2.3 scikit-learn==1.6.1 threadpoolctl==3.5.0
python -B test_analysis.py
python -B run.py demo --output ../demo_results
```

Expect four passing tests and nine CSV files in `../demo_results`. Choose a new output directory for each run. Keep all study inputs and outputs outside the repository, including private copies of the repository.

Demo creates independent artificial rows in memory with a fixed synthetic seed. It uses the same models, grids, cohort sizes and processing functions as study mode. Only the workload changes.

| Setting | Demo | Study |
|---|---:|---:|
| Outer folds x repeats | 3 x 2 | 5 x 50 |
| Inner folds | 2 | 5 |
| Valid label permutations | 2 | 999 |
| Column shuffles per feature per test fold | 2 | 20 |

Demo p-values have no scientific interpretation. The unit tests also construct the full study split design on synthetic rows without fitting the full study.

## Study input

Use only locally authorized data. Prepare one UTF-8 CSV with a header, one row per independent participant and exactly 101 rows in the intended order. Verify eligibility, uniqueness, map version, alignment and QC locally before removing identifiers. The analysis assumes an already screened primary cohort. It cannot verify identity or upstream QC from numeric rows.

| Column, in order | Definition |
|---|---|
| `bd` | Diagnosis. BD = 1, HC = 0 |
| `in_sensitivity` | Locally supplied membership. Include = 1, omit = 0 |
| `age_years` | Age in years, positive |
| `male` | Model encoding. Male = 1, female = 0. Recode source values 1 and 2 to 1 and 0 before input |
| `mean_power_fd_mm` | Mean Power framewise displacement in mm, 0 through 0.20 |
| `zfALFF_NNN` | First 116 image features |
| `zKccReHo_NNN` | Second 116 image features in the same AAL order |

All 237 columns must be numeric, finite and in this exact order. Replace NNN with the zero-padded three-digit position (001 through 116) in the sorted eligible AAL label list as the suffix. The image block is cast to float32 and then combined with the three covariates in float64. The membership column and diagnosis are excluded from the predictors. The primary cohort must contain 56 BD and 45 HC. Its sensitivity subset must contain 53 BD and 43 HC and retains relative row order. No exclusions are selected by the program.

```sh
python -B run.py study --input ../private_data/local_input.csv --output ../study_results
```

Study mode is a long serial computation with fresh splits and fresh fits. It uses single-worker grid search and limits numerical library threads during analysis. There is no checkpoint recovery. Failures stop the analysis. Choose a new output directory for a subsequent run. Keep all local inputs and outputs outside any public repository.

## Methods

The study parameters in `parameters.json` are validated at startup. Each cohort gets its own repeated stratified split plan with seed 20260912. All four models share the plan within a cohort. The shuffled stratified inner seed is the base seed plus 100000 times the cohort index, 100 times the repeat index, the outer fold index and one. Indices start at zero with the primary cohort first.

- M0 uses only age, model-coded sex and mean Power FD.
- M1 uses only imaging residuals. M2 appends those residuals to the covariates.
- M0 through M2 use balanced L2 logistic regression with liblinear, 5000 iterations at most, tolerance 0.0001 and C in [0.001, 0.01, 0.1, 1, 10]. The BD probability threshold is 0.5.
- M3 uses only imaging residuals with a balanced RBF SVM. C is in [0.1, 1, 10] and gamma is in [scale, 0.001, 0.01]. The BD-oriented decision threshold is zero. Both threshold rules include equality.

For each training partition, a joint least-squares fit with intercept regresses each image feature on the three covariates. Residualization and standardization are pipeline steps inside ROC AUC grid search. The selected pipeline is refitted on the complete outer training fold. Test rows are scored once per repeat. Metrics pool the test scores from all outer folds within a repeat. Summaries use the mean and sample SD across repeats. The paired M2 minus M0 AUC difference is descriptive.

**Label test.** Only the primary cohort enters inference. One NumPy RandomState stream seeded with 20260915 shuffles the complete diagnosis vector once per attempt. Skip an attempt if any fixed outer training, outer test, inner training or inner validation set lacks a class. Retain the original partitions and share each accepted vector across M1, M3 and all repeats. Refit and retune both pipelines. Take the larger of their two mean repeat AUCs. The primary p-value is (number of null maxima at least as large as the observed maximum + 1) / (valid permutations + 1). The two model-specific p-values are exploratory and unadjusted. This procedure does not test incremental value over M0.

**Exploratory ROI concordance.** Reuse the observed M1 and M3 parameters per primary outer fold, refit on training rows and verify test scores within 1e-12. For M1 take the median absolute standardized-feature coefficient across folds. For M3 permute one column of the transformed test matrix at a time. Use one RandomState per fold seeded with 20260916 + 1000 times the repeat index + 100 times the outer fold index. Iterate features before shuffles. Average the baseline minus shuffled AUC within each fold, then take the median across folds.

Rank the modalities separately. Fold-level top 12 ties favor lower feature indices. Final ranking uses descending median importance, then descending sign consistency for M1 or fraction of positive drops for M3, then descending top-12 frequency, then ascending feature index. M1 sign consistency is the larger positive or negative count divided by all folds, using a zero tolerance of 1e-15. Spearman correlation uses the resulting unique ranks. Report top-12 overlap and intersection divided by union. These are descriptive rankings without regional significance tests.

## Outputs

The mode prefixes all CSV filenames. Fold parameters, partitions and test scores stay in memory during the run.

| CSV stem | Contents |
|---|---|
| `repeats`, `performance` | Per-repeat and summary AUC, balanced accuracy, sensitivity, specificity and F1 |
| `paired`, `paired_summary` | Within-repeat M2 minus M0 AUC and summary |
| `auc_difference` | Sensitivity minus primary mean AUC, computed before rounding |
| `null`, `tests` | Joint null distribution, observed statistics, counts and p-values |
| `ranks`, `concordance` | Feature scores, ranks and modality-specific concordance |

## Optional regional means

For local, already preprocessed maps, `features.py` additionally requires nibabel and Nilearn. Pass four explicitly supplied 3D NIfTI image objects to `extract_pair(atlas, reference_mask, zfalff, zkccreho)`. Supply the authorized AAL SPM12 atlas and the same reference mask for all rows. The function resamples the atlas to the reference grid with nearest-neighbor interpolation, then selects sorted nonzero labels inside the mask. Each regional mean spans the full resampled label, includes zeros and ignores NaNs. The function checks grid alignment, expects 116 eligible labels and returns their values and a 232-element vector. Check the same ordered label list across all rows. No resource search or download is performed.

## Scope and provenance

The model transformers, estimator factory, seed derivation, metric calculations, class checks, ranking routines and regional mean calculation were extracted from the research implementation with local names, diagnostics and interfaces adapted. The new CLI replaces the historical cohort switch and dynamic loading. CSV validation, in-memory split generation, fitting and inference loops, result writing and checks were adapted for a standalone run. The synthetic generator and tests are new.

The main analysis lock recorded Python 3.7.3, scikit-learn 1.0.2, NumPy 1.21.6 and pandas 1.3.5. The formal permutation and ROI execution records independently reported those versions. The main lock alone does not establish every classification task's runtime. Historical SciPy and image-library versions remain unverified. A synthetic test environment used Python 3.7.3, scikit-learn 1.0.2, NumPy 1.21.6, pandas 1.3.5 and SciPy 1.7.3. Optional extraction checks used nibabel 3.2.2 and Nilearn 0.9.2. These observations are not installation pins.

Image conversion, preprocessing, clinical screening, manual QC decisions, demographic testing for Table 1 and manuscript artwork are outside this package. No third-party software or atlas is bundled.
