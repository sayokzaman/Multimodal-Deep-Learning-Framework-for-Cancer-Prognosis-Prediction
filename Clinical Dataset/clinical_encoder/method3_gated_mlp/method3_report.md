# Method 3 report: gated MLP with feature dropout

**Adapted from:** AMW-CNN (gating) and ClinLoop (modality dropout), applied here to single clinical features instead of whole modalities. **Task:** overall survival. **Data:** 1,074 TCGA-BRCA patients, 149 deaths; same patients and splits as Methods 1 and 2. **Run on:** Google Colab.

## Summary
Method 3 has the **highest validation score of the three neural methods (0.729) and the smallest overfitting gap (0.022)**. It is level with Cox regression (0.727), not better. Validation chose the 5-feature version, so that is the official result.

## Model
Each feature becomes a 4-number vector. A softmax gate weights the features for each patient, and the weighted sum passes through a 16-unit layer to a Cox risk output. 10% of fields are hidden at random during training. Missing values are filled with the training median or most common value.

## Cross-validation (C-index)

| Model | Features | Training | Validation (SD) | Gap |
|---|---|---|---|---|
| Cox regression | 5 | 0.755 | 0.727 (0.071) | 0.028 |
| **Method 3** | 5 | 0.752 | **0.729** (0.032) | 0.022 |
| Cox regression | 10 | 0.763 | 0.723 (0.072) | 0.040 |
| **Method 3** | 10 | 0.756 | 0.704 (0.068) | 0.052 |

**Unseen hospitals (5 features):** Cox 0.742, Method 3 0.730. No drop on new hospitals.

## Held-out test (215 patients, 30 deaths)

| Metric | Cox, 5 | **Method 3, 5 (official)** | Cox, 10 | Method 3, 10 |
|---|---|---|---|---|
| C-index | 0.646 | **0.655** | 0.666 | 0.697 |
| 95% interval | 0.538-0.743 | 0.537-0.756 | 0.552-0.763 | 0.579-0.797 |
| Uno's C (5 years) | 0.560 | 0.566 | 0.577 | 0.631 |
| AUC at 1 / 3 / 5 years | 0.80 / 0.56 / 0.60 | 0.80 / 0.59 / 0.59 | 0.86 / 0.60 / 0.62 | 0.82 / 0.66 / 0.66 |
| Integrated Brier score (no model = 0.088) | 0.089 | 0.087 | 0.087 | 0.085 |
| High vs low risk, log-rank p | 0.024 | 0.038 | 0.019 | 0.002 |

The 10-feature test score (0.697) is higher, but validation did not choose that version. Reporting it as the main result would be choosing by test score.

## Underfitting and overfitting
Training and validation curves level off together and the gap is 0.022. Training C-index matches Cox, so there is no sign of underfitting.

## Shortcut check: hiding missing values instead of filling them in

| Features | Version | All patients | Complete records only |
|---|---|---|---|
| 5 | Filled in (official) | 0.725 | 0.710 |
| 5 | Hidden | 0.726 | 0.702 |
| 10 | Filled in (official) | 0.701 | 0.693 |
| 10 | Hidden | 0.721 | 0.671 |

With 10 features, hiding missing values raises the overall score but **lowers** it for patients with complete records. The gain comes from *who* has missing data (37% of patients with missing HER2 died, against 11% of the rest), not from biology. These are pooled scores, so they differ slightly from the fold averages above.

## Missing-field test (10 features)

| Fields hidden | 0% | 20% | 40% | 60% |
|---|---|---|---|---|
| Cox regression | 0.723 | 0.700 | 0.662 | 0.602 |
| Method 3 | 0.708 | 0.685 | 0.652 | 0.598 |

Both fall by a similar amount and Cox stays ahead throughout. **Do not claim that Method 3 handles missing data better.**

## Which features matter
Age dominates (0.097 drop when shuffled), then M (0.042), positive nodes (0.018), T (0.013) and N (0.012). Nodes tested, receptors and histology added nothing measurable. The gate gives every feature a similar weight (0.08-0.15), so gate weights should not be presented as an explanation.

## Limitations
1. Only 30 test deaths, so the intervals are about 0.22 wide.
2. Probability estimates are barely better than no model (0.087 vs 0.088).
3. Four settings were compared on the development folds. The smallest embedding size (4) with 10% hidden fields was kept.
