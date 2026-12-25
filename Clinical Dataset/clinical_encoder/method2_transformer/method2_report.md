# Method 2 report: clinical token Transformer

**Adapted from:** CUF-MT (Rashedi et al., 2026). **Task:** overall survival. **Data:** 1,074 TCGA-BRCA patients, 149 deaths; same patients and splits as Method 1. **Run on:** Google Colab.

## Summary
Method 2 performs **level with Method 1** and slightly below Cox regression in cross-validation. Validation chose the 5-feature version, so that is the official result.

## Model
Each clinical feature becomes an 8-number token. One self-attention layer (2 heads) lets tokens interact, and a `[CLS]` token gives the risk. CUF-MT used one clinical token (age) with image patches and 4 layers, so describe this as *adapted from* CUF-MT.

## Cross-validation (C-index)

| Model | Features | Training | Validation (SD) | Gap |
|---|---|---|---|---|
| Cox regression | 5 | 0.755 | **0.727** (0.071) | 0.028 |
| Method 1: embedding | 5 | 0.748 | 0.717 (0.045) | 0.031 |
| **Method 2: Transformer** | 5 | 0.764 | 0.719 (0.054) | 0.045 |
| Cox regression | 10 | 0.763 | 0.723 (0.072) | 0.040 |
| Method 1: embedding | 10 | 0.742 | 0.689 (0.044) | 0.053 |
| **Method 2: Transformer** | 10 | 0.734 | 0.692 (0.071) | 0.041 |

**Unseen hospitals (5 features):** Cox 0.742, Method 2 0.740. No drop on new hospitals.

## Held-out test (215 patients, 30 deaths)

| Metric | Cox, 5 | **Method 2, 5 (official)** | Cox, 10 | Method 2, 10 |
|---|---|---|---|---|
| C-index | 0.646 | **0.661** | 0.666 | 0.698 |
| 95% interval | 0.538-0.743 | 0.552-0.756 | 0.552-0.763 | 0.581-0.796 |
| Uno's C (5 years) | 0.560 | 0.574 | 0.577 | 0.638 |
| AUC at 1 / 3 / 5 years | 0.80 / 0.56 / 0.60 | 0.80 / 0.60 / 0.60 | 0.86 / 0.60 / 0.62 | 0.82 / 0.68 / 0.66 |
| Integrated Brier score (no model = 0.088) | 0.089 | 0.088 | 0.087 | 0.086 |
| High vs low risk, log-rank p | 0.024 | 0.031 | 0.019 | 0.004 |

The 10-feature version has the highest test score, but it was **not** the one chosen in validation (0.692 vs 0.719). Selecting it now would mean choosing by test score, which makes the result unfairly optimistic.

## Underfitting and overfitting
The gap is 0.045 with 5 features: mild overfitting, slightly more than Method 1 (0.031). Training scores match Cox, so there is no sign of underfitting.

## Which features matter
Age dominates, then M, T and positive nodes. Receptor status, histology and nodes tested added nothing measurable, as in Method 1.

## Limitations
1. Only 30 test deaths: all models' intervals overlap heavily.
2. Probability estimates are no better than having no model (Brier 0.088 vs 0.088). The model ranks patients only.
3. Six Transformer configurations were compared on the development folds (one of them on 5 features only); a seventh was not run.
