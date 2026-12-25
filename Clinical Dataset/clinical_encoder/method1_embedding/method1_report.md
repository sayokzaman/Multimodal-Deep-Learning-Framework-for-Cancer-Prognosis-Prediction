# Method 1 report: clinical embedding encoder

**Based on:** MMsurv (Yang et al., 2025). **Task:** overall survival. **Data:** 1,074 TCGA-BRCA patients, 149 deaths.

## Summary
Method 1 predicts survival better than chance, but **does not beat plain Cox regression**. All models score close together on the test set, and their confidence intervals overlap heavily.

## Model
- Each category becomes a learned 4-number vector, joined with the numeric features, then one 16-unit hidden layer and a Cox risk output.
- **Difference from MMsurv:** it used word vectors pretrained on medical text. Ours are learned from this dataset, so describe the method as *adapted from* MMsurv.

## Setup
- 20% of patients held out for testing (215 patients, 30 deaths); 5-fold cross-validation on the rest.
- 5 random seeds per fold, averaged. Scaling and imputation are learned from training patients only.
- Baselines on identical folds: Cox regression and DeepSurv (same network size, one-hot categories).

## Cross-validation (C-index; 0.5 = chance, 1 = perfect)

| Model | Features | Training | Validation (SD) | Gap |
|---|---|---|---|---|
| Cox regression | 5 | 0.755 | **0.727** (0.071) | 0.028 |
| DeepSurv | 5 | 0.749 | 0.714 (0.046) | 0.036 |
| **Method 1** | 5 | 0.748 | 0.717 (0.045) | 0.031 |
| Cox regression | 10 | 0.763 | 0.723 (0.072) | 0.040 |
| DeepSurv | 10 | 0.745 | 0.670 (0.061) | 0.075 |
| **Method 1** | 10 | 0.742 | 0.689 (0.044) | 0.053 |

**Unseen hospitals (10 features):** Cox 0.723, DeepSurv 0.695, Method 1 0.701. Performance does not drop on new hospitals.

## Held-out test (10 features)

| Metric | Cox | DeepSurv | Method 1 |
|---|---|---|---|
| C-index | 0.666 | 0.684 | **0.669** |
| 95% interval | 0.552-0.763 | 0.538-0.795 | 0.532-0.783 |
| Uno's C (5 years) | 0.577 | 0.597 | 0.593 |
| AUC at 1 year | 0.861 | 0.773 | 0.767 |
| AUC at 3 years | 0.597 | 0.660 | 0.658 |
| AUC at 5 years | 0.618 | 0.613 | 0.604 |
| Integrated Brier score (lower is better; no model = 0.088) | 0.087 | 0.085 | 0.086 |
| High vs low risk, log-rank p | 0.019 | 0.056 | 0.038 |

**5 features (added for the final comparison):** validation prefers this version (0.717 vs 0.689), so it is the one used in `comparison/comparison_report.md`. Test C-index 0.650 (0.533-0.753), log-rank p 0.064.

## Underfitting and overfitting
- **Overfitting:** the first version reached about 0.80 in training and 0.71 in validation. A smaller network, small initial embeddings, stronger weight decay, dropout and early stopping cut the gap. It is now 0.03 with 5 features and 0.05 with 10, so some mild overfitting remains with 10.
- **Underfitting:** training C-index (0.74-0.75) is close to Cox (0.76), so there is no sign of serious underfitting.

## Which features matter
Age matters most, then T, M, positive nodes and N. Receptor status and histology added nothing measurable, which is why the 5-feature version validates better.

## Limitations to state in the paper
1. **Few deaths.** With 30 test deaths the intervals are about 0.25 wide. Small differences between models are not meaningful.
2. **Short follow-up.** Median follow-up of survivors is 2.1 years, so 5-year results are uncertain.
3. **Weak probability estimates.** The Brier score barely improves on having no model. Method 1 ranks patients; it does not give reliable survival probabilities.
4. **The test set was scored twice.** The first version, which included menopause status and missing-value flags, scored 0.743 in validation and 0.653 on the test set. We then found the hospital shortcut using development patients only, removed it, and re-scored. Network settings were not changed after the first test.
5. **Twelve network configurations** were compared, each on two feature sets, on the same folds, before the shortcut was removed. Cross-validation scores may be slightly optimistic.
6. **MMsurv's clinical-only result (0.614)** used different patients, folds and features. It is context, not a direct comparison.

## Files
In the `results` folder: `method1_cv.csv`, `method1_site_cv.csv`, `method1_test.csv`, `method1_importance.csv`, `method1_predictions.csv`, and three figures: `method1_training.png`, `method1_importance.png`, `method1_km.png`.
