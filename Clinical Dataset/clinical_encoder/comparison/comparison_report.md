# Clinical encoder: comparison of all methods

**Data:** 1,074 TCGA-BRCA patients, 149 deaths, median survivor follow-up 2.1 years. **Task:** overall survival. Every model used the same patients, folds and test set.

## Decision
**Use Method 3 (gated MLP, 5 features) as the clinical encoder in the multimodal model, and report Cox regression as the baseline.** It has the best validation score and smallest gap of the neural methods, and its `encode()` function gives a vector for fusion. The margins are small, so write "performed on par with Cox regression", not "outperformed".

## Results (5 features: age, nodes tested, T, N, M)
Validation preferred 5 features for every method.

| | Cox | Method 1: embedding | Method 2: Transformer | **Method 3: gated MLP** |
|---|---|---|---|---|
| Validation C-index (SD) | 0.727 (0.071) | 0.717 (0.045) | 0.719 (0.054) | **0.729 (0.032)** |
| Overfitting gap | 0.028 | 0.031 | 0.045 | **0.022** |
| Test C-index | 0.646 | 0.650 | 0.661 | 0.655 |
| Test 95% interval | 0.538-0.743 | 0.533-0.753 | 0.552-0.756 | 0.537-0.756 |
| Test AUC, 1 / 3 / 5 years | 0.80 / 0.56 / 0.60 | 0.78 / 0.60 / 0.60 | 0.80 / 0.60 / 0.60 | 0.80 / 0.59 / 0.59 |
| Integrated Brier (no model = 0.088) | 0.089 | 0.087 | 0.088 | 0.087 |
| High vs low risk, log-rank p | 0.024 | 0.064 | 0.031 | 0.038 |

![Comparison](comparison.png)

With 10 features, validation scores were Cox 0.723, Method 1 0.689, Method 2 0.692, Method 3 0.704. Test scores were 0.666, 0.669, 0.698 and 0.697.

## Why the score stays near 0.7
1. **C-index is not accuracy.** It is the chance that, of two patients, the one who dies earlier was given the higher risk. 0.5 is a coin flip.
2. **Survival is partly unpredictable from these features.** Even a model that knows every patient's true risk cannot reach 1.0, because chance also decides when someone dies. In a simulation with complete follow-up, a *perfect* model reached only 0.72 when risk varied moderately between patients (SD of log-risk = 1). Reaching 0.91 needed an SD of 4, meaning a patient one SD above average has about 55 times the average hazard.
3. **The data holds little signal beyond age.** Age with M stage alone scores 0.717; all five features score 0.727. Stage and node features without age score 0.649.
4. **Deaths are few and follow-up is short.** There are 119 deaths in the development set. Many patients counted as alive were followed for only a couple of years.
5. **More patients of the same kind would help only a little.** Cox validation score by share of training patients used:

| 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|
| 0.669 | 0.706 | 0.712 | 0.721 | 0.727 |

**It is not the choice of network.** Four different designs (Cox, embedding, Transformer, gated MLP) all land between 0.717 and 0.729.

### Published results for context
Different patients and splits, so not a direct comparison.

| Study | Data | C-index |
|---|---|---|
| [PORPOISE, Table S4](https://arxiv.org/abs/2108.02278) | TCGA-BRCA, Cox on age and gender | 0.645 |
| [Multimodal Survival Modeling in the Age of Foundation Models](https://arxiv.org/abs/2505.07683) | TCGA-BRCA, demographics only | 0.637 |
| Same study | TCGA-BRCA, **multimodal** | **0.720** |
| [DeepSurv](https://arxiv.org/abs/1606.00931) | METABRIC, 1,980 patients, clinical + 4 genes | 0.643 |

A clinical-only score close to 0.9 on this data would most likely mean leakage, such as using follow-up or treatment-outcome columns.

## A custom neural network for this table
We built one: a **residual Cox network**. It starts as Cox regression and a small network learns only what Cox misses. We also tried a curved age effect, and a second output that learns progression (180 events instead of 149). Average validation C-index over 5 different sets of folds:

| Model | Mean | Range |
|---|---|---|
| Cox, 5 features | 0.729 | 0.724-0.735 |
| Cox, 5 features + curved age | **0.731** | 0.727-0.739 |
| Residual network, 5 features | 0.718 | 0.709-0.735 |
| Residual network + curved age | 0.729 | 0.722-0.733 |
| Residual network + curved age + progression | 0.728 | 0.717-0.735 |
| Residual network, 10 features + curved age + progression | 0.713 | 0.699-0.733 |

**None improved on Cox.** On the original folds alone, curved age looked like a gain (0.739 vs 0.727), but it disappeared on other folds.

On the original folds we also tried random survival forest (0.652 / 0.665 with 5 / 10 features), gradient boosting (0.639 / 0.674), and averaging models (best 0.732). Forest, boosting and residual networks used a single reasonable setting each, without tuning. None of these experiments was scored on the test set.

## What could raise performance, in order of promise
1. **Fuse the other modalities.** In the published study above, TCGA-BRCA rose from 0.637 (demographics) to 0.720 (multimodal). This is the paper's main contribution, so show each modality alone, then fused.
2. **Pretrain on METABRIC, then fine-tune on TCGA.** It has 1,980 patients with far more deaths and longer follow-up. It can also serve as an external test set. Columns must be matched first.
3. **Try progression-free interval as a second endpoint.** It gives more events. Check the endpoint advice for BRCA in the TCGA Clinical Data Resource (Liu et al., Cell 2018) before choosing; we have not confirmed it.
4. **TabPFN**, a network pretrained on many small tables. Worth one baseline run, but expect a small change at best.

**Not worth more time:** deeper networks, more layers or more tuning on these same columns.

## State in the paper
1. Method differences are smaller than the variation between folds, and test intervals overlap almost fully.
2. Validation chose 5 features, so the higher 10-feature test scores are secondary results.
3. The test set has been scored more than once: Method 1's first version used a hospital shortcut that was later removed (see its report), each method was then scored with it, and Method 1's 5-feature test score was added for this comparison. No choice was made using test scores.
4. Detection cannot be trained on this dataset, because every tumour is malignant. It needs data with benign cases.

## Files
`cv_comparison.csv`, `test_comparison_5features.csv`, `comparison.png`; the custom network code and scores are in `../improvement_experiments/`.
