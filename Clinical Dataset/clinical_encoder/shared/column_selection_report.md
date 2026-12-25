# Column selection report

**Source:** GDC export of TCGA-BRCA, 5 tables, 484 columns, 1,098 patients.
**Outcome:** 18 columns are used; 466 are ignored. Every column and its reason is in `column_decisions.csv`.

## Columns we use

| Role | Source columns | Becomes |
|---|---|---|
| Label | vital_status, days_to_death, days_to_follow_up | Survival time and death indicator |
| Filter | classification_of_tumor, diagnosis_is_primary_disease | Keeps only the primary tumour record |
| Patient ID | submitter_id (in 3 tables) | Joins tables; never a model input |
| Input | age_at_index | Age |
| Input | ajcc_pathologic_t / n / m | T1-T4, N0-N3, M0/M1 |
| Input | lymph_nodes_positive, lymph_nodes_tested | Node counts (log-scaled) |
| Input | gene_symbol, test_result, molecular_analysis_method | ER, PR, HER2 status |
| Input | primary_diagnosis | Ductal / lobular / other |

The model therefore sees **10 features**. The smaller "MMsurv" set uses 5: age, T, N, M and nodes tested.

## Why the other columns are ignored

| Reason | Columns | Explanation |
|---|---|---|
| Empty | 364 | No value for any patient, including BMI, smoking and all family history |
| Leakage | 36 | Recorded after diagnosis or reveals the outcome: treatments, recurrence, progression, disease response |
| Identifier | 17 | Database IDs |
| Constant | 15 | Same or nearly the same for everyone (99% of patients are female) |
| Redundant | 11 | Repeats a kept column: overall stage is derived mainly from T, N and M |
| Nearly empty | 8 | 5 or fewer patients have a value |
| Test detail | 6 | Raw measurements behind the ER/PR/HER2 result |
| Administrative | 4 | Hospital, era or paperwork: year of diagnosis, staging edition |
| Social | 2 | Race and ethnicity: confounded with hospital and access to care |
| Not prognostic | 2 | Laterality and quadrant |
| Shortcut | 1 | Menopause status (see below) |

### Menopause status: removed after testing
It was first included and became the most important feature. The cause was its *missing* values. Among development patients, those with unknown status had 36% deaths (36 of 99), against 13% (70 of 540) for postmenopausal patients. Most came from two hospitals, BH and B6. The model was learning which hospital a patient came from. For the same reason, no "value is missing" flag is given to any model; missing values get the training median or most common category.

## Patients excluded

| Step | Patients left |
|---|---|
| All patients | 1,098 |
| Has a primary breast tumour record | 1,096 |
| Known survival time | 1,095 |
| Survival time above 0 days | **1,074** (149 deaths) |

## Detection cannot be trained on this dataset
All 1,096 primary tumours have malignant behaviour code /3. There are no benign or healthy patients, so a benign-vs-malignant model has nothing to compare against. Detection needs an additional dataset.
