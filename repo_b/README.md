# Diabetes screening: Random Forest vs XGBoost (Variant B)

## Run

```bash
pip install -r requirements.txt
python diabetes_variant_b.py          # ~2.5 min on a laptop CPU
```

The script reads `MLNN_assignment_data_2026A.xlsx` from the same folder. Figures go to `output_b/figures/` and tables to `output_b/tables/`. The seed is fixed at 7, so every run gives the same results.

## Method in brief

| Stage | Approach |
|---|---|
| Cleaning | Regex pulls the first number out of each cell (drops quotes and units), decimal commas become points, "zero" becomes 0. Labels go to 1/0. Physiological valid ranges turn impossible zeros, `-999` and impossible ages into NaN. 8 duplicates dropped, 768 rows kept |
| EDA | Class pie, missing-value map, violin plots, Spearman correlation, pair plot |
| Missing values | RF: StandardScaler → KNNImputer(k=5) inside the pipeline. XGBoost: native NaN handling, no imputation |
| Splits | 90/10, 75/25 and 70/30, 10 repeats each. Final hold-out is 70/30 |
| Tuning | RF: GridSearchCV over 48 combinations. XGB: RandomizedSearchCV with 50 draws. Both use stratified 5-fold CV scored on ROC-AUC |
| Threshold | Chosen to maximise F2 (recall-weighted) on out-of-fold training predictions |
| Evaluation | Confusion matrices, ROC with operating points, XGB loss per epoch with early stopping, RF learning curve, permutation importance |

## Hold-out results (30%, 231 patients)

| Model | Threshold | Recall | F1 | ROC-AUC | Missed diabetics |
|---|---|---|---|---|---|
| Random Forest (tuned) | 0.32 | 0.840 | 0.677 | 0.827 | 13 of 81 |
| XGBoost (tuned) | 0.38 | 0.864 | 0.697 | 0.835 | 11 of 81 |
