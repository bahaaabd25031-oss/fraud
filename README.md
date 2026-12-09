# Track 2 – Smart Fraud Detection in Electronic Payments (Iraq)

Team: _<team name>_ · Members: _<names>_ · Live demo (bonus): _<Streamlit/Gradio link>_

Binary classification of payment transactions (`Is_Fraud`) on imbalanced data (15 % fraud).

## Results
| Evaluation | F1 (fraud) | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| 5-fold × 3 repeated CV on dev set (480 rows) | **0.991** | 0.986 | 0.995 | 0.980 |
| Untouched 20 % hold-out (120 rows, 18 frauds) | **1.000** | 1.000 | 1.000 | 1.000 |

Final model: **Logistic Regression paired with Gradient Boosting** (`LogReg + GB features v2`), class-weight balanced, decision threshold 0.13 (tuned on out-of-fold predictions only; any value in 0.11–0.15 gives the same F1).
The hold-out set contains only 18 frauds, so the cross-validated figure (≈ 0.99) is the more trustworthy estimate.

| Model (CV, dev set) | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| Logistic Regression (balanced) | 0.986 | 0.986 | 0.986 | 0.946 |
| Logistic Regression + SMOTE | 0.986 | 0.986 | 0.986 | 0.946 |
| LightGBM alone | 0.986 | 0.986 | 0.986 | 0.999 |
| LogReg + GB features v1 (booster on imputed data) | 0.986 | 0.986 | 0.986 | 0.946 |
| **LogReg + GB features v2 (booster on raw NaN, 100 trees)** | **0.991** | 0.986 | 0.995 | 0.980 |

The one remaining cross-validation error is a "normal" transaction at 18,500 km from home at night (almost certainly label noise); no model gets it right without hurting other rows.

## Files
| File | Purpose |
|---|---|
| `fraud_detection.ipynb` | Full, executed notebook (audit → cleaning → EDA → features → models → evaluation → submission) |
| `fraud_utils.py` | Cleaning, feature engineering, gradient-boosting feature transformer (shared by notebook and app) |
| `submission_track2.csv` | Final predictions for `iraq_fraud_test.csv` (`Transaction_ID`, `Is_Fraud`; 120 rows) |
| `app.py` | Streamlit front-end (single transaction check, batch CSV, results) |
| `model.joblib`, `metrics.json`, `figures/`, `data/` | Saved model, metrics, plots, input data |

## Data cleaning
* **Categories:** 27 spellings of 7 cities (case, trailing spaces, Arabic names) and 18 spellings of 5 payment methods unified; missing `Device_Type` → `Unknown`.
* **Duplicates:** 15 duplicate rows removed from train (test rows are never dropped).
* **Impossible values → NaN:** negative amount/distance/account age, amounts of 500M–999,999,999 IQD, distances of 25,000 km, account ages of 45,000/99,999 days. Together with genuine NaNs they are **median-imputed inside the pipeline** (fitted on training folds only), with `Miss_*` indicator features.
* **Scaling / encoding:** `StandardScaler` on numeric, one-hot on categorical; `Transaction_ID` is not used as a feature.

## Feature engineering
Cyclic hour, night flag, log amount/distance/account age, amount per transaction, amount-to-account-age, risk flags (far, high velocity, new account, high amount), risk-flag count, interactions (night×foreign IP, far×foreign IP, velocity×amount, new-account×amount).

## Logistic Regression + Gradient Boosting
`GBFeatureAugmenter` trains a small LightGBM (100 trees × 4 leaves) inside each training fold and appends (1) its **out-of-fold log-odds score** (stacking, no leakage) and (2) **leaf-membership one-hot features**, each leaf being a learned non-linear rule (e.g. night ∧ far ∧ new account). A balanced Logistic Regression (C = 0.05) then weighs raw + engineered + boosting features.
Key improvement (v1 → v2): the booster receives the **raw, un-imputed data**; LightGBM routes missing/corrupted values natively, so a fraud row whose `Tx_Count_Last_1H` was blanked is still caught through its other signals. Only the columns passed on to the linear model are median-imputed.

## Imbalance & leakage control
Class weights (`balanced`) and SMOTE (inside CV folds) were compared. Hold-out split happens **before** any fitting; model choice and threshold use only the development set; the hold-out is scored once.

## Run
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace fraud_detection.ipynb   # regenerates submission, model, metrics
streamlit run app.py
```
