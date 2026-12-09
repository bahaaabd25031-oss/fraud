import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Track 2 — Smart Fraud Detection in Electronic Payments (Iraq)
**Goal:** classify each transaction as normal (0) or fraud (1) on imbalanced data, minimising false alarms *and* missed fraud (F1 / Precision / Recall on the fraud class).

**Pipeline:** audit → clean → EDA → feature engineering → split (no leakage) → imputation / scaling / one-hot → imbalance handling → model comparison (incl. **extra features learned by gradient boosting**) → threshold tuning → hold-out evaluation → final fit → `submission_track2.csv`.

> Note: the column names in the real CSVs differ slightly from the PDF (e.g. `Payment_Method`, `Amount_IQD`, `Hour_of_Day`, `Distance_From_Home_km`, `Tx_Count_Last_1H`, plus extra columns `Merchant_Category`, `Device_Type`, `Account_Age_Days`, `Is_Foreign_IP`). The code uses the real names.
""")

code("""
import warnings, json, joblib
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, precision_score, recall_score, average_precision_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay,
                             PrecisionRecallDisplay)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier

from fraud_utils import *   # clean(), engineer(), prepare(), GBFeatureAugmenter, column lists
SEED = 42
np.random.seed(SEED)
""")

md("## 1. Load & audit the raw data")
code("""
raw_train = pd.read_csv("data/iraq_fraud_train.csv")
raw_test  = pd.read_csv("data/iraq_fraud_test.csv")
print("train:", raw_train.shape, "| test:", raw_test.shape)
print("test has target column?", TARGET in raw_test.columns)
audit = pd.DataFrame({
    "missing_train": raw_train.isna().sum(),
    "missing_test":  raw_test.isna().sum().reindex(raw_train.columns),
})
display(audit)
print("Exact duplicate rows in train      :", raw_train.duplicated().sum())
print("Duplicate Transaction_IDs in train :", raw_train[ID_COL].duplicated().sum())
print("Distinct raw City spellings        :", raw_train.City.nunique(), "->", sorted(raw_train.City.unique())[:12], "...")
print("Distinct raw Payment_Method values :", raw_train.Payment_Method.nunique())
print("Negative amounts :", (raw_train.Amount_IQD < 0).sum(),
      "| Amount >= 1e8 (placeholder):", (raw_train.Amount_IQD >= 1e8).sum())
print("Negative distance:", (raw_train.Distance_From_Home_km < 0).sum(),
      "| Distance > 20,037 km (impossible):", (raw_train.Distance_From_Home_km > 20037).sum())
print("Account age < 0  :", (raw_train.Account_Age_Days < 0).sum(),
      "| Account age > 100 yrs:", (raw_train.Account_Age_Days > 36500).sum())
print("Hour outside 0-23:", (~raw_train.Hour_of_Day.between(0, 23)).sum())
print("\\nClass balance:\\n", raw_train[TARGET].value_counts().rename({0: "normal", 1: "fraud"}))
""")

md("""
## 2. Cleaning
Problems found and how each is handled (implemented in `fraud_utils.clean`):

| Problem | Fix |
|---|---|
| 27 spellings of 7 cities (case, trailing spaces, Arabic: بغداد، أربيل…) | strip + lower-case + map to 7 canonical English names |
| 18 spellings of 5 payment methods (`qicard`, `Qi_Card`, `Zain Cash`, `MASTERCARD_RAFIDAIN`…) | remove spaces/underscores + lower-case + map to 5 names |
| Duplicate rows (15) | dropped **in train only** (never drop test rows – every test transaction needs a prediction) |
| Missing `Device_Type` | own category `Unknown` |
| Missing numbers | left as `NaN`, then **median-imputed inside the pipeline** (fitted on training folds only) + a `Miss_*` flag |
| Impossible numbers: negative amount/distance/age, amount 500M–999,999,999 IQD, distance 25,000 km, account age 45,000/99,999 days | converted to `NaN` (same treatment as missing) |
""")
code("""
train = prepare(raw_train, train=True)     # clean + dedupe + engineer
test  = prepare(raw_test)                  # clean + engineer, keeps all rows
print("train rows:", len(raw_train), "->", len(train), "| test rows:", len(raw_test), "->", len(test))
print("City        :", sorted(train.City.unique()))
print("Payment     :", sorted(train.Payment_Method.unique()))
print("Device      :", sorted(train.Device_Type.unique()))
print("Fraud rate  : %.1f%%" % (100 * train[TARGET].mean()))
display(train[NUM_COLS].describe().T[["count", "min", "50%", "max"]])
""")

md("## 3. Exploratory analysis")
code("""
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
def rate_plot(a, col, bins=None, title=None):
    s = pd.cut(train[col], bins) if bins is not None else train[col]
    g = train.groupby(s, observed=True)[TARGET].agg(["mean", "count"])
    a.bar(range(len(g)), g["mean"] * 100, color="#c0392b")
    a.set_xticks(range(len(g))); a.set_xticklabels([str(i) for i in g.index], rotation=35, ha="right", fontsize=8)
    a.set_ylabel("fraud rate %"); a.set_title(title or col)
rate_plot(ax[0,0], "Hour_of_Day", [-1,5,11,17,23], "Hour of day")
rate_plot(ax[0,1], "Amount_IQD", [0,1e5,5e5,1e6,3e6,1e7,1e8], "Amount (IQD)")
rate_plot(ax[0,2], "Distance_From_Home_km", [-1,5,20,50,100,1000,20037], "Distance from home (km)")
rate_plot(ax[1,0], "Account_Age_Days", [-1,30,90,365,1000,36500], "Account age (days)")
rate_plot(ax[1,1], "Tx_Count_Last_1H", [0,1,2,3,5,20], "Tx in last hour")
rate_plot(ax[1,2], "Is_Foreign_IP", None, "Foreign IP (0/1)")
plt.tight_layout(); plt.savefig("figures/eda_fraud_rate.png", dpi=110); plt.close()
from IPython.display import Image; display(Image("figures/eda_fraud_rate.png"))
""")
md("""
**Findings:** fraud is concentrated in **night hours (0–5h)**, **large amounts (> 1M IQD)**, **far-from-home transactions (> 100 km)**, **young accounts (< 90 days)**, **bursts of ≥ 4 transactions per hour** and **foreign IPs**. These are non-linear and interact (e.g. night × foreign), which motivates feature engineering and boosted trees.
""")

md("""
## 4. Feature engineering
Stateless features (`fraud_utils.engineer`): cyclic hour (sin/cos), night flag, log-transformed amount / distance / account age, amount-per-transaction, amount-to-account-age, risk flags (far, high velocity, new account, high amount), a **risk-flag count**, interaction terms (night×foreign, far×foreign, velocity×amount, new-account×amount) and missing-value indicators.
""")
code("""
print(len(MODEL_NUM), "numeric +", len(MODEL_BIN), "binary +", len(MODEL_CAT), "categorical features")
display(train[ENGINEERED_NUM + ENGINEERED_BIN].assign(**{TARGET: train[TARGET]}).corr()[TARGET].drop(TARGET)
        .sort_values(key=abs, ascending=False).head(10).to_frame("corr_with_fraud"))
""")

md("""
## 5. Split first (prevent leakage), then preprocess inside the pipeline
We hold out **20 % of the training file** (stratified) *before* fitting anything. All model selection and threshold tuning use only the 80 % development part (repeated stratified CV); the hold-out is scored **once** at the end. Imputation medians, scaling, one-hot categories, SMOTE and the gradient-boosting features are all fitted **inside** each training fold.
""")
code("""
X_all, y_all = train[MODEL_COLS], train[TARGET].values
X_dev, X_hold, y_dev, y_hold = train_test_split(X_all, y_all, test_size=0.20, stratify=y_all, random_state=SEED)
print("dev:", X_dev.shape, "fraud rate %.3f" % y_dev.mean(), "| hold-out:", X_hold.shape, "fraud rate %.3f" % y_hold.mean())

def make_pre(impute=True):
    # impute=False keeps NaN so the gradient booster can handle them natively
    # (GBFeatureAugmenter then median-imputes only the columns it passes to the linear model).
    if impute:
        return ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), MODEL_NUM),
            ("bin", SimpleImputer(strategy="most_frequent"), MODEL_BIN),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), MODEL_CAT)])
    return ColumnTransformer([
        ("num", StandardScaler(), MODEL_NUM),          # StandardScaler ignores NaN when fitting and keeps them
        ("bin", "passthrough", MODEL_BIN),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), MODEL_CAT)])
pos_weight = (y_dev == 0).sum() / (y_dev == 1).sum()
print("scale_pos_weight (neg/pos) = %.2f" % pos_weight)
""")

md("""
## 6. Models: Logistic Regression paired with Gradient Boosting
The final model is **Logistic Regression on top of gradient-boosting-derived features** (`GBFeatureAugmenter`). Inside every training fold a small LightGBM is fitted and appends to the scaled/engineered features:
1. its **out-of-fold log-odds score** (stacking, so no row is scored by a booster that saw its label), and
2. its **leaf-membership one-hot features**: every leaf is a learned non-linear rule (e.g. *night AND far AND new account*) that the linear model can then weigh.

Class imbalance is handled with `class_weight="balanced"` in the logistic regression and in the booster. Reference models (plain Logistic Regression, Logistic Regression + SMOTE, plain LightGBM) show how much the pairing adds. Two pairing variants are compared:
* **v1** – booster sees median-imputed data, 40 trees × 4 leaves;
* **v2** – booster sees the *raw NaN* (LightGBM routes missing values natively, so corrupted/missing values keep their signal), 100 trees × 4 leaves.
""")
code("""
def lr(C=0.5): return LogisticRegression(class_weight="balanced", max_iter=5000, C=C, random_state=SEED)
models = {
 "LogReg (balanced)":       Pipeline([("pre", make_pre()), ("clf", lr())]),
 "LogReg + SMOTE":          Pipeline([("pre", make_pre()), ("smote", SMOTE(random_state=SEED, k_neighbors=5)), ("clf", LogisticRegression(max_iter=5000, C=0.5))]),
 "LightGBM alone (balanced)": Pipeline([("pre", make_pre()), ("clf", LGBMClassifier(n_estimators=250, num_leaves=8, learning_rate=0.05, min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=SEED, n_jobs=1, verbose=-1))]),
 "LogReg + GB features v1 (imputed, 40x4)": Pipeline([("pre", make_pre()), ("gb", GBFeatureAugmenter(n_estimators=40)), ("clf", lr(0.05))]),
 "LogReg + GB features v2 (NaN-native, 100x4)": Pipeline([("pre", make_pre(impute=False)), ("gb", GBFeatureAugmenter(n_estimators=100)), ("clf", lr(0.05))]),
}
PAIRING = [m for m in models if m.startswith("LogReg + GB")]   # candidates for the final model
""")

md("## 7. Compare models — 5-fold × 3 repeats stratified CV on the development set")
code("""
rskf_seeds = [11, 22, 33]
oof = {}          # name -> (3, n_dev) out-of-fold probabilities
rows = []
for name, pipe in models.items():
    P = []
    for s in rskf_seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=s)
        P.append(cross_val_predict(pipe, X_dev, y_dev, cv=cv, method="predict_proba")[:, 1])
    P = np.array(P); oof[name] = P
    f1s  = [f1_score(y_dev, p >= .5) for p in P]
    pr   = [precision_score(y_dev, p >= .5) for p in P]
    rc   = [recall_score(y_dev, p >= .5) for p in P]
    ap   = [average_precision_score(y_dev, p) for p in P]
    rows.append(dict(model=name, F1=np.mean(f1s), F1_std=np.std(f1s), Precision=np.mean(pr), Recall=np.mean(rc), PR_AUC=np.mean(ap)))
cmp = pd.DataFrame(rows).set_index("model").sort_values(["F1", "PR_AUC"], ascending=False)
display(cmp.round(4))
""")
code("""
best_name = cmp[cmp.index.isin(PAIRING)].index[0]     # best Logistic Regression + Gradient Boosting variant (by F1, ties by PR-AUC)
print("Selected model:", best_name)
""")

md("""
### Threshold tuning
The default 0.5 cut-off is not necessarily optimal for imbalanced data. We pick the threshold that maximises F1 on the **out-of-fold** predictions of the development set (never on the hold-out), using the middle of the best plateau to avoid an over-fitted knife-edge value.
""")
code("""
P = oof[best_name]; grid = np.arange(0.10, 0.91, 0.01)
f1_curve = np.array([np.mean([f1_score(y_dev, p >= t) for p in P]) for t in grid])
best_f1 = f1_curve.max()
plateau = grid[f1_curve >= best_f1 - 1e-9]
THRESH = float(np.round(np.median(plateau), 2))
print("max OOF F1 = %.4f over thresholds %.2f-%.2f -> chosen threshold = %.2f" % (best_f1, plateau.min(), plateau.max(), THRESH))
plt.figure(figsize=(6,3.5)); plt.plot(grid, f1_curve); plt.axvline(THRESH, color="r", ls="--")
plt.xlabel("threshold"); plt.ylabel("OOF F1 (fraud class)"); plt.title(best_name); plt.tight_layout()
plt.savefig("figures/threshold_tuning.png", dpi=110); plt.close(); display(Image("figures/threshold_tuning.png"))
""")

md("## 8. Final evaluation on the untouched hold-out set")
code("""
final_dev = models[best_name].fit(X_dev, y_dev)
p_hold = final_dev.predict_proba(X_hold)[:, 1]
pred_hold = (p_hold >= THRESH).astype(int)
hold = dict(F1=f1_score(y_hold, pred_hold), Precision=precision_score(y_hold, pred_hold),
            Recall=recall_score(y_hold, pred_hold), PR_AUC=average_precision_score(y_hold, p_hold),
            Accuracy=float((pred_hold == y_hold).mean()))
print({k: round(v, 4) for k, v in hold.items()})
print(classification_report(y_hold, pred_hold, target_names=["normal", "fraud"], digits=3))
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(confusion_matrix(y_hold, pred_hold), display_labels=["normal", "fraud"]).plot(ax=ax[0], colorbar=False)
PrecisionRecallDisplay.from_predictions(y_hold, p_hold, ax=ax[1]); ax[0].set_title("Hold-out confusion matrix"); ax[1].set_title("Precision–Recall (hold-out)")
plt.tight_layout(); plt.savefig("figures/holdout_eval.png", dpi=110); plt.close(); display(Image("figures/holdout_eval.png"))
""")

md("""
### What did the model learn? (gradient-boosting importance on the engineered features)
""")
code("""
imp_model = LGBMClassifier(n_estimators=250, num_leaves=8, learning_rate=0.05, min_child_samples=5, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=SEED, n_jobs=1, verbose=-1)
pre = make_pre().fit(X_dev); names = MODEL_NUM + MODEL_BIN + list(pre.named_transformers_["cat"].get_feature_names_out(MODEL_CAT))
imp_model.fit(pre.transform(X_dev), y_dev)
imp = pd.Series(imp_model.booster_.feature_importance("gain"), index=names).sort_values(ascending=False).head(12)
imp[::-1].plot.barh(figsize=(7,4), color="#2c3e50"); plt.title("Top features (LightGBM gain)"); plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=110); plt.close(); display(Image("figures/feature_importance.png"))
""")

md("""
## 9. Final model → predictions on the test file
The chosen pipeline is refitted on **all** cleaned training rows (dev + hold-out) and applied to `iraq_fraud_test.csv` with the tuned threshold. Output: `submission_track2.csv` with exactly two columns `Transaction_ID, Is_Fraud`.
""")
code("""
final = models[best_name].fit(X_all, y_all)
p_test = final.predict_proba(test[MODEL_COLS])[:, 1]
submission = pd.DataFrame({"Transaction_ID": test[ID_COL].values, "Is_Fraud": (p_test >= THRESH).astype(int)})
submission.to_csv("submission_track2.csv", index=False)

# sanity checks
assert len(submission) == len(raw_test) and submission.Transaction_ID.tolist() == raw_test[ID_COL].tolist()
assert submission.Is_Fraud.isin([0, 1]).all() and list(submission.columns) == ["Transaction_ID", "Is_Fraud"]
print(submission.shape, "| predicted fraud: %d (%.1f%%)" % (submission.Is_Fraud.sum(), 100 * submission.Is_Fraud.mean()))
display(submission.head())

joblib.dump({"pipeline": final, "threshold": THRESH, "model_name": best_name}, "model.joblib")
json.dump({"model": best_name, "threshold": THRESH,
           "cv_dev": cmp.loc[best_name].round(4).to_dict(),
           "holdout": {k: round(float(v), 4) for k, v in hold.items()},
           "all_models_cv": cmp.round(4).reset_index().to_dict(orient="records")},
          open("metrics.json", "w"), indent=2, ensure_ascii=False)
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "fraud_detection.ipynb")
