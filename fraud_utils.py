"""
fraud_utils.py
--------------
Shared code for Track 2 (Smart Fraud Detection in Electronic Payments).

Used by the notebook, the Streamlit app, and the training script so that the
exact same cleaning / feature engineering is applied everywhere.

Stateless steps (cleaning, feature engineering) live here as plain pandas
functions. Anything that LEARNS from data (imputation medians, scaling,
gradient-boosting features) lives inside the sklearn Pipeline so that it is
fitted on training folds only -> no data leakage.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from lightgbm import LGBMClassifier

TARGET = "Is_Fraud"
ID_COL = "Transaction_ID"

# --------------------------------------------------------------------------- #
# 1. Cleaning
# --------------------------------------------------------------------------- #
CITY_MAP = {
    "baghdad": "Baghdad", "بغداد": "Baghdad",
    "erbil": "Erbil", "أربيل": "Erbil",
    "basra": "Basra", "البصرة": "Basra",
    "najaf": "Najaf", "النجف": "Najaf",
    "karbala": "Karbala", "كربلاء": "Karbala",
    "sulaymaniyah": "Sulaymaniyah", "السليمانية": "Sulaymaniyah",
    "nineveh": "Nineveh", "نينوى": "Nineveh",
}
PAYMENT_MAP = {   # key = lower-cased text with spaces/underscores/hyphens removed
    "mastercardrafidain": "MasterCard_Rafidain",
    "qicard": "QiCard",
    "zaincash": "ZainCash",
    "fibcard": "FIB_Card",
    "asiahawala": "AsiaHawala",
}

# Physically impossible / placeholder values -> treated as missing (NaN)
MAX_AMOUNT_IQD = 1e8        # 100M IQD; the file contains 5e8 and 999,999,999 placeholders
MAX_DISTANCE_KM = 20_037    # half of Earth's circumference: nothing can be farther
MAX_ACCOUNT_AGE_DAYS = 36_500   # 100 years; the file contains 45,000 and 99,999
MAX_TX_COUNT = 1_000

NUM_COLS = ["Hour_of_Day", "Amount_IQD", "Distance_From_Home_km",
            "Tx_Count_Last_1H", "Account_Age_Days", "Is_Foreign_IP"]
CAT_COLS = ["City", "Payment_Method", "Merchant_Category", "Device_Type"]


def _norm_text(s):
    return s.astype("string").str.strip().str.lower()


def clean(df: pd.DataFrame, drop_duplicates: bool = False) -> pd.DataFrame:
    """Standardise categories, null-out impossible numbers. Never drops rows
    unless drop_duplicates=True (used for TRAIN only; the test file must keep
    all of its rows)."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # --- categorical: unify spelling / case / whitespace / Arabic names ---
    df["City"] = _norm_text(df["City"]).map(CITY_MAP)
    key = _norm_text(df["Payment_Method"]).str.replace(r"[\s_\-]+", "", regex=True)
    df["Payment_Method"] = key.map(PAYMENT_MAP)
    df["Merchant_Category"] = df["Merchant_Category"].astype("string").str.strip()
    df["Device_Type"] = df["Device_Type"].astype("string").str.strip()
    df["Device_Type"] = df["Device_Type"].fillna("Unknown")
    for c in ["City", "Payment_Method", "Merchant_Category", "Device_Type"]:
        df[c] = df[c].astype(object).where(df[c].notna(), "Unknown")

    # --- numeric: impossible values -> NaN (imputed later, inside the pipeline) ---
    df["Hour_of_Day"] = df["Hour_of_Day"].where(df["Hour_of_Day"].between(0, 23))
    df["Amount_IQD"] = df["Amount_IQD"].where((df["Amount_IQD"] > 0) & (df["Amount_IQD"] < MAX_AMOUNT_IQD))
    df["Distance_From_Home_km"] = df["Distance_From_Home_km"].where(
        df["Distance_From_Home_km"].between(0, MAX_DISTANCE_KM))
    df["Tx_Count_Last_1H"] = df["Tx_Count_Last_1H"].where(df["Tx_Count_Last_1H"].between(1, MAX_TX_COUNT))
    df["Account_Age_Days"] = df["Account_Age_Days"].where(df["Account_Age_Days"].between(0, MAX_ACCOUNT_AGE_DAYS))
    df["Is_Foreign_IP"] = df["Is_Foreign_IP"].where(df["Is_Foreign_IP"].isin([0, 1]))

    if drop_duplicates:
        df = df.drop_duplicates()                              # fully identical rows
        df = df.drop_duplicates(subset=[ID_COL], keep="first")  # same transaction id
        df = df.reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# 2. Feature engineering (stateless, NaN-tolerant)
# --------------------------------------------------------------------------- #
ENGINEERED_NUM = [
    "Hour_sin", "Hour_cos", "Log_Amount", "Log_Distance", "Log_Account_Age",
    "Amount_per_Tx", "Amount_to_Age", "Risk_Flag_Count", "Night_x_Foreign",
    "Far_x_Foreign", "Velocity_x_LogAmount", "NewAcct_x_LogAmount",
]
ENGINEERED_BIN = [
    "Is_Night", "Far_From_Home", "High_Velocity", "New_Account", "Very_New_Account",
    "High_Amount", "Miss_Amount", "Miss_Distance", "Miss_TxCount", "Miss_AccountAge",
]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    h = d["Hour_of_Day"]
    d["Hour_sin"] = np.sin(2 * np.pi * h / 24)
    d["Hour_cos"] = np.cos(2 * np.pi * h / 24)
    d["Is_Night"] = (h <= 5).astype(float).where(h.notna())

    d["Log_Amount"] = np.log1p(d["Amount_IQD"])
    d["Log_Distance"] = np.log1p(d["Distance_From_Home_km"])
    d["Log_Account_Age"] = np.log1p(d["Account_Age_Days"])
    d["Amount_per_Tx"] = d["Amount_IQD"] / d["Tx_Count_Last_1H"]
    d["Amount_to_Age"] = np.log1p(d["Amount_IQD"] / (d["Account_Age_Days"] + 1))

    d["Far_From_Home"] = (d["Distance_From_Home_km"] > 100).astype(float).where(d["Distance_From_Home_km"].notna())
    d["High_Velocity"] = (d["Tx_Count_Last_1H"] >= 4).astype(float).where(d["Tx_Count_Last_1H"].notna())
    d["New_Account"] = (d["Account_Age_Days"] < 90).astype(float).where(d["Account_Age_Days"].notna())
    d["Very_New_Account"] = (d["Account_Age_Days"] < 30).astype(float).where(d["Account_Age_Days"].notna())
    d["High_Amount"] = (d["Amount_IQD"] > 1_000_000).astype(float).where(d["Amount_IQD"].notna())

    flags = d[["Is_Night", "Far_From_Home", "High_Velocity", "New_Account", "High_Amount", "Is_Foreign_IP"]]
    d["Risk_Flag_Count"] = flags.sum(axis=1, skipna=True)
    d["Night_x_Foreign"] = d["Is_Night"] * d["Is_Foreign_IP"]
    d["Far_x_Foreign"] = d["Far_From_Home"] * d["Is_Foreign_IP"]
    d["Velocity_x_LogAmount"] = d["Tx_Count_Last_1H"] * d["Log_Amount"]
    d["NewAcct_x_LogAmount"] = d["New_Account"] * d["Log_Amount"]

    # missing-value indicators (the fact a value was corrupted can itself be informative)
    d["Miss_Amount"] = d["Amount_IQD"].isna().astype(float)
    d["Miss_Distance"] = d["Distance_From_Home_km"].isna().astype(float)
    d["Miss_TxCount"] = d["Tx_Count_Last_1H"].isna().astype(float)
    d["Miss_AccountAge"] = d["Account_Age_Days"].isna().astype(float)
    return d


MODEL_NUM = NUM_COLS[:-1] + ENGINEERED_NUM            # scaled
MODEL_BIN = ["Is_Foreign_IP"] + ENGINEERED_BIN        # kept as 0/1
MODEL_CAT = CAT_COLS                                  # one-hot
MODEL_COLS = MODEL_NUM + MODEL_BIN + MODEL_CAT


def prepare(df: pd.DataFrame, train: bool = False) -> pd.DataFrame:
    """raw dataframe -> cleaned + engineered dataframe (still contains NaNs)."""
    return engineer(clean(df, drop_duplicates=train))


# --------------------------------------------------------------------------- #
# 3. Extra features produced by gradient boosting
# --------------------------------------------------------------------------- #
class GBFeatureAugmenter(BaseEstimator, TransformerMixin):
    """Appends features learnt by a small LightGBM model to the input matrix:

    * gb_score  : log-odds of fraud predicted by the booster. On the TRAINING
                  data this is an OUT-OF-FOLD prediction (stacking), so the
                  downstream model never sees a score produced by a booster that
                  had already seen that row's label -> no leakage.
    * gb_leaves : one-hot of the leaf each row lands in for every tree
                  ("GBDT -> linear model" trick from Facebook's ad-click paper).
                  Each leaf is a learned, non-linear rule such as
                  'night AND far AND new account'.
    """

    def __init__(self, n_estimators=40, num_leaves=4, learning_rate=0.1,
                 use_score=True, use_leaves=True, cv=5, random_state=42, impute=True):
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.use_score = use_score
        self.use_leaves = use_leaves
        self.cv = cv
        self.random_state = random_state
        self.impute = impute      # median-impute the pass-through columns for the linear model

    def _fill(self, X):
        if not self.impute:
            return X
        return np.where(np.isnan(X), self.medians_, X)

    def _make(self):
        return LGBMClassifier(
            n_estimators=self.n_estimators, num_leaves=self.num_leaves,
            learning_rate=self.learning_rate, min_child_samples=5,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            class_weight="balanced", random_state=self.random_state,
            n_jobs=1, verbose=-1)

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        # LightGBM handles NaN natively (learns which branch missing values take),
        # so the booster is trained on the NON-imputed matrix; only the columns
        # handed on to the linear model are median-imputed (medians from train fold).
        self.medians_ = np.nan_to_num(np.nanmedian(X, axis=0))
        self.gb_ = self._make().fit(X, y)
        parts = [self._fill(X)]
        if self.use_score:
            skf = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
            oof = cross_val_predict(self._make(), X, y, cv=skf, method="predict_proba")[:, 1]
            parts.append(self._logit(oof)[:, None])
        if self.use_leaves:
            leaves = self.gb_.predict(X, pred_leaf=True)
            self.leaf_max_ = leaves.max(axis=0) + 1
            parts.append(self._onehot(leaves))
        return np.hstack(parts)

    def _onehot(self, leaves):
        out = np.zeros((leaves.shape[0], int(self.leaf_max_.sum())))
        offset = 0
        for j in range(leaves.shape[1]):
            idx = np.clip(leaves[:, j], 0, self.leaf_max_[j] - 1)
            out[np.arange(leaves.shape[0]), offset + idx] = 1
            offset += int(self.leaf_max_[j])
        return out

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        parts = [self._fill(X)]
        if self.use_score:
            parts.append(self._logit(self.gb_.predict_proba(X)[:, 1])[:, None])
        if self.use_leaves:
            parts.append(self._onehot(self.gb_.predict(X, pred_leaf=True)))
        return np.hstack(parts)
