"""Streamlit demo: interactive fraud checker.  Run:  streamlit run app.py"""
import json
import joblib
import pandas as pd
import streamlit as st
from fraud_utils import prepare, MODEL_COLS, ID_COL

st.set_page_config(page_title="Iraq Payment Fraud Detector", page_icon="🛡️", layout="wide")
bundle = joblib.load("model.joblib")
pipe, thr = bundle["pipeline"], bundle["threshold"]
metrics = json.load(open("metrics.json", encoding="utf-8"))

CITIES = ["Baghdad", "Erbil", "Basra", "Najaf", "Karbala", "Sulaymaniyah", "Nineveh"]
METHODS = ["QiCard", "ZainCash", "MasterCard_Rafidain", "FIB_Card", "AsiaHawala"]
MERCHANTS = ["Supermarket", "Telecom_Recharge", "Fuel_Station", "Online_Shopping", "Electronics", "Restaurant", "Travel_Booking"]
DEVICES = ["Android", "iOS", "POS_Terminal", "Web_Browser"]


def score(df_raw: pd.DataFrame) -> pd.DataFrame:
    X = prepare(df_raw)
    p = pipe.predict_proba(X[MODEL_COLS])[:, 1]
    out = df_raw.copy()
    out["Fraud_Probability"] = p.round(4)
    out["Is_Fraud"] = (p >= thr).astype(int)
    return out


st.title("🛡️ Smart Fraud Detection – Iraqi Electronic Payments")
st.caption(f"Model: **{bundle['model_name']}** · decision threshold {thr:.2f}")

tab1, tab2, tab3 = st.tabs(["Check one transaction", "Batch CSV", "Model results"])

with tab1:
    c1, c2, c3 = st.columns(3)
    city = c1.selectbox("City", CITIES)
    method = c1.selectbox("Payment method", METHODS)
    merchant = c1.selectbox("Merchant category", MERCHANTS)
    device = c2.selectbox("Device", DEVICES)
    hour = c2.slider("Hour of day", 0, 23, 14)
    foreign = c2.checkbox("Foreign IP address")
    amount = c3.number_input("Amount (IQD)", 1000, 100_000_000, 150_000, step=10_000)
    dist = c3.number_input("Distance from last tx / home (km)", 0.0, 20000.0, 8.0)
    txc = c3.number_input("Transactions in last hour", 1, 50, 1)
    age = c3.number_input("Account age (days)", 0, 36500, 700)
    if st.button("Analyse transaction", type="primary"):
        row = pd.DataFrame([{ID_COL: "DEMO", "Hour_of_Day": hour, "City": city, "Payment_Method": method,
                             "Merchant_Category": merchant, "Device_Type": device, "Amount_IQD": amount,
                             "Distance_From_Home_km": dist, "Tx_Count_Last_1H": txc,
                             "Account_Age_Days": age, "Is_Foreign_IP": int(foreign)}])
        res = score(row).iloc[0]
        p = float(res["Fraud_Probability"])
        (st.error if res["Is_Fraud"] else st.success)(
            f"{'🚨 SUSPECTED FRAUD' if res['Is_Fraud'] else '✅ Looks normal'} — fraud probability {p:.1%}")
        st.progress(min(p, 1.0))
        flags = {"Night-time (0–5h)": hour <= 5, "Far from usual location (>100 km)": dist > 100,
                 "Burst of transactions (≥4/h)": txc >= 4, "New account (<90 days)": age < 90,
                 "High amount (>1M IQD)": amount > 1_000_000, "Foreign IP": foreign}
        st.write("**Risk signals triggered:** " + (", ".join(k for k, v in flags.items() if v) or "none"))

with tab2:
    up = st.file_uploader("Upload a CSV with the same columns as iraq_fraud_test.csv", type="csv")
    if up:
        res = score(pd.read_csv(up))
        st.metric("Flagged as fraud", f"{int(res.Is_Fraud.sum())} of {len(res)}")
        st.dataframe(res, use_container_width=True)
        st.download_button("Download predictions", res[[ID_COL, "Is_Fraud"]].to_csv(index=False), "predictions.csv")

with tab3:
    st.subheader("Hold-out performance (fraud class)")
    st.json(metrics["holdout"])
    st.subheader("Cross-validation comparison of all models")
    st.dataframe(pd.DataFrame(metrics["all_models_cv"]).set_index("model"), use_container_width=True)
    for f in ["eda_fraud_rate", "holdout_eval", "feature_importance"]:
        st.image(f"figures/{f}.png")
