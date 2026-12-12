import json, joblib
import numpy as np, pandas as pd
from config import *

model = joblib.load("models/model.joblib")
calibrator = joblib.load("models/calibrator.joblib")
threshold = json.load(open("models/threshold.json"))["threshold"]
features = json.load(open("models/features.json"))
data = pd.read_csv(FEATURES_CSV, parse_dates=["timestamp"]).sort_values(["machine_id", "timestamp"]).reset_index(drop=True)


def band(p):
    if p >= threshold:
        return "HIGH"
    return "MEDIUM" if p >= threshold / 2 else "LOW"


def risk_assessment(machine_id, as_of):
    as_of = pd.Timestamp(as_of)
    d = data[(data.machine_id == machine_id) & (data.timestamp <= as_of)]
    X = d[features]
    p = calibrator.predict(model.predict_proba(X)[:, 1])
    contrib = model.predict(X.iloc[[-1]], pred_contrib=True)[0][:-1]
    top = np.argsort(-abs(contrib))[:3]
    last7 = p[(d.timestamp >= as_of - pd.Timedelta(days=7)).values]
    change = last7[-1] - last7[0]
    return {
        "machine_id": machine_id,
        "as_of": str(d.timestamp.iloc[-1]),
        "p_cal": float(p[-1]),
        "band": band(p[-1]),
        "top_features": [{"feature": features[i], "value": float(X.iloc[-1, i]), "contribution": round(float(contrib[i]), 3)} for i in top],
        "trend_7d": {"start": float(last7[0]), "end": float(last7[-1]),
                     "direction": "up" if change > 0.01 else "down" if change < -0.01 else "flat"},
        "expected_benefit": float(p[-1] * PREVENTION_RATE * C_FAIL - C_INSPECT),
    }


def watchlist(date, n=10):
    as_of = pd.Timestamp(date) + pd.Timedelta(hours=23, minutes=59)
    rows = [risk_assessment(m, as_of) for m in data.machine_id.unique()]
    w = pd.DataFrame([{"machine_id": r["machine_id"], "p_cal": r["p_cal"], "band": r["band"],
                       "expected_benefit": r["expected_benefit"]} for r in rows])
    w = w.sort_values("expected_benefit", ascending=False).head(n).reset_index(drop=True)
    w.to_csv(f"results/watchlist_{date}.csv", index=False)
    return w
