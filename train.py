import json, joblib, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from config import *

H = pd.Timedelta(hours=H_HOURS)
df = pd.read_csv(FEATURES_CSV, parse_dates=["timestamp"])
df = df.sort_values(["machine_id", "timestamp"], kind="stable").reset_index(drop=True)
df["y"] = df["failure_within_24h"]

skip = ["reading_id", "machine_id", "plant", "machine_type", "business_criticality", "timestamp",
        "timestamp_conflict", "temperature_c_missing", "vibration_mm_s_missing", "failure_within_24h", "split", "y"]
features = [c for c in df.columns if c not in skip]

print(df.shape, df.machine_id.nunique(), "machines", df.timestamp.min(), "to", df.timestamp.max())
print("missing:", df.isna().sum()[lambda s: s > 0].to_dict())
print("positive rate:", round(df.y.mean(), 4), " unknown labels:", df.y.isna().sum())
print("C_FAIL", round(C_FAIL), "C_INSPECT", round(C_INSPECT), "PREVENTION_RATE", PREVENTION_RATE, "(assumed)")
print(len(features), "features:", features)

a = df[~df.timestamp_conflict & (df.machine_id == "M-001")]
assert np.allclose(a.temperature_c.shift(1)[1:], a.temperature_c_lag1[1:], equal_nan=True)


def get_split(fracs=None):
    if fracs is None:
        s = df.split
        return {"train": s == "train", "calib": s == "validation", "test": s == "test"}
    t = np.sort(df.timestamp.unique())
    a, b = t[int(len(t) * fracs[0])], t[int(len(t) * fracs[1])]
    ok = df.y.notna()

    return {"train": ok & (df.timestamp + H < a), "calib": ok & (df.timestamp >= a) & (df.timestamp + H < b),
            "test": ok & (df.timestamp >= b)}


def alerts_per_day(score, ts, thr):
    return (score >= thr).groupby(ts.dt.date).sum()


def pick_threshold(score, ts):
    for t in np.unique(np.quantile(score, np.linspace(0, 1, 1001))):
        if alerts_per_day(score, ts, t).median() <= ALERT_BUDGET_PER_DAY:
            return float(t)
    return float(score.max())


def failure_events(d, score, thr):

    t0, t1 = d.timestamp.min(), d.timestamp.max()
    rows = []
    for _, f in failures[(failures.event_timestamp > t0) & (failures.event_timestamp <= t1 + H)].iterrows():
        w = d[(d.machine_id == f.machine_id) & (d.timestamp >= f.event_timestamp - H) & (d.timestamp < f.event_timestamp)]
        s = score[w.index]
        first = w.timestamp[s >= thr].min()
        rows.append({"machine_id": f.machine_id, "failure_time": f.event_timestamp, "caught": s.max() >= thr,
                     "lead_h": (f.event_timestamp - first).total_seconds() / 3600, "max_score": s.max()})
    return pd.DataFrame(rows)


def benefit(tp, fp, rate):
    return rate * C_FAIL * tp - C_INSPECT * (tp + fp)


def evaluate(name, score, thr, d):
    y = d.y
    ev = failure_events(d, score, thr)
    alert = score >= thr
    apd = alerts_per_day(score, d.timestamp, thr)
    tp, fp = int(ev.caught.sum()), int((alert & (y == 0)).sum())
    return {"model": name, "AP": average_precision_score(y, score), "ROC_AUC": roc_auc_score(y, score), "threshold": thr,
            "recall": (alert & (y == 1)).sum() / y.sum(), "precision": (alert & (y == 1)).sum() / max(alert.sum(), 1),
            "alerts_day_median": apd.median(), "alerts_day_max": apd.max(),
            "failures": len(ev), "caught": tp, "machine_catch_rate": ev.groupby("machine_id").caught.any().mean(),
            "lead_h_median": ev.lead_h[ev.caught].median(), "lead_h_min": ev.lead_h[ev.caught].min(),
            "lead_h_max": ev.lead_h[ev.caught].max(), "FP_rows": fp, "net_benefit": benefit(tp, fp, PREVENTION_RATE)}, ev


def run(fracs=None, save=False):
    m = get_split(fracs)
    X, y = df[features], df.y
    n_fail = {k: int(((failures.event_timestamp > df.timestamp[v].min()) &
                      (failures.event_timestamp <= df.timestamp[v].max() + H)).sum()) for k, v in m.items()}
    print("\nsplit", fracs or "from csv", "- failures per slice:", n_fail, "- positive rows:", [int(y[v].sum()) for v in m.values()])
    if n_fail["test"] < 10:
        print("WARNING: fewer than 10 failures in the test slice")
    Xtr, ytr, Xca, yca, Xte, yte = X[m["train"]], y[m["train"]], X[m["calib"]], y[m["calib"]], X[m["test"]], y[m["test"]]
    dca, dte = df[m["calib"]], df[m["test"]]


    rule_ca, rule_te = Xca.vibration_zscore.fillna(0), Xte.vibration_zscore.fillna(0)
    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    logit.fit(Xtr, ytr)
    lr_ca = pd.Series(logit.predict_proba(Xca)[:, 1], index=Xca.index)
    lr_te = pd.Series(logit.predict_proba(Xte)[:, 1], index=Xte.index)


    best = None
    for nl, lr, n in itertools.product([7, 15, 31], [0.03, 0.1], [100, 300]):
        mod = LGBMClassifier(num_leaves=nl, learning_rate=lr, n_estimators=n, is_unbalance=True, random_state=0, verbose=-1)
        mod.fit(Xtr, ytr)
        ap = average_precision_score(yca, mod.predict_proba(Xca)[:, 1])
        if best is None or ap > best[0]:
            best = (ap, mod, (nl, lr, n))
    model = best[1]
    print("best (num_leaves, lr, n_estimators):", best[2], "calib AP", round(best[0], 4))


    raw_ca = model.predict_proba(Xca)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_ca, yca)
    thr = pick_threshold(pd.Series(iso.predict(raw_ca), index=Xca.index), dca.timestamp)
    raw_te = pd.Series(model.predict_proba(Xte)[:, 1], index=Xte.index)
    cal_te = pd.Series(iso.predict(raw_te), index=Xte.index)

    res, evs = [], {}
    for name, s, thr_ in [("rule", rule_te, pick_threshold(rule_ca, dca.timestamp)),
                          ("logistic", lr_te, pick_threshold(lr_ca, dca.timestamp)),
                          ("lightgbm", cal_te, thr)]:
        r, evs[name] = evaluate(name, s, thr_, dte)
        res.append(r)
    res = pd.DataFrame(res)
    res["brier_raw"] = [np.nan, brier_score_loss(yte, lr_te), brier_score_loss(yte, raw_te)]
    res["brier_cal"] = [np.nan, np.nan, brier_score_loss(yte, cal_te)]
    if not save:
        return res

    joblib.dump(model, "models/model.joblib")
    joblib.dump(iso, "models/calibrator.joblib")
    json.dump({"threshold": thr}, open("models/threshold.json", "w"))
    json.dump(features, open("models/features.json", "w"))
    res.to_csv("results/metrics.csv", index=False)

    r = res.set_index("model").loc["lightgbm"]
    sens = pd.DataFrame({"prevention_rate": [0.3, 0.5, 0.7, 0.9]})
    sens["net_benefit"] = [benefit(r.caught, r.FP_rows, p) for p in sens.prevention_rate]
    sens.to_csv("results/sensitivity.csv", index=False)

    rel = []
    for kind, p in [("raw", raw_te), ("calibrated", cal_te)]:
        g = pd.DataFrame({"p": p, "y": yte}).groupby(pd.cut(p, np.linspace(0, 1, 11), include_lowest=True), observed=True)
        t = g.agg(n=("y", "size"), mean_pred=("p", "mean"), frac_pos=("y", "mean")).reset_index(drop=True)
        t["kind"] = kind
        rel.append(t)
        plt.plot(t.mean_pred, t.frac_pos, "o-", label=kind)
    pd.concat(rel).to_csv("results/reliability.csv", index=False)
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("predicted"); plt.ylabel("observed"); plt.legend(); plt.savefig("results/reliability.png")

    rows = []
    for t, g in dte.groupby("machine_type"):
        s = cal_te[g.index]
        row = {"machine_type": t, "alert_rate": (s >= thr).mean(), "score_median": s.median(), "score_max": s.max()}
        if g.y.sum() > 0:
            e = evs["lightgbm"]
            e = e[e.machine_id.isin(g.machine_id)]
            row.update(AP=average_precision_score(g.y, s), failures=len(e), caught=int(e.caught.sum()), note="")
        else:
            row["note"] = "transferred, unverified"
        rows.append(row)
    pd.DataFrame(rows).to_csv("results/by_machine_type.csv", index=False)
    e = evs["lightgbm"]
    e[~e.caught].to_csv("results/missed_failures.csv", index=False)

    raw_all = model.predict_proba(X)[:, 1]
    p_cal = iso.predict(raw_all)
    pd.DataFrame({"machine_id": df.machine_id, "timestamp": df.timestamp, "p_raw": raw_all, "p_cal": p_cal}).to_csv("data/risk_scores.csv", index=False)
    print("risk bands:", pd.cut(p_cal, [-1, thr / 2 - 1e-12, thr - 1e-12, 2], labels=["LOW", "MEDIUM", "HIGH"]).value_counts().to_dict())
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main = run(save=True)
    rows = [main.set_index("model").loc["lightgbm"]] + [run(f).set_index("model").loc["lightgbm"] for f in [(0.6, 0.8), (0.65, 0.82)]]
    spread = pd.DataFrame(rows, index=["csv split", "0.6/0.8", "0.65/0.82"])[["AP", "recall", "failures", "caught"]]
    spread.to_csv("results/split_spread.csv")
    print("\nMETRICS (test)\n", main.round(4).set_index("model").T)
    print("\nSPLIT SPREAD\n", spread.round(3))

    import risk
    rs = pd.read_csv("data/risk_scores.csv", parse_dates=["timestamp"])
    rs = rs[(rs.timestamp >= df.timestamp[df.split == "test"].min()) & (rs.p_cal >= risk.threshold)]
    day = rs.timestamp.dt.date.value_counts().idxmax()
    wl = risk.watchlist(day)
    print("\nWATCHLIST", day, "\n", wl)
    print(json.dumps(risk.risk_assessment(wl.machine_id[0], str(day) + " 23:59"), indent=1))
