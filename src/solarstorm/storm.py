"""Model 3: probability that a storm (Dst <= threshold) starts within the next H hours.

Feature sets compared on identical rows and an identical chronological split:
  dst_only         Dst history only (persistence-style baseline)
  dst_mapped_B     + B mapped from DSCOVR to Wind-equivalent (no plasma)
  dst_proton_est   + proton n, V, T *estimated from mapped B*  (the pipeline asked for)
  dst_wind_true    + real Wind proton measurements  (oracle upper bound)
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .mappers import split_masks

DST_COLS = ["dst", "dst_l1", "dst_l2", "dst_l3", "dst_l6", "dst_l12", "ddst", "dst_min24"]
B_COLS = ["bz", "bz_min", "bt", "bz_l1", "bz_l2", "bz_l3"]
P_COLS = ["n", "v", "vmax", "t", "pdyn", "ey", "ey_l1", "ey_l2", "ey_l3", "pdyn_l1", "v_l1"]
SETS = {
    "dst_only": DST_COLS,
    "dst_mapped_B": DST_COLS + B_COLS,
    "dst_proton_est": DST_COLS + B_COLS + P_COLS,
    "dst_wind_true": DST_COLS + B_COLS + P_COLS,
}
PREFIX = {  # canonical name -> column in the hourly table, per source
    "est": dict(bz="m_bz_mean", bz_min="m_bz_min", bt="m_bt_mean", n="e_n_mean", v="e_v_mean", vmax="e_v_max", t="e_t_mean"),
    "true": dict(bz="w_bz_mean", bz_min="w_bz_min", bt="w_bt_mean", n="w_n_mean", v="w_v_mean", vmax="w_v_max", t="w_t_mean"),
}


# ------------------------------------------------------------------ features
def hourly_table(feat: pd.DataFrame, cadence_min: int) -> pd.DataFrame:
    need = int(0.66 * 60 / cadence_min)
    g = feat.resample("1h", label="right", closed="right")
    h = pd.DataFrame({
        "m_bz_mean": g["m_bz"].mean(), "m_bz_min": g["m_bz"].min(), "m_bt_mean": g["m_bt"].mean(),
        "e_n_mean": g["e_n"].mean(), "e_v_mean": g["e_v"].mean(), "e_v_max": g["e_v"].max(), "e_t_mean": g["e_t"].mean(),
        "w_bz_mean": g["w_bz"].mean(), "w_bz_min": g["w_bz"].min(), "w_bt_mean": g["w_bt"].mean(),
        "w_n_mean": g["w_n"].mean(), "w_v_mean": g["w_v"].mean(), "w_v_max": g["w_v"].max(), "w_t_mean": g["w_t"].mean()})
    for cols, probe in ((["m_bz_mean", "m_bz_min", "m_bt_mean", "e_n_mean", "e_v_mean", "e_v_max", "e_t_mean"], "m_bz"),
                        (["w_bz_mean", "w_bz_min", "w_bt_mean", "w_n_mean", "w_v_mean", "w_v_max", "w_t_mean"], "w_v")):
        h.loc[g[probe].count() < need, cols] = np.nan
    return h


def sw_features(h: pd.DataFrame, source: str) -> pd.DataFrame:
    p = PREFIX[source]
    f = pd.DataFrame({k: h[v] for k, v in p.items()})
    f["pdyn"] = 1.6726e-6 * f["n"] * f["v"] ** 2          # nPa
    f["ey"] = -f["v"] * f["bz"] * 1e-3                    # mV/m (GSE)
    for lag in (1, 2, 3):
        f[f"ey_l{lag}"] = f["ey"].shift(lag)
        f[f"bz_l{lag}"] = f["bz"].shift(lag)
    f["pdyn_l1"], f["v_l1"] = f["pdyn"].shift(1), f["v"].shift(1)
    return f


def dst_features(dst: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame({"dst": dst})
    for lag in (1, 2, 3, 6, 12):
        f[f"dst_l{lag}"] = dst.shift(lag)
    f["ddst"] = dst - f["dst_l1"]
    f["dst_min24"] = dst.rolling(24, min_periods=12).min()
    return f


def build_table(cfg, feat: pd.DataFrame, dst: pd.DataFrame):
    s = cfg["storm"]
    h = hourly_table(feat, cfg["data"]["cadence_min"])
    d = dst["dst"].reindex(h.index)
    est, true, dstf = sw_features(h, "est"), sw_features(h, "true"), dst_features(d)
    H, thr = s["horizon_hours"], s["dst_threshold"]
    r = d.iloc[::-1].rolling(H, min_periods=H).min().iloc[::-1]
    fut_min = r.shift(-1)                                  # min Dst over t+1 .. t+H
    y = (fut_min <= thr).astype(int)
    valid = fut_min.notna() & d.notna()
    if s["onset_only"]:
        valid &= d > thr
    common = valid & h["e_v_mean"].notna() & h["w_v_mean"].notna() & h["m_bz_mean"].notna()
    X = {}
    for name, cols in SETS.items():
        src = true if name == "dst_wind_true" else est
        X[name] = pd.concat([dstf, src], axis=1)[cols]
    return X, y, common, d, fut_min


# ------------------------------------------------------------------ metrics
def select_threshold(y, p, policy, beta, max_pofd):
    if y.sum() == 0:
        return 0.5
    best, best_score = 0.5, -1.0
    for th in np.unique(np.quantile(p, np.linspace(0.5, 0.9995, 400))):
        pred = p >= th
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        fn, tn = np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        pofd = fp / (fp + tn) if fp + tn else 0.0
        b = 1.0 if policy == "max_f1" else beta
        if policy == "pofd":
            score = rec if pofd <= max_pofd else -1.0
        else:
            score = (1 + b * b) * prec * rec / (b * b * prec + rec) if prec + rec else 0.0
        if score > best_score:
            best, best_score = float(th), score
    return best


def binary_metrics(y, p, th) -> dict:
    pred = p >= th
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    div = lambda a, b: float(a / b) if b else float("nan")
    out = {"threshold": float(th), "n": int(len(y)), "n_pos": int(y.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
           "false_alarm_rate_pofd": div(fp, fp + tn),       # FP / (FP + TN)
           "false_alarm_ratio": div(fp, tp + fp),            # FP / (FP + TP) = 1 - precision
           "tss": div(tp, tp + fn) - div(fp, fp + tn) if (tp + fn) and (fp + tn) else float("nan"),
           "brier": float(brier_score_loss(y, p))}
    if 0 < y.sum() < len(y):
        out["roc_auc"], out["pr_auc"] = float(roc_auc_score(y, p)), float(average_precision_score(y, p))
    return out


def storm_onsets(dst: pd.Series, thr: float, quiet_hours: int = 12) -> pd.DatetimeIndex:
    quiet = (dst > thr).astype(int).rolling(quiet_hours).sum().shift(1) == quiet_hours
    return dst.index[(dst <= thr) & quiet]


def event_table(onsets, dst, probs: pd.DataFrame, thresholds: dict, H: int, ext_thr: float) -> pd.DataFrame:
    rows = []
    for t in onsets:
        win = probs.loc[t - pd.Timedelta(hours=H): t - pd.Timedelta(hours=1)]
        r = {"onset": t, "min_dst_72h": float(dst.loc[t: t + pd.Timedelta(hours=72)].min())}
        r["extreme"] = r["min_dst_72h"] <= ext_thr
        for name, th in thresholds.items():
            w = win[name].dropna()
            if w.empty:
                r[f"{name}_hit"], r[f"{name}_max_prob"], r[f"{name}_lead_h"] = None, np.nan, np.nan
                continue
            fired = w[w >= th]
            r[f"{name}_hit"] = bool(len(fired))
            r[f"{name}_max_prob"] = float(w.max())
            r[f"{name}_lead_h"] = float((t - fired.index[0]) / pd.Timedelta(hours=1)) if len(fired) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_events(ev: pd.DataFrame, names) -> dict:
    out = {}
    for label, sub in (("all_storms", ev), ("extreme_storms", ev[ev["extreme"]])):
        res = {"n_events": int(len(sub))}
        for n in names:
            h = sub[f"{n}_hit"].dropna()
            res[n] = {"n_scored": int(len(h)), "n_hit": int(h.sum()), "event_recall": float(h.mean()) if len(h) else None,
                      "median_lead_h": float(sub[f"{n}_lead_h"].median()) if len(h) and h.sum() else None}
        out[label] = res
    return out


# ------------------------------------------------------------------ driver
def run_storm(cfg, log=print):
    out = cfg["output_dir"]
    s = cfg["storm"]
    feat = pd.read_parquet(out / "features_5min.parquet")
    dst = pd.read_parquet(cfg["data"]["processed_dir"] / "dst_hourly.parquet")
    X, y, common, d, fut_min = build_table(cfg, feat, dst)
    masks = split_masks(X["dst_only"].index, cfg)
    H = s["horizon_hours"]
    purge = pd.Timedelta(hours=H)
    idx = X["dst_only"].index
    tr_end = pd.Timestamp(cfg["split"]["train_end"]) + pd.Timedelta(days=1)
    va_end = pd.Timestamp(cfg["split"]["val_end"]) + pd.Timedelta(days=1)
    sel = {"train": common & masks["train"] & (idx <= tr_end - purge),     # purge: labels look H hours ahead
           "val": common & masks["val"] & (idx <= va_end - purge),
           "test": common & masks["test"]}
    ytr, yva, yte = (y[sel[k]].to_numpy() for k in ("train", "val", "test"))
    log(f"hourly rows train/val/test = {sel['train'].sum():,}/{sel['val'].sum():,}/{sel['test'].sum():,}; "
        f"positives = {ytr.sum()}/{yva.sum()}/{yte.sum()}")
    if ytr.sum() < 5:
        raise RuntimeError("Fewer than 5 positive training hours - widen the date range or relax dst_threshold.")

    results, probs, thresholds = {}, pd.DataFrame(index=idx[sel["test"]]), {}
    probs_val = {}
    for name in SETS:
        clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=40,
                                             l2_regularization=1.0, random_state=cfg["train"]["seed"])
        clf.fit(X[name][sel["train"]], ytr)
        pv, pt = clf.predict_proba(X[name][sel["val"]])[:, 1], clf.predict_proba(X[name][sel["test"]])[:, 1]
        th = select_threshold(yva, pv, s["threshold_policy"], s["fbeta"], s["max_pofd"])
        thresholds[name], probs[name], probs_val[name] = th, pt, pv
        results[name] = {"val": binary_metrics(yva, pv, th) if len(yva) else {}, "test": binary_metrics(yte, pt, th)}
        t = results[name]["test"]
        log(f"[{name:15s}] thr={th:.3f}  test precision={t['precision']:.3f} recall={t['recall']:.3f} "
            f"POFD={t['false_alarm_rate_pofd']:.4f} FAR-ratio={t['false_alarm_ratio']:.3f}")

    # event-level view over the whole test period (alarms issued in the H hours before onset)
    onsets = storm_onsets(d, s["dst_threshold"])
    onsets = onsets[onsets > va_end]
    ev = event_table(onsets, d, probs, thresholds, H, s["extreme_threshold"])
    ev.to_csv(out / "events_test.csv", index=False)
    summary = summarize_events(ev, list(SETS)) if len(ev) else {}
    (out / "storm_metrics.json").write_text(json.dumps(
        {"config": {k: s[k] for k in ("dst_threshold", "horizon_hours", "onset_only", "threshold_policy")},
         "metrics": results, "events_test": summary}, indent=2, default=float))
    pd.concat([probs, d.reindex(probs.index).rename("dst"), fut_min.reindex(probs.index).rename("future_min_dst"),
               y.reindex(probs.index).rename("label")], axis=1).to_csv(out / "predictions_test.csv")
    try:
        from .plots import make_plots
        make_plots(cfg, feat, d, probs, thresholds, results, ev, yte, sel["test"])
    except Exception as e:  # plotting must never break the run
        log(f"plotting skipped: {e}")
    return results, summary
