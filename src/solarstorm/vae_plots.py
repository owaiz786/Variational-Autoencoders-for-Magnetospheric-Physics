"""All figures for the VAE + GRU pipeline. Every figure is independent: one failing never blocks the rest."""
from __future__ import annotations
import traceback

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

NAMES = {"raw_gru": "Raw GRU", "ae_gru": "AE + GRU", "vae_gru": "VAE + GRU (proposed)",
         "vae_gru_scores": "VAE scores + GRU (ablation)", "vae_score_logreg": "VAE score only (logreg)",
         "threshold_rule": "Ey threshold rule"}
COLORS = {"raw_gru": "#7f7f7f", "ae_gru": "#1f77b4", "vae_gru": "#d62728", "vae_gru_scores": "#ff7f0e",
          "vae_score_logreg": "#9467bd", "threshold_rule": "#2ca02c"}
SPLIT_COL = {"train": "#cfe3f5", "val": "#fde8c8", "test": "#f8d4d4"}
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _models(art):
    return [m for m in NAMES if m in art["probs"].columns]


# ------------------------------------------------------------------------------------------------ 1
def fig_overview(art, path):
    df, sc, spl = art["df"], art["storm"], art["split"]
    dst = df["dst"]
    daily = dst.resample("1D").min()
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), gridspec_kw={"height_ratios": [2, 1]})
    t0, t1, t2 = dst.index[0], pd.Timestamp(spl["train_end"]), pd.Timestamp(spl["val_end"])
    for a, b, k in ((t0, t1, "train"), (t1, t2, "val"), (t2, dst.index[-1], "test")):
        ax[0].axvspan(a, b, color=SPLIT_COL[k], label=k)
    ax[0].plot(daily.index, daily.values, color="k", lw=0.5)
    ax[0].axhline(sc["dst_threshold"], color="r", ls="--", lw=0.8, label=f"storm threshold {sc['dst_threshold']} nT")
    ax[0].set(ylabel="daily minimum Dst [nT]", title="Dst record and chronological split (no shuffling)")
    ax[0].legend(ncol=4, fontsize=8, loc="lower left")
    r = dst.copy()
    quiet = (r > sc["dst_threshold"]).astype(int).rolling(12).sum().shift(1) == 12
    onsets = r.index[(r <= sc["dst_threshold"]) & quiet]
    cnt = pd.Series(1, index=onsets).groupby(onsets.year).sum()
    cols = [SPLIT_COL["train"] if y <= t1.year else SPLIT_COL["val"] if y <= t2.year else SPLIT_COL["test"] for y in cnt.index]
    ax[1].bar(cnt.index, cnt.values, color=cols, edgecolor="k", lw=0.4)
    ax[1].set(ylabel="storm onsets", xlabel="year", title="Storm onsets per year (Dst <= threshold after 12 quiet hours)")
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 2
def fig_training(art, path):
    vh, ah, ch = art["vae_hist"], art["ae_hist"], art["clf_hist"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    e = np.arange(1, len(vh["train_loss"]) + 1)
    ax[0].plot(e, vh["train_loss"], label="train"); ax[0].plot(e, vh["val_loss"], label="held-out quiet")
    ax[0].set(title="VAE loss (recon + beta*KL)", xlabel="epoch"); ax[0].legend()
    ea = np.arange(1, len(ah["train_mse"]) + 1)
    ax[1].plot(e, vh["train_mse"], label="VAE train", color="C0"); ax[1].plot(e, vh["val_mse"], "--", label="VAE val", color="C0")
    ax[1].plot(ea, ah["train_mse"], label="AE train", color="C1"); ax[1].plot(ea, ah["val_mse"], "--", label="AE val", color="C1")
    ax[1].set(title="Reconstruction MSE (z-units)", xlabel="epoch", yscale="log"); ax[1].legend(fontsize=7)
    ax[2].plot(e, vh["train_kl"], label="KL train"); ax[2].plot(e, vh["val_kl"], label="KL val")
    ax2 = ax[2].twinx(); ax2.plot(e, vh["beta"], "k:", label="beta"); ax2.set_ylabel("beta"); ax2.grid(False)
    ax[2].set(title="KL divergence & annealing", xlabel="epoch"); ax[2].legend(loc="upper left", fontsize=7)
    for n, h in ch.items():
        ax[3].plot(np.arange(1, len(h["val_ap"]) + 1), h["val_ap"], label=NAMES[n], color=COLORS[n])
    ax[3].set(title="Classifier validation PR-AUC", xlabel="epoch"); ax[3].legend(fontsize=7)
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 3
def fig_reconstruction(art, path):
    ex = art["examples"]
    n = len(ex["orig"])
    if n == 0:
        raise ValueError("no example windows")
    chans = ["bz", "v", "ey"]
    ci = [art["channels"].index(c) for c in chans]
    fig, ax = plt.subplots(len(chans), n, figsize=(3.6 * n, 2.2 * len(chans)), sharex=True, squeeze=False)
    t = np.arange(-art["L"] + 1, 1)
    for j in range(n):
        for i, (c, k) in enumerate(zip(chans, ci)):
            ax[i, j].plot(t, ex["orig"][j][:, k], "k", label="observed")
            ax[i, j].plot(t, ex["recon"][j][:, k], "r--", label="VAE reconstruction")
            if i == 0:
                ax[i, j].set_title(f"{ex['labels'][j]}\n{pd.Timestamp(ex['times'][j]):%Y-%m-%d %H}h", fontsize=8)
            if j == 0:
                ax[i, j].set_ylabel(f"{c} (z-units)")
            if i == len(chans) - 1:
                ax[i, j].set_xlabel("hours before window end")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("VAE trained on quiet windows reconstructs quiet solar wind well and fails on pre-storm structure", y=1.02)
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 4
def fig_latent(art, path, tsne_points=3000):
    mu, y, mse, dst = art["mu_test"], art["y_test"], art["mse_test"], art["dst_test"]
    ref = art["mu_train_quiet"]
    rng = np.random.default_rng(0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos = min(len(pos), tsne_points // 3)
    sel = np.concatenate([rng.permutation(pos)[:n_pos], rng.permutation(neg)[: tsne_points - n_pos]]).astype(int)
    mu_s, y_s, mse_s, dst_s = mu[sel], y[sel], mse[sel], dst[sel]
    pca = PCA(n_components=2).fit(ref)
    Z, R = pca.transform(mu_s), pca.transform(ref)
    ev = pca.explained_variance_ratio_
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    ax[0, 0].scatter(R[:, 0], R[:, 1], s=4, c="#bbbbbb", label="quiet training windows (reference)")
    ax[0, 0].scatter(Z[y_s == 0, 0], Z[y_s == 0, 1], s=6, c="#1f77b4", alpha=0.5, label="test: no storm in next H h")
    ax[0, 0].scatter(Z[y_s == 1, 0], Z[y_s == 1, 1], s=10, c="#d62728", alpha=0.8, label="test: storm onset in next H h")
    ax[0, 0].set(title="Latent space (PCA fitted on quiet windows)", xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})")
    ax[0, 0].legend(fontsize=7, markerscale=2)
    sc1 = ax[0, 1].scatter(Z[:, 0], Z[:, 1], s=6, c=np.log10(mse_s + 1e-4), cmap="magma")
    ax[0, 1].set(title="Same projection coloured by log10 reconstruction error", xlabel="PC1", ylabel="PC2")
    fig.colorbar(sc1, ax=ax[0, 1], label="log10 MSE")
    lim = 2 * np.nanstd(dst_s) if np.isfinite(dst_s).any() else 50
    sc2 = ax[1, 0].scatter(Z[:, 0], Z[:, 1], s=6, c=dst_s, cmap="coolwarm_r", vmin=-lim, vmax=lim)
    ax[1, 0].set(title="Coloured by current Dst [nT]", xlabel="PC1", ylabel="PC2")
    fig.colorbar(sc2, ax=ax[1, 0], label="Dst [nT]")
    if len(mu_s) >= 60:
        perp = float(min(30, max(5, (len(mu_s) - 1) / 3 - 1)))
        T = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=0).fit_transform(mu_s)
        ax[1, 1].scatter(T[y_s == 0, 0], T[y_s == 0, 1], s=6, c="#1f77b4", alpha=0.5, label="no storm")
        ax[1, 1].scatter(T[y_s == 1, 0], T[y_s == 1, 1], s=10, c="#d62728", alpha=0.8, label="storm within H h")
        ax[1, 1].set(title=f"t-SNE of the latent mean ({len(mu_s)} test windows)", xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax[1, 1].legend(fontsize=7, markerscale=2)
    else:
        ax[1, 1].axis("off")
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 5
def fig_latent_physics(art, path):
    wm, wmu = art["win_mean"], art["win_mu"]
    zd = wmu.shape[1]
    corr = np.zeros((zd, wm.shape[1]))
    for i in range(zd):
        for j in range(wm.shape[1]):
            a, b = wmu[:, i], wm.iloc[:, j].to_numpy()
            corr[i, j] = np.corrcoef(a, b)[0, 1] if a.std() > 1e-8 and b.std() > 1e-8 else 0.0
    corr = np.nan_to_num(corr)
    tr = art.get("traversal")
    nrow = 2 if tr else 1
    fig = plt.figure(figsize=(13, 4.8 * nrow / 1.3 + 1))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1])
    a0 = fig.add_subplot(gs[:, 0])
    im = a0.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    a0.set_xticks(range(len(wm.columns))); a0.set_xticklabels(wm.columns, rotation=45, ha="right")
    a0.set_yticks(range(zd)); a0.set_yticklabels([f"z{i}" for i in range(zd)])
    a0.grid(False)
    for i in range(zd):
        for j in range(corr.shape[1]):
            a0.text(j, i, f"{corr[i, j]:.1f}", ha="center", va="center", fontsize=6)
    a0.set_title("Latent dim vs window-mean physical variable (corr.)")
    fig.colorbar(im, ax=a0, fraction=0.046)
    if tr:
        t = np.arange(-art["L"] + 1, 1)
        for r, (k, dec) in enumerate(zip(tr["dims"], tr["decoded"])):
            for c, ch in enumerate(("bz", "v")):
                a = fig.add_subplot(gs[r, 1 + c])
                cm = plt.cm.coolwarm(np.linspace(0, 1, len(tr["alphas"])))
                for al, d, col in zip(tr["alphas"], dec, cm):
                    a.plot(t, d[:, art["channels"].index(ch)], color=col, label=f"{al:+.0f}")
                a.set(title=f"decode z{k} sweep -> {ch}", xlabel="hours", ylabel="z-units")
                if r == 0 and c == 0:
                    a.legend(title="z value", fontsize=6, ncol=2)
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 6
def fig_anomaly(art, path):
    y, mse, kl = art["y_test"], art["mse_test"], art["kl_test"]
    H = art["storm"]["horizon_hours"]
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.9))
    for a, v, nm, floor in ((ax[0], mse, "reconstruction error", 1e-4), (ax[1], kl, "KL to quiet prior", 1e-3)):
        x = np.log10(v + floor)
        bins = np.linspace(np.nanpercentile(x, 0.5), np.nanpercentile(x, 99.5), 50)
        a.hist(x[y == 0], bins=bins, alpha=0.6, density=True, label="no storm", color="#1f77b4")
        if (y == 1).any():
            a.hist(x[y == 1], bins=bins, alpha=0.6, density=True, label=f"storm in next {H} h", color="#d62728")
        auc = roc_auc_score(y, x) if 0 < y.sum() < len(y) else float("nan")
        a.set(title=f"{nm}  (ROC-AUC {auc:.2f})", xlabel=f"log10 {nm}"); a.legend(fontsize=7)
    ev = art["events"]
    rel = np.arange(-48, 13)
    for a, ser, nm, fl in ((ax[2], art["mse"], "reconstruction error", 1e-4), (ax[3], art["kl"], "KL to quiet prior", 1e-3)):
        M = []
        for t in ev["onset"] if len(ev) else []:
            s = ser.reindex(t + pd.to_timedelta(rel, unit="h")).to_numpy()
            M.append(s)
        if M:
            M = np.log10(np.array(M, dtype=float) + fl)
            med = np.nanmedian(M, 0); lo, hi = np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0)
            a.plot(rel, med, color="#d62728"); a.fill_between(rel, lo, hi, color="#d62728", alpha=0.2)
            a.axvline(0, color="k", ls=":"); a.axvline(-H, color="gray", ls="--", lw=0.8)
            a.set(title=f"{nm} around storm onset (median, IQR; n={len(ev)})", xlabel="hours relative to onset", ylabel="log10 score")
        else:
            a.axis("off")
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 7
def fig_case_study(art, path):
    P, df = art["probs"], art["df"]
    ev, d = art["events"], df["dst"]
    if len(ev):
        t0 = ev.loc[ev["min_dst_72h"].idxmin(), "onset"]
    else:
        tst = d[d.index > pd.Timestamp(art["split"]["val_end"])]
        t0 = tst.idxmin() - pd.Timedelta(hours=12)
    a, b = t0 - pd.Timedelta(days=3), t0 + pd.Timedelta(days=3)
    fig, ax = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
    ax[0].plot(d.loc[a:b], "k"); ax[0].axhline(art["storm"]["dst_threshold"], color="r", ls="--", lw=0.8)
    ax[0].axvline(t0, color="gray", ls=":"); ax[0].set_ylabel("Dst [nT]")
    ax[0].set_title(f"Strongest test-period storm: onset {t0:%Y-%m-%d %H:%M}, min Dst {d.loc[t0:t0 + pd.Timedelta(hours=72)].min():.0f} nT")
    ax[1].plot(df["bz"].loc[a:b], "C0", label="Bz [nT]"); ax[1].axhline(0, color="k", lw=0.4)
    ax1b = ax[1].twinx(); ax1b.plot(df["v"].loc[a:b], "C3", lw=0.9, label="V [km/s]"); ax1b.grid(False); ax1b.set_ylabel("V [km/s]")
    ax[1].set_ylabel("Bz [nT]")
    ax[2].plot(art["mse"].loc[a:b], color="#8c564b"); ax[2].set(yscale="log", ylabel="recon. error (MSE)")
    ax[3].plot(art["kl"].loc[a:b], color="#17becf"); ax[3].set(yscale="log", ylabel="KL anomaly score")
    for m in ("vae_gru", "raw_gru", "ae_gru", "threshold_rule"):
        if m in P:
            ax[4].plot(P[m].loc[a:b], label=NAMES[m], color=COLORS[m], lw=1.1)
    if "vae_gru" in art["thresholds"]:
        ax[4].axhline(art["thresholds"]["vae_gru"], color=COLORS["vae_gru"], ls="--", lw=0.7)
    ax[4].set_ylabel(f"P(storm in next {art['storm']['horizon_hours']} h)"); ax[4].legend(fontsize=7)
    for x in ax:
        x.axvline(t0, color="gray", ls=":")
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 8
def fig_curves(art, path):
    P, y = art["probs"], art["y_test"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for m in _models(art):
        p = P[m].to_numpy()
        if 0 < y.sum() < len(y):
            fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
            ax[0].plot(fpr, tpr, label=NAMES[m], color=COLORS[m]); ax[1].plot(rc, pr, label=NAMES[m], color=COLORS[m])
            try:
                fp_, mp_ = calibration_curve(y, p, n_bins=8, strategy="quantile")
                ax[2].plot(mp_, fp_, "o-", ms=3, label=NAMES[m], color=COLORS[m])
            except ValueError:
                pass
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[0].set(xlabel="false-alarm rate (POFD)", ylabel="recall", title="ROC (test)")
    ax[1].axhline(y.mean(), color="k", ls=":", lw=0.8)
    ax[1].set(xlabel="recall", ylabel="precision", title=f"Precision-recall (test, base rate {y.mean():.3f})")
    top = max([0.05] + [ax[2].lines[i].get_xdata().max() for i in range(len(ax[2].lines))])
    ax[2].plot([0, top], [0, top], "k:", lw=0.8)
    ax[2].set(xlabel="mean predicted probability", ylabel="observed frequency", title="Reliability (quantile bins)")
    ax[0].legend(fontsize=7)
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 9
def fig_metrics(art, path):
    res, ev, sa = art["results"], art["events_summary"], art["seed_auc"]
    ms = _models(art)
    items = [("pr_auc", "PR-AUC (higher better)"), ("roc_auc", "ROC-AUC"), ("tss", "TSS = recall - POFD"), ("recall", "Recall @ val threshold"),
             ("precision", "Precision @ val threshold"), ("brier", "Brier score (lower better)"), ("ece", "ECE (lower better)"), ("event", "Event recall")]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for a, (k, title) in zip(ax.ravel(), items):
        vals, errs = [], []
        for m in ms:
            if k == "event":
                v = ev.get("all_storms", {}).get(m, {}).get("event_recall")
            else:
                v = res[m]["test"].get(k)
            vals.append(np.nan if v is None else v)
            if k == "pr_auc" and m in sa:
                xs = [r["pr_auc"] for r in sa[m] if r["pr_auc"] is not None]
                errs.append(np.std(xs) if len(xs) > 1 else 0.0)
                if xs:
                    vals[-1] = float(np.mean(xs))
            else:
                errs.append(0.0)
        a.barh([NAMES[m] for m in ms], np.nan_to_num(vals), xerr=errs, color=[COLORS[m] for m in ms], edgecolor="k", lw=0.4)
        a.set_title(title, fontsize=9); a.invert_yaxis()
        for i, v in enumerate(vals):
            a.text(0, i, " n/a" if not np.isfinite(v) else f" {v:.3f}", va="center", fontsize=7)
        if a is not ax[0, 0] and a is not ax[1, 0]:
            a.set_yticklabels([])
    fig.suptitle("Test-period comparison on identical rows (PR-AUC shows mean ± std over seeds for GRU models)", y=1.01)
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 10
def fig_lead(art, path):
    ev = art["events"]
    ms = _models(art)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    if len(ev):
        data, labels, cols = [], [], []
        for m in ms:
            if f"{m}_lead_h" in ev:
                v = ev[f"{m}_lead_h"].dropna().to_numpy()
                data.append(v if len(v) else np.array([np.nan])); labels.append(NAMES[m]); cols.append(COLORS[m])
        try:                                              # matplotlib >= 3.10 / older versions
            bp = ax[0].boxplot(data, orientation="horizontal", patch_artist=True)
        except TypeError:
            bp = ax[0].boxplot(data, vert=False, patch_artist=True)
        ax[0].set_yticks(range(1, len(labels) + 1)); ax[0].set_yticklabels(labels)
        for p, c in zip(bp["boxes"], cols):
            p.set_facecolor(c); p.set_alpha(0.6)
        ax[0].set(xlabel="hours between first alarm and storm onset", title="Lead time of hits (test storms)")
        ax[0].invert_yaxis()
        x = np.arange(len(ms)); w = 0.4
        s = art["events_summary"]
        ra = [(s["all_storms"].get(m, {}).get("event_recall") or 0) for m in ms]
        re_ = [(s["extreme_storms"].get(m, {}).get("event_recall") or 0) for m in ms]
        ax[1].bar(x - w / 2, ra, w, label=f"all storms (n={s['all_storms']['n_events']})", color="#4c72b0")
        ax[1].bar(x + w / 2, re_, w, label=f"severe storms (n={s['extreme_storms']['n_events']})", color="#c44e52")
        ax[1].set_xticks(x); ax[1].set_xticklabels([NAMES[m].replace(" (", "\n(") for m in ms], rotation=30, ha="right", fontsize=7)
        ax[1].set(ylabel="event recall", title="Fraction of storm onsets preceded by an alarm"); ax[1].legend(fontsize=7)
    else:
        ax[0].axis("off"); ax[1].axis("off")
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 11
def fig_robustness(art, path):
    rob = art["robustness"]
    ms = _models(art)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for r, metric in enumerate(("pr_auc", "recall")):
        for c, (kind, xl) in enumerate((("noise", "Gaussian noise added to every input (σ, z-units)"),
                                        ("dropout", "fraction of hours dropped, then interpolated"))):
            levels = sorted(rob[kind], key=float)
            for m in ms:
                ys = [rob[kind][l][m][metric] for l in levels]
                ax[r, c].plot([float(l) for l in levels], [np.nan if v is None else v for v in ys], "o-", label=NAMES[m], color=COLORS[m])
            ax[r, c].set(xlabel=xl, ylabel="PR-AUC" if metric == "pr_auc" else "recall (threshold frozen on clean val)",
                         title=("PR-AUC" if metric == "pr_auc" else "Recall") + f" vs {kind}")
    ax[0, 0].legend(fontsize=7)
    _save(fig, path)


# ------------------------------------------------------------------------------------------------ 12
def fig_confusion(art, path):
    ms = [m for m in ("threshold_rule", "raw_gru", "ae_gru", "vae_gru") if m in art["results"]]
    fig, ax = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.6))
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, ms):
        t = art["results"][m]["test"]
        M = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
        a.imshow(np.log10(M + 1), cmap="Blues"); a.grid(False)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{M[i, j]:,}", ha="center", va="center", fontsize=9)
        a.set_xticks([0, 1]); a.set_xticklabels(["no alarm", "alarm"]); a.set_yticks([0, 1]); a.set_yticklabels(["no storm", "storm"])
        a.set_title(f"{NAMES[m]}\nthr={t['threshold']:.3f}", fontsize=8)
    _save(fig, path)


FIGS = [("01_data_overview", fig_overview), ("02_training_curves", fig_training), ("03_vae_reconstructions", fig_reconstruction),
        ("04_latent_space", fig_latent), ("05_latent_vs_physics", fig_latent_physics), ("06_anomaly_scores", fig_anomaly),
        ("07_storm_case_study", fig_case_study), ("08_roc_pr_calibration", fig_curves), ("09_metrics_comparison", fig_metrics),
        ("10_lead_time_event_recall", fig_lead), ("11_robustness", fig_robustness), ("12_confusion_matrices", fig_confusion)]


def make_all_plots(cfg, art, log=print):
    fd = cfg["output_dir"] / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    made = []
    for name, fn in FIGS:
        p = fd / f"{name}.png"
        try:
            if fn is fig_latent:
                fn(art, p, cfg["plots"]["tsne_points"])
            else:
                fn(art, p)
            made.append(p)
        except Exception as e:
            log(f"  figure {name} skipped: {type(e).__name__}: {e}")
            traceback.print_exc()
            plt.close("all")
    log(f"  saved {len(made)}/{len(FIGS)} figures to {fd}")
    return made
