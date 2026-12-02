import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def make_plots(cfg, feat, dst, probs, thresholds, results, events, yte, test_sel):
    out = cfg["output_dir"]
    names = list(probs.columns)
    # ROC + PR
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for n in names:
        fpr, tpr, _ = roc_curve(yte, probs[n])
        pr, rc, _ = precision_recall_curve(yte, probs[n])
        ax[0].plot(fpr, tpr, label=n)
        ax[1].plot(rc, pr, label=n)
    ax[0].plot([0, 1], [0, 1], "k:", lw=.8)
    ax[0].set(xlabel="false alarm rate (POFD)", ylabel="recall", title="ROC (test)")
    ax[1].set(xlabel="recall", ylabel="precision", title=f"Precision-recall (test, base rate {yte.mean():.3f})")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "roc_pr_test.png", dpi=140); plt.close(fig)

    # strongest test storm timeline
    if len(events):
        ev = events.loc[events["min_dst_72h"].idxmin()]
        t0 = ev["onset"]
        a, b = t0 - pd.Timedelta(days=3), t0 + pd.Timedelta(days=3)
        fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        ax[0].plot(dst.loc[a:b], "k"); ax[0].axhline(cfg["storm"]["dst_threshold"], color="r", ls="--", lw=.8)
        ax[0].axvline(t0, color="gray", ls=":"); ax[0].set_ylabel("Dst [nT]")
        ax[0].set_title(f"Strongest storm in test period (min Dst {ev['min_dst_72h']:.0f} nT)")
        for n in names:
            ax[1].plot(probs[n].loc[a:b], label=n)
        ax[1].set_ylabel("P(storm onset in next "
                         f"{cfg['storm']['horizon_hours']} h)"); ax[1].legend(fontsize=8)
        f = feat.loc[a:b]
        ax[2].plot(f["w_v"], label="Wind V (measured)", color="k", lw=.8)
        ax[2].plot(f["e_v"], label="V estimated from DSCOVR B", color="C3", lw=.8)
        ax[2].set_ylabel("V [km/s]"); ax[2].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "storm_timeline.png", dpi=140); plt.close(fig)

    # proton estimate scatter
    ok = feat[["e_v", "w_v"]].dropna()
    if len(ok) > 100:
        ok = ok.iloc[:: max(1, len(ok) // 30000)]
        fig, ax = plt.subplots(figsize=(4.8, 4.5))
        ax.hexbin(ok["w_v"], ok["e_v"], gridsize=60, bins="log", mincnt=1)
        lim = [250, 900]; ax.plot(lim, lim, "r:"); ax.set(xlim=lim, ylim=lim, xlabel="Wind V measured [km/s]",
                                                         ylabel="V estimated from B [km/s]")
        fig.tight_layout(); fig.savefig(out / "velocity_estimate.png", dpi=140); plt.close(fig)
