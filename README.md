# solarstorm — DSCOVR → Wind mapping → proton estimates → geomagnetic storm probability

End-to-end, reproducible pipeline for detecting geomagnetic storms (and tracking how well it does on
the extreme tail, i.e. "Carrington-direction" events) from L1 solar-wind data.

```
DSCOVR magnetometer ──► Model 1 (LSTM) ──► Wind-equivalent B ──► Model 2 (LSTM) ──► proton n, V, T
                                                      │                                   │
                                                      └──────────────┬────────────────────┘
                                         Dst index (OMNI) ──► Model 3 (gradient boosting)
                                                              P(storm onset within next 6 h)
```

| Step | What it does | Code |
|---|---|---|
| 1 | Download DSCOVR mag, Wind MFI + SWE (all NASA SPDF) and Dst (OMNI2) | `download.py` |
| 2 | Read, clean, resample to 5 min, align; hourly Dst | `data.py` |
| 3 | **Model 1**: DSCOVR B → Wind B (sequence model, residual LSTM) | `mappers.py` |
| 4 | **Model 2**: B history → proton density, speed, temperature | `mappers.py` |
| 5 | **Model 3**: proton estimates + Dst → storm probability | `storm.py` |
| 6 | Chronological evaluation: precision, recall, false-alarm rate, event-level hits, plots | `storm.py`, `plots.py` |

## NEW: VAE + GRU storm forecasting (self-contained, runs on Google Colab)

A second, lighter pipeline that implements the "uncertainty-aware anomaly detection + storm forecasting" idea:

```
hourly L1 solar wind (OMNI2 = ACE/Wind/DSCOVR) ──► sequence VAE trained ONLY on quiet windows
        ──► reconstruction error + KL anomaly score + latent vector μ  ──► GRU classifier ──► P(storm within next H h)
```

Compared on **identical rows and an identical chronological split** against `raw_gru`, `ae_gru` (plain autoencoder), `vae_gru_scores`
(ablation: scores only, no latent vector), `vae_score_logreg` and `threshold_rule` (Ey = -V·Bz rule, Platt-calibrated).

```bash
pip install -r requirements.txt          # (Colab already has everything this pipeline needs)
python -m solarstorm vae-smoke           # ~1 min, synthetic data, proves your install works
python -m solarstorm vae -c configs/vae_quick.yaml   # real OMNI 2005-2024, ~120 MB download, 1 seed
python -m solarstorm vae                             # real OMNI 2000-2024, 3 seeds
```
**Colab:** open `notebooks/solar_storm_vae_colab.ipynb`, choose a GPU runtime, *Run all* (it asks for the project zip once).

**Why OMNI hourly instead of the 1-s DSCOVR CDFs?** One ~5 MB text file per year contains IMF, plasma *and* Dst, so no CDF variable
names to get wrong and ~120 MB instead of ~20 GB. OMNI values are time-shifted to the bow shock, so lead times are measured from
bow-shock arrival, not from the spacecraft at L1. (The original DSCOVR→Wind→GBM pipeline below is unchanged.)

**How NaNs are kept out (and checked):** fill values and unphysical values → NaN once (`omni.py`); gaps ≤ 3 h linearly interpolated,
longer gaps never imputed; every model window must be fully finite, otherwise that row is dropped; scalers use train-only,
NaN-aware statistics with a floor on σ and ±10σ clipping; `assert_finite()` guards every network input; log-variance is clamped,
gradients clipped, and a non-finite batch loss is skipped (run stops with a clear message if >20 % are); undefined metrics are `null`
in `metrics.json`, never NaN. `metrics.json → nan_report` records what was missing/dropped.

**Evaluation design:** chronological train (2000-14) / validation (2015-18) / test (2019-24); VAE sees only train-period windows with
Dst > -30 nT from window start to the end of the forecast horizon, early-stopped on held-out quiet validation windows; decision threshold
chosen on validation (F2) and frozen; last H hours of train/val purged; GRU models trained with several seeds (mean ± std PR-AUC);
event-level recall and lead time; reliability/ECE; robustness to input noise and random hour dropouts (thresholds frozen).
The "VAE vs. quiet-window memorisation" gap (`vae_quiet_reconstruction_gap`) is reported.

| Output (`outputs_vae*/`) | Content |
|---|---|
| `metrics.json` | metrics for 6 models (val+test), event-level results, seed variation, robustness, NaN report |
| `events_test.csv`, `predictions_test.csv` | per-storm hit/lead time; hourly probabilities, Dst, anomaly scores |
| `vae_models.pt` | VAE + AE weights, scalers |
| `figures/01…12_*.png` | data overview & split · training curves · reconstructions · **latent space (PCA + t-SNE)** · latent-vs-physics & traversals · anomaly scores (incl. event-aligned) · storm case study · ROC/PR/calibration · metric bars · lead time · robustness · confusion matrices |

**Be honest in the write-up:** the VAE only counts as a contribution if it improves recall, lead time, calibration or robustness over
`raw_gru` and `threshold_rule` in `metrics.json`; check `seed_variation` before claiming differences. On the synthetic smoke data the
numbers mean nothing. I could not reach NASA servers from the development sandbox: the loader was verified against files written in the
OMNI2 55-column layout (fill values, glued fields, gaps, outliers) and has sanity checks that fail loudly if a real download looks wrong.

## Quick start

```bash
git clone <your-repo-url> && cd solar-storm-forecast
pip install -r requirements.txt        # GPU users: install the CUDA build of torch first
pip install -e .

python -m solarstorm smoke                              # 2-3 min, synthetic data, no downloads: checks your install
python -m solarstorm run-all --config configs/quick.yaml    # real data 2022-2024 (download + train + evaluate)
python -m solarstorm run-all --config configs/default.yaml  # real data 2016-2025, use a GPU
```

Stages can be run separately: `download`, `prepare`, `train-mappers`, `storm` (all take `--config`).
Downloads are cached in `data/raw`, so re-runs are cheap. DSCOVR files are 1-second CDFs (~7 MB/day); each is reduced to 5-minute averages immediately and the large file is deleted, so disk use stays small. Expect roughly 20 GB of *transfer* for the full 2016-2025 config (about 7 GB for quick).

**On GitHub:** push the repo. `ci.yml` runs unit tests + the synthetic smoke test on every push.
`run-pipeline.yml` (Actions tab → *Run workflow*) runs the real pipeline on a CPU runner with the quick
config and uploads metrics/plots as an artifact. For the full 2016-2025 run use Google Colab / a GPU box.

## Outputs (`outputs/` or `outputs_quick/`)

| File | Content |
|---|---|
| `mapper_metrics.json` | Model 1: RMSE/correlation vs. raw DSCOVR. Model 2: R², RMSE vs. train-mean baseline (val + test) |
| `storm_metrics.json` | Precision, recall, false-alarm rate (POFD), false-alarm ratio, TSS, ROC/PR-AUC, Brier — val + test, 4 feature sets; plus event-level recall and lead time, and a separate block for extreme storms |
| `events_test.csv` | One row per storm onset in the test period: min Dst, hit/miss, peak probability and lead time per model |
| `predictions_test.csv` | Hourly probabilities for the test period |
| `roc_pr_test.png`, `storm_timeline.png`, `velocity_estimate.png` | Plots (strongest test storm timeline, ROC/PR, V estimate vs. Wind) |
| `mappers.pt`, `features_5min.parquet` | Trained weights + scalers; mapped B and proton estimates |

## Evaluation design (what prevents optimistic numbers)

* **Chronological split only** (`configs/*.yaml → split`): train → validation → test, no shuffling.
  Default test period starts 2023-01-01 and includes the May 2024 storm (Dst ≈ −412 nT).
* **Decision threshold is picked on validation only** (F2 by default, which favours recall; `max_f1` and
  fixed-POFD policies are available) and then frozen for the test set.
* **Label purge:** labels look 6 h ahead, so the last 6 h of train/val are dropped to avoid label overlap with the next split.
* **Cross-fitting:** Model 3 is trained on *out-of-fold* outputs of Models 1-2 for the training period
  (blocked, chronological folds with a 1-day embargo). Otherwise it would see unrealistically good proton estimates in training and
  worse ones at test time.
* **Onset-only target:** rows where Dst is already ≤ threshold are not scored — the task is predicting a storm *before* it starts.
  (Set `onset_only: false` to include them; scores will look much better and mean much less.)
* **Ablation on identical rows:** `dst_only` (baseline), `dst_mapped_B`, `dst_proton_est` (the pipeline you asked for) and
  `dst_wind_true` (oracle using measured Wind plasma). If `dst_proton_est` does not beat `dst_mapped_B`, proton estimates
  from B alone are adding nothing, and the metrics will say so.
* **Metric definitions:** precision = TP/(TP+FP); recall = TP/(TP+FN); **false-alarm rate (POFD)** = FP/(FP+TN);
  false-alarm ratio = FP/(FP+TP) = 1 − precision. Storms are rare (~1% of hours), so POFD looks tiny even when most alarms are false;
  read it together with precision and the false-alarm ratio.

## Things to know before trusting results

1. **Live downloads are only partly verified.** The code was developed offline and verified end-to-end on synthetic data (CI does the same). The SPDF directory layout for DSCOVR (`dscovr/h0/mag/YYYY/`) was confirmed from the public listing, and the Wind downloads worked in a real Colab run. The CDF variable names (`B1GSE`, Wind SWE names) are from documentation, with fallbacks for Wind SWE names.
   NOAA's old DSCOVR NetCDF folder is being migrated to a cloud portal, which is why DSCOVR now comes from SPDF instead. If a loader fails it raises an error listing the variables that *are* in the file; adjust the
   candidate names in `data.py` (`_read_wind_swe`, `_read_wind_mfi`, `reduce_dscovr_cdf`). Check
   `data/processed/…` coverage printed by `prepare` before training.
2. **Proton parameters from B alone are only partly determined.** Expect decent skill for speed, weak for density and
   temperature. `mapper_metrics.json` reports R² against a train-mean baseline so you can see exactly how much.
3. **Wind is not always at L1 in a fixed position relative to DSCOVR.** If Wind is upstream or downstream the optimal
   time shift changes. `mapper.lookahead` (steps of DSCOVR data *after* the target time) lets Model 1 use that; with
   `lookahead > 0` the mapped value at time t is only available at t + lookahead × 5 min, so interpret lead times accordingly.
   Default is 0 (strictly causal).
4. **Carrington-like events cannot be validated.** DSCOVR data only covers 2016-present; the largest storm in that
   record (May 2024, Dst ≈ −412 nT) is roughly 2-4× weaker than estimates for 1859. The pipeline reports detection of
   every test storm ≤ −250 nT separately (`extreme_storms` in `storm_metrics.json`) but a handful of events gives very wide
   uncertainty. Tree models saturate rather than extrapolate beyond the training range, so treat any claim about
   Carrington-scale behaviour as untested. Consider adding pre-DSCOVR data (OMNI 1963+, ACE) for more extreme events.
5. Dst from OMNI is final through roughly 2022 and provisional after that; quick-look Dst may be revised.
6. No instrument quality flags are applied beyond fill-value/outlier masking — adding them is a sensible next step.

## Layout

```
configs/    default.yaml (2016-2025), quick.yaml (2022-2024), smoke.yaml (CI)
src/solarstorm/  download.py data.py windows.py models.py mappers.py storm.py plots.py synthetic.py __main__.py
                 omni.py vae.py vae_pipeline.py vae_plots.py   (VAE + GRU pipeline)
notebooks/  solar_storm_vae_colab.ipynb
tests/      unit tests    .github/workflows/  ci.yml, run_pipeline.yml
```

## Data credits

DSCOVR magnetometer (DSCOVR_H0_MAG, NOAA/NASA, A. Koval), Wind MFI/SWE and OMNI: NASA GSFC SPDF / CDAWeb. Dst: WDC for Geomagnetism, Kyoto, via OMNI.
Please follow each archive's citation guidance when publishing results.
