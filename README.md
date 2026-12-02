Here’s the full README:

```markdown
# solarstorm

End-to-end, reproducible pipelines for forecasting geomagnetic storm onset from L1 solar-wind data.

Two complementary approaches are included:

1. **VAE + GRU** (primary / self-contained) — uncertainty-aware anomaly detection with a sequence VAE trained only on quiet periods, followed by a GRU classifier. Runs on hourly OMNI2 data; no instrument-specific CDF handling required. Works on CPU or GPU and is Colab-ready.
2. **DSCOVR → Wind mapping** — residual LSTMs that map DSCOVR magnetometer observations to Wind-equivalent magnetic field and then to proton parameters, feeding a gradient-boosting storm model. More instrument-aware but heavier.

The results and figures shipped in this repository come from the VAE pipeline.

---

## VAE + GRU pipeline (recommended starting point)

```
hourly L1 solar wind (OMNI2) ──► sequence VAE (trained only on quiet windows)
        │
        ├── reconstruction error
        ├── KL divergence (anomaly score)
        └── latent mean μ
                │
                └──► GRU classifier ──► P(storm onset within next H hours)
```

The VAE is deliberately trained **only** on quiet intervals (Dst > −30 nT). Elevated reconstruction error + KL therefore act as an unsupervised anomaly signal. The latent vector and the anomaly scores are concatenated with the raw solar-wind features and fed to a small GRU that predicts the probability of a storm onset (Dst ≤ −50 nT by default) inside a short forecast horizon (default 6 h).

Baselines evaluated on the **same chronological rows and split**:

| Model | Description |
|-------|-------------|
| `raw_gru` | GRU on raw solar-wind features only |
| `ae_gru` | Same architecture but with a deterministic autoencoder instead of a VAE |
| `vae_gru` | Full model (latent μ + anomaly scores) |
| `vae_gru_scores` | Ablation: anomaly scores only (no latent vector) |
| `vae_score_logreg` | Logistic regression on the VAE anomaly scores |
| `threshold_rule` | Classical Ey = −V·Bz rule with Platt calibration |

### Quick start (VAE)

```bash
git clone <repo-url> && cd solar-storm-forecast-vae
pip install -r requirements.txt
pip install -e .

# Synthetic data, ~1 min — verifies the install
python -m solarstorm vae-smoke

# Real OMNI data, shorter window (recommended first real run)
python -m solarstorm vae -c configs/vae_quick.yaml

# Full 2000–2024 run, 3 random seeds
python -m solarstorm vae -c configs/vae.yaml
```

**Google Colab:** open `notebooks/solar_storm_vae_colab.ipynb`, select a GPU runtime, and *Run all*. The notebook downloads the project, installs dependencies, and executes the VAE pipeline.

### Example results (test set, 2019–2024)

Approximate performance from a representative run (see `results/metrics.json` for exact numbers):

| Model            | PR-AUC | ROC-AUC | TSS   | Recall |
|------------------|--------|---------|-------|--------|
| raw_gru          | 0.43   | 0.95    | 0.72  | 0.79   |
| vae_gru_scores   | 0.44   | 0.95    | 0.70  | 0.77   |
| vae_gru          | 0.39   | 0.94    | 0.69  | 0.76   |
| ae_gru           | 0.40   | 0.95    | 0.68  | 0.73   |
| threshold_rule   | 0.32   | 0.86    | 0.61  | 0.66   |

Event-level diagnostics, lead-time distributions, robustness to noise/dropout, and case studies of the May & October 2024 storms are in `results/figures/`.

---

## Original DSCOVR → Wind mapping pipeline

```
DSCOVR magnetometer ──► Model 1 (residual LSTM) ──► Wind-equivalent B
                                                      │
                                                      ▼
                                          Model 2 (LSTM) ──► proton n, V, T
                                                      │
                                                      ▼
                                   Dst (OMNI) + features ──► Model 3 (GBM)
                                                              P(storm within 6 h)
```

```bash
python -m solarstorm smoke                              # synthetic, fast install check
python -m solarstorm run-all -c configs/quick.yaml      # 2022–2024 real data
python -m solarstorm run-all -c configs/default.yaml    # 2016–2025 (GPU recommended)
```

Stages can be run individually: `download`, `prepare`, `train-mappers`, `storm`.

---

## Project layout

```
configs/                 YAML configs (default / quick / smoke + vae_* variants)
src/solarstorm/
  vae.py                 Sequence VAE
  vae_pipeline.py        End-to-end VAE + GRU training & evaluation
  vae_plots.py           Figure generation for the VAE pipeline
  omni.py                OMNI2 hourly loader
  mappers.py             DSCOVR→Wind residual LSTMs
  storm.py               Gradient-boosting storm model
  data.py / download.py  CDF download & 5-min preprocessing
  …
notebooks/
  solar_storm_vae_colab.ipynb
results/                 Metrics, predictions, and figures from a VAE run
tests/
.github/workflows/       CI (smoke) + optional full pipeline Action
```

---

## Configuration highlights (VAE)

| Key | Meaning | Typical value |
|-----|---------|---------------|
| `vae.window` | Hours of solar wind per VAE window | 24 |
| `vae.latent_dim` | Dimensionality of μ | 8 |
| `vae.quiet_dst` | VAE only sees windows with Dst above this | −30 nT |
| `clf.seq_len` | Hours of features fed to the GRU | 12 |
| `storm.horizon_hours` | Forecast horizon | 6 |
| `storm.dst_threshold` | Storm definition | −50 nT |
| `storm.threshold_policy` | How the decision threshold is chosen on validation | `fbeta` (β=2) |

See `configs/vae.yaml` and `configs/vae_quick.yaml` for full options.

---

## Outputs

After a VAE run the following appear under the configured `output_dir` (or in the shipped `results/`):

| Artifact | Content |
|----------|---------|
| `metrics.json` | Per-model PR/ROC-AUC, TSS, precision/recall, Brier, event-level recall & lead time, seed variation, robustness |
| `events_test.csv` | One row per storm onset in the test period |
| `predictions_test.csv` | Hourly probabilities |
| `vae_models.pt` | Trained VAE + classifier weights |
| `figures/` | Data overview, training curves, reconstructions, latent space, anomaly scores, case studies, ROC/PR, metrics comparison, lead-time, robustness |

---

## Design notes & limitations

- **Chronological split only.** No random shuffling across the train/val/test boundaries.
- **Quiet-only VAE training.** The model never sees storm-time windows during reconstruction learning; this is intentional so that reconstruction error becomes a useful anomaly score.
- **Carrington-scale events cannot be validated.** The largest storm in the modern record (May 2024, Dst ≈ −412 nT) is still several times weaker than 1859 estimates. Extreme-storm metrics are reported separately but have wide uncertainty.
- **OMNI Dst is final only through ~2022**; later values are provisional.
- Instrument quality flags beyond fill-value / outlier masking are not yet applied.

---

## Data credits

OMNI2 (ACE / Wind / DSCOVR at L1) and Dst from NASA GSFC SPDF / CDAWeb and the World Data Center for Geomagnetism, Kyoto.  
DSCOVR magnetometer (DSCOVR_H0_MAG) and Wind MFI/SWE used by the mapping pipeline are also obtained via SPDF.

Please follow each archive’s citation guidance when publishing results.

---

## License / citation

If you use this code, please cite the repository and the original data providers.
```
