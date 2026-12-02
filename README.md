##Variational Autoencoders for Magnetospheric Physics

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Colab Ready](https://colab.research.google.com/assets/colab-badge.svg)](notebooks/solar_storm_vae_colab.ipynb)

**End-to-end, reproducible pipelines for forecasting geomagnetic storm onset from L1 solar-wind data.**

This repository provides two complementary approaches:
1. **VAE + GRU** *(Primary, self-contained)*: Uncertainty-aware anomaly detection. A sequence VAE is trained *only* on quiet solar wind, and its reconstruction error, KL divergence, and latent code feed a GRU classifier. 
2. **DSCOVR → Wind Mapping**: Instrument-aware residual LSTMs mapping DSCOVR magnetometer data to Wind-equivalent parameters, feeding a Gradient-Boosting storm model.

> 💡 **Note:** All results and figures shipped in this repository come from the **VAE pipeline**.

---

## 🚀 Quick Start (VAE Pipeline)

Get up and running in under a minute using synthetic data to verify your installation, or jump straight to real OMNI2 data.

```bash
# 1. Clone and install
git clone <repo-url> && cd solar-storm-forecast-vae
pip install -r requirements.txt
pip install -e .

# 2. Verify installation (runs on synthetic data, ~1 min)
python -m solarstorm vae-smoke

# 3. Run on real OMNI data (shorter window, recommended first run)
python -m solarstorm vae -c configs/vae_quick.yaml

# 4. Full 2000–2024 run with 3 random seeds
python -m solarstorm vae -c configs/vae.yaml
```

**☁️ Google Colab:** Open [`notebooks/solar_storm_vae_colab.ipynb`](notebooks/solar_storm_vae_colab.ipynb), select a GPU runtime, and click *Run all*. The notebook handles the entire setup and execution automatically.

---

## 🏗️ Architecture: VAE + GRU

The VAE is deliberately trained **only** on quiet intervals (`Dst > −30 nT`). Elevated reconstruction error and KL divergence act as an unsupervised anomaly signal. The latent vector and anomaly scores are concatenated with raw solar-wind features and fed to a GRU that predicts the probability of a storm onset (`Dst ≤ −50 nT` by default) within a 6-hour horizon.

```text
hourly L1 solar wind (OMNI2) ──► sequence VAE (trained only on quiet windows)
        │
        ├── reconstruction error
        ├── KL divergence (anomaly score)
        └── latent mean μ
                │
                └──► GRU classifier ──► P(storm onset within next H hours)
```

### Baselines
All baselines are evaluated on the **same chronological rows and split**:

| Model | Description |
| :--- | :--- |
| `raw_gru` | GRU on raw solar-wind features only |
| `ae_gru` | Same architecture but with a deterministic autoencoder instead of a VAE |
| `vae_gru` | Full model (latent μ + anomaly scores) |
| `vae_gru_scores` | Ablation: anomaly scores only (no latent vector) |
| `vae_score_logreg` | Logistic regression on the VAE anomaly scores |
| `threshold_rule` | Classical E<sub>y</sub> = −V·B<sub>z</sub> rule with Platt calibration |

### Example Results (Test set, 2019–2024)
*Approximate performance from a representative run. See `results/metrics.json` for exact numbers.*

| Model | PR-AUC | ROC-AUC | TSS | Recall |
| :--- | :--- | :--- | :--- | :--- |
| `raw_gru` | 0.43 | 0.95 | 0.72 | 0.79 |
| `vae_gru_scores` | 0.44 | 0.95 | 0.70 | 0.77 |
| `vae_gru` | 0.39 | 0.94 | 0.69 | 0.76 |
| `ae_gru` | 0.40 | 0.95 | 0.68 | 0.73 |
| `threshold_rule` | 0.32 | 0.86 | 0.61 | 0.66 |

*Event-level diagnostics, lead-time distributions, robustness to noise/dropout, and case studies of the May & October 2024 storms are in `results/figures/`.*

---

## 🔄 Architecture: DSCOVR → Wind Mapping

A more instrument-aware pipeline that maps DSCOVR observations to Wind-equivalent data before feeding a storm model.

```text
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
*Stages can be run individually: `download`, `prepare`, `train-mappers`, `storm`.*

---

## ⚙️ Configuration Highlights (VAE)

See `configs/vae.yaml` and `configs/vae_quick.yaml` for the full list of options.

| Key | Meaning | Typical value |
| :--- | :--- | :--- |
| `vae.window` | Hours of solar wind per VAE window | 24 |
| `vae.latent_dim` | Dimensionality of μ | 8 |
| `vae.quiet_dst` | VAE only sees windows with Dst above this | −30 nT |
| `clf.seq_len` | Hours of features fed to the GRU | 12 |
| `storm.horizon_hours` | Forecast horizon | 6 |
| `storm.dst_threshold` | Storm definition | −50 nT |
| `storm.threshold_policy` | How the decision threshold is chosen on validation | `fbeta` (β=2) |

---

## 📁 Project Layout

<details>
<summary>Click to expand the directory tree</summary>

```text
configs/                 YAML configs (default / quick / smoke + vae_* variants)
src/solarstorm/
  vae.py                 Sequence VAE
  vae_pipeline.py        End-to-end VAE + GRU training & evaluation
  vae_plots.py           Figure generation for the VAE pipeline
  omni.py                OMNI2 hourly loader
  mappers.py             DSCOVR→Wind residual LSTMs
  storm.py               Gradient-boosting storm model
  data.py / download.py  CDF download & 5-min preprocessing
notebooks/
  solar_storm_vae_colab.ipynb
results/                 Metrics, predictions, and figures from a VAE run
tests/
.github/workflows/       CI (smoke) + optional full pipeline Action
```
</details>

---

## 📊 Outputs

After a VAE run, the following artifacts appear under the configured `output_dir` (or in the shipped `results/` folder):

| Artifact | Content |
| :--- | :--- |
| `metrics.json` | Per-model PR/ROC-AUC, TSS, precision/recall, Brier, event-level recall & lead time, seed variation, robustness |
| `events_test.csv` | One row per storm onset in the test period |
| `predictions_test.csv` | Hourly probabilities |
| `vae_models.pt` | Trained VAE + classifier weights |
| `figures/` | Data overview, training curves, reconstructions, latent space, anomaly scores, case studies, ROC/PR, metrics comparison, lead-time, robustness |

---

## ⚠️ Design Notes & Limitations

*   **Chronological split only.** No random shuffling across the train/val/test boundaries.
*   **Quiet-only VAE training.** The model never sees storm-time windows during reconstruction learning; this is intentional so that reconstruction error becomes a useful anomaly score.
*   **Carrington-scale events cannot be validated.** The largest storm in the modern record (May 2024, Dst ≈ −412 nT) is still several times weaker than 1859 estimates. Extreme-storm metrics are reported separately but have wide uncertainty.
*   **OMNI Dst is final only through ~2022**; later values are provisional.
*   **Instrument quality flags** beyond fill-value / outlier masking are not yet applied.

---

## 📜 Data Credits & Citation

**Data Credits:**
OMNI2 (ACE / Wind / DSCOVR at L1) and Dst from NASA GSFC SPDF / CDAWeb and the World Data Center for Geomagnetism, Kyoto. DSCOVR magnetometer (DSCOVR_H0_MAG) and Wind MFI/SWE used by the mapping pipeline are also obtained via SPDF. *Please follow each archive's citation guidance when publishing results.*


---

