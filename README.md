# Market Regime Detection and Regime-Aware Hyperparameter Optimization for Adaptive Financial Forecasting

[![Status](https://img.shields.io/badge/Status-Modules%201--3%20Implemented-brightgreen.svg)]()
[![Domain](https://img.shields.io/badge/Domain-Quantitative%20Finance%20%7C%20Adaptive%20ML-green.svg)]()

## Overview

Financial markets shift across distinct statistical regimes (**Low Volatility**, **High Volatility**, **Directional Trending**), creating concept drift that degrades static machine learning pipelines. This project implements a closed-loop **3-module adaptive XGBoost forecasting framework** on NIFTY 50, India VIX, and individual NIFTY 50 equities (`09-01-2017` to `10-12-2026`, chronological 70/15/15 split):

```text
                       ┌─────────────────────────────────────────────┐
                       │   Periodic Retraining & Drift Monitor Loop  │
                       │        (retrain_every=63d / ratio>1.2x)     │
                       ▼                                             │
┌─────────────────────────┐    ┌─────────────────────────┐    ┌─────────────────────────┐
│ Module 1: Detector      │───▶│ Module 2: Optimizer     │───▶│ Module 3: Predictor     │
│ GMM (K=3, full, hyst-2) │    │ Optuna TPE (XGBoost)    │    │ Adaptive XGBoost Suite  │
└─────────────────────────┘    └─────────────────────────┘    └─────────────────────────┘
```

### Core Modules

1. **Module 1 — Market Regime Detector (`src/detector/`):**
   - Full-covariance Gaussian Mixture Model (`gmm_k3_full_logvol_yj_pruned5_hyst2`, `K=3`, `n_init=30`, `mean_seed_ari=1.0`) trained on 5 standardized features (`log` on `nifty_volatility_20d`, Yeo-Johnson on `nifty_log_return`, `nifty_momentum_20d`, `nifty_volume_change`, `vix_percentage_change`).
   - Causal hysteresis smoothing (`confirm_days=2`, `ema_alpha=0.2`) raises average regime duration from 4.0–7.3 days to 14.2–24.2 days and cuts 1-day spikes to 0% (train/test) and 3.85% (val).
   - Emits regime labels and soft posterior probabilities (`prob_regime_0..2`) to `data/processed/detector/Market_Regime_Output.csv`.

2. **Module 2 — Regime-Aware Hyperparameter Optimizer (`src/optimizer/`):**
   - Produces finalized **XGBoost** hyperparameter JSON configs for both prediction tasks across the 3 market regimes (`low_volatility`, `high_volatility`, `trending`) plus a pooled `global` baseline (`src/optimizer/outputs/<task>/*_config.json`).
   - Uses **train-only weighted z-score target standardization**, **soft GMM posterior sample weighting** (`weight_floor=0.15`), and **purged 3-fold expanding date-grouped walk-forward CV** inside `train` (`val` and `test` remain untouched during Optuna TPE search).
   - **Volatility task:** Predicts next-day Parkinson OHLC range volatility via scale-invariant log-ratio `ln((σ_{t+1} + 1e-6) / (stock_volatility_20d + 1e-6))` (strictly positive predictions, `reg:squarederror`).
   - **Stock returns task:** Predicts next-day market-excess stock log return `ln(C_{t+1}/C_t) - ln(NIFTY_{t+1}/NIFTY_t)` with train-only 1%/99% winsorization and `reg:pseudohubererror`.

3. **Module 3 — Adaptive XGBoost Predictor (`src/predictor/`):**
   - Consumes Module 2's saved Optuna TPE configs to fit, persist (`predictor_bundle.joblib`), and benchmark four XGBoost strategies: `xgb_global`, `xgb_global_with_posteriors`, `xgb_regime_hard_switched`, and `xgb_regime_posterior_blend` (smooth probability-weighted ensemble), alongside classical reference baselines (`HAR-RV`, `persistence_20d`, `Ridge`, `zero_return`).
   - Includes regime-transition evaluation (`±2` trading days around regime switches), quarterly expanding-window periodic retraining (`periodic_retraining.py`), and a closed-loop error drift monitor (`src/pipeline/run_framework.py`).

---

## Key Verified Results

### 1. Untouched Test Set (`18,400` rows, `368` trading days)

#### Volatility (`target_next_day_parkinson_vol`)

| Model | Test RMSE | vs `xgb_global` | Test R² | Test QLIKE ↓ | Daily IC (NW *t*-stat) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `persistence_20d` | 0.022953 | -295.57% | -12.1699 | 0.4988 | +0.2470 |
| `har_rv_linear` | 0.006206 | -6.95% | +0.0373 | 0.5235 | +0.2821 |
| `xgb_global` | **0.005802** | 0.00% | **+0.1583** | 0.4029 | +0.3433 (`t=+30.86***`) |
| `xgb_global_with_posteriors` | 0.005807 | -0.08% | +0.1570 | 0.3984 | +0.3443 (`t=+30.96***`) |
| `xgb_regime_hard_switched` | 0.005818 | -0.27% | +0.1539 | 0.4004 | **+0.3457** (`t=+29.98***`) |
| `xgb_regime_posterior_blend` | 0.005815 | -0.22% | +0.1546 | **0.3974** | +0.3448 (`t=+30.03***`) |

- Panel Diebold–Mariano test (Newey-West lag 5): `xgb_global` vs `har_rv_linear` `DM = -9.040 (p < 0.0001***)`; `xgb_regime_posterior_blend` vs `har_rv_linear` `DM = -8.128 (p < 0.0001***)`. Pairwise MSE differences among XGBoost variants are not statistically significant (`p = 0.35–0.58`), while regime-aware variants achieve lower **QLIKE** (`0.3974` vs `0.4029`) and higher **rank IC**.

#### Stock Returns (`target_next_day_excess_log_return`, `368/368` active IC dates)

| Model | Test RMSE | Test R² | Test DA | Daily IC (NW *t*-stat, *p*-value) |
| :--- | ---: | ---: | ---: | ---: |
| `zero_return` | 0.020889 | -0.0001 | 0.00% | — |
| `ridge_linear` | 0.020894 | -0.0006 | 49.93% | +0.0017 |
| `xgb_global` | **0.020888** | -0.0000 | 51.48% | +0.0377 (`t=+3.37`, `p=0.0007***`) |
| `xgb_global_with_posteriors` | 0.020888 | -0.0000 | **51.81%** | **+0.0378** |
| `xgb_regime_hard_switched` | 0.020888 | -0.0001 | 51.10% | +0.0355 (`t=+3.00`, `p=0.0027**`) |
| `xgb_regime_posterior_blend` | 0.020888 | -0.0001 | 51.17% | +0.0322 (`t=+2.78`, `p=0.0055**`) |

- On `val` (`366` days), `xgb_regime_hard_switched` (`IC = +0.0163`, `R² = +0.0002`) and `xgb_regime_posterior_blend` (`IC = +0.0136`, `R² = +0.0001`) both outperformed `xgb_global` (`IC = +0.0047`, `R² = -0.0000`).

### 2. Quarterly Periodic Walk-Forward Retraining (`val + test`, `734` OOS days, `12` refits)

| Task | Model | RMSE | vs Static Global | R² | Daily IC (`n=734`) | QLIKE / DA | Fit Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Volatility | `static_xgb_global` | 0.006902 | 0.00% | +0.1856 | +0.3903 | QLIKE 0.4376 | 7.1s |
| Volatility | `periodic_xgb_global` | **0.006887** | **+0.22%** | **+0.1892** | +0.3934 | **QLIKE 0.4357** | 193.5s |
| Volatility | `periodic_xgb_regime_posterior_blend` | 0.006916 | -0.21% | +0.1822 | **+0.3951** | QLIKE 0.4372 | 193.5s |
| Returns | `static_xgb_global` | 0.028747 | 0.00% | -0.0000 | +0.0212 | **DA 51.53%** | 4.2s |
| Returns | `periodic_xgb_regime_hard` | **0.028745** | **+0.01%** | **+0.0002** | **+0.0259** | DA 50.66% | 56.8s |
| Returns | `periodic_xgb_regime_posterior_blend` | 0.028746 | +0.01% | +0.0001 | +0.0227 | DA 50.81% | 56.8s |

---

## Repository Structure

```text
├── data/
│   ├── raw/                        # Raw NIFTY 50, India VIX, and individual stock CSVs
│   └── processed/
│       ├── cleaned/                # Cleaned OHLCV datasets
│       ├── feature_engineered/     # Technical indicators & regime-joined stock features
│       ├── detector/               # Trained GMM model, regime outputs & metadata JSON
│       └── optimizer/              # Purged volatility & stock_returns forecasting datasets
├── src/
│   ├── detector/                   # Module 1: GMM detector & feature engineering
│   ├── optimizer/                  # Module 2: Optuna TPE XGBoost optimizer & saved JSON configs
│   ├── predictor/                  # Module 3: XGBoost predictor, baselines, periodic retraining & outputs
│   └── pipeline/                   # Data loading/cleaning & end-to-end closed-loop runner
├── experiments/                    # Model selection, returns SNR ablation & DM significance tests
├── notebooks/                      # GMM EDA and regime visualization notebook
├── docs/                           # Proposal, architecture diagrams, and references
├── main.py                         # Raw data cleaning CLI
└── requirements.txt
```

---

## Usage

```bash
# Clean raw datasets
python main.py

# Module 2: Optimize XGBoost hyperparameters for both tasks across regimes
python -m src.optimizer.tpe_optimizer

# Module 3: Train, persist, benchmark, and evaluate periodic retraining
python -m src.predictor.adaptive_predictor
python -m src.predictor.periodic_retraining

# End-to-end closed-loop pipeline (Detector -> Optimizer -> Predictor -> Drift Monitor)
python -m src.pipeline.run_framework
python -m src.pipeline.run_framework --skip-detector --skip-optimizer

# Statistical significance (Newey-West panel Diebold-Mariano tests)
python -m experiments.statistical_significance
```
