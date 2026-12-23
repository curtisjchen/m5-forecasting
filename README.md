# M5 Probabilistic Demand Forecasting & Inventory Decision Pipeline

An end-to-end probabilistic forecasting and periodic-review `(R, S)` inventory optimization pipeline built on the full **M5 Walmart dataset** (**30,490 SKU-store series**, **46.7M feature rows** across California, Texas, and Wisconsin).

Rather than stopping at point-forecast error metrics, this project translates calibrated **7-day cumulative lead-time quantile forecasts** (`P50`, `P80`, `P90`, `P95`) directly into SKU-level replenishment decisions using **Newsvendor critical-ratio optimization**, **Scaled Conformalized Quantile Regression (CQR)**, and an interactive **Streamlit decision simulator**.

## Why Probabilistic Replenishment Matters

In retail replenishment, stockout penalties (lost gross margin) typically outweigh weekly holding costs by **5x to 18x**. Stocking to an unbiased point forecast (`pred_mean`) or median (`P50`) covers roughly half of demand realizations, resulting in frequent stockouts and steep margin loss.

By forecasting the upper tail of 7-day cumulative demand and matching order-up-to levels to each category's economic critical ratio $CR = \frac{c_u}{c_u + c_o}$, the pipeline balances holding and stockout costs directly at the SKU-store level.

## Headline Results (Full 10-Store Lockbox — 30,490 SKUs)

Evaluated on an untouched 28-day lockbox (`2016-04-19` to `2016-05-16`, 4 non-overlapping weekly replenishment cycles with ending-inventory carryover). Dollar figures below reflect modeled category economics (`FOODS`: 25% margin / 5.0% weekly holding; `HOUSEHOLD`: 35% / 3.0%; `HOBBIES`: 45% / 2.5%) assuming lost-sales stockouts and non-perishable inventory carryover:

| Stocking Policy (`ALL_STORES`) | Volume Fill Rate | Cycle Service Level | Holding Cost ($) | Stockout Cost ($) | 4-Week Total Cost ($) | 4-Week Net Profit ($) | Cost vs. Classic ERP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`newsvendor` (Quantile ML)** | **95.98%** | **92.4%** | $91,153.28 | $40,909.94 | **$132,061.78** | **$1,047,583.19** | **-$19,685.53 (-13.0%)** |
| **`newsvendor_cqr` (Scaled CQR)** | 96.18% | 92.9% | $94,554.11 | $38,212.74 | $132,765.16 | $1,046,875.94 | -$18,982.15 (-12.5%) |
| **`pred_p90` (Fixed P90 Buffer)** | 96.74% | 93.3% | $98,586.18 | $38,342.82 | $136,929.22 | $1,042,717.75 | -$14,818.09 (-9.8%) |
| **`pred_p80` (Fixed P80 Buffer)** | 93.90% | 87.1% | $68,332.11 | $72,301.26 | $140,631.55 | $1,039,015.94 | -$11,115.76 (-7.3%) |
| **`pred_p95` (Fixed P95 Buffer)** | 98.06% | 96.4% | $128,199.05 | $22,542.74 | $150,740.56 | $1,028,901.88 | -$1,006.75 (-0.7%) |
| **`baseline_erp_normal` (Parametric ERP)** | 93.34% | 88.0% | $81,125.59 | $70,622.38 | $151,747.31 | $1,027,899.44 | *Baseline* |
| **`pred_mean` (LightGBM Tweedie)** | 85.26% | 69.4% | $31,978.77 | $180,038.97 | $212,014.70 | $967,632.38 | +$60,267.39 (+39.7%) |
| **`pred_p50` (LightGBM Median)** | 82.95% | 65.3% | $27,370.97 | $205,712.19 | $233,080.70 | $946,560.75 | +$81,333.39 (+53.6%) |
| **`baseline_snaive` (7-Day Naive)** | 81.64% | 62.9% | $33,484.09 | $231,445.27 | $264,928.38 | $914,723.00 | +$113,181.07 (+74.6%) |

* **10-for-10 Store Consistency:** `newsvendor` ranked **#1** and `newsvendor_cqr` ranked **#2** on lowest total inventory cost across every M5 store (`CA_1`–`CA_4`, `TX_1`–`TX_3`, `WI_1`–`WI_3`).
* **Cost & Service Lift vs. Classic ERP:** Under these modeled economics, replacing a parametric normal safety-stock rule ($\mu_{28}L + z_{CR}\sigma_{28}\sqrt{L}$) with learned quantile Newsvendor targets reduced 4-week total inventory cost by **$19,685.53 (-13.0%)** while lifting volume fill rate from **93.34% to 95.98%** and cycle service level (CSL) from **88.0% to 92.4%**.

### Scale-Free Forecasting & Calibration Benchmarks

Evaluated at the SKU-store level using trailing 28-day dollar revenue weights and active-history 7-day naive scaling denominators (**Dollar-Weighted RMSSE** and **Weighted Scaled Pinball Loss / WSPL**):

| Forecast / Quantile Grid | WRMSSE | WSPL | Lockbox WAPE | Bias | SKUs Scored |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM Tweedie (`p=1.1`)** | **0.7680** | — | **32.76%** | **-1.53%** | 30,490 |
| **28-Day Moving Average (ERP)** | 0.8158 | — | 35.25% | -2.60% | 30,490 |
| **Seasonal Naive (7-Day Lag)** | 0.9152 | — | 38.97% | -2.56% | 30,490 |
| **LightGBM Raw Quantiles (`P50`–`P95`)** | — | 0.3240 | — | — | 30,490 |
| **LightGBM Scaled CQR Quantiles (`P50`–`P95`)** | — | **0.3239** | — | — | 30,490 |

* **Conformal Tail Calibration:** Out-of-fold **Scaled CQR** lifted empirical lockbox coverage on `P90` from **88.7% $\rightarrow$ 89.5%** (nominal `90.0%`) and on `P95` from **93.9% $\rightarrow$ 94.7%** (nominal `95.0%`), trimming lockbox stockout costs by an additional **$2,697** relative to raw quantile Newsvendor.
* **State-Matched SNAP Lift:** In `WI_2`—where Wisconsin's SNAP schedule diverges from California and Texas—LightGBM lowered WRMSSE from **0.9210** (ERP) to **0.7998 (-13.2%)**, cutting 4-week store inventory cost by **18.9%**.

### Multi-Profile Scaling Progression

YAML profile inheritance (`extends`, `extra_feature_cols`, `exclude_feature_cols`) allows running 1-store, 1-state, and full 10-store experiments from a single codebase without configuration duplication:

| Config Profile | Scope | Series | Feature Rows | 28d WAPE | WRMSSE | WSPL (CQR) | 4-Wk Newsvendor Profit | 4-Wk Savings vs. ERP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `configs/base.yaml` | `CA_1` (Single Store) | 3,049 | 4.62M | 32.77% | — | — | $118,276.09 | -$2,253.99 (-13.4%) |
| `configs/ca_all.yaml` | `CA_1`–`CA_4` (California) | 12,196 | 18.49M | 31.90% | 0.7684 | 0.3357 | $470,465.88 | -$8,000.72 (-12.6%) |
| `configs/all_stores.yaml` | `CA`, `TX`, `WI` (All 10 Stores) | 30,490 | 46.70M | 32.47% | **0.7680** | **0.3239** | **$1,047,583.19** | **-$19,685.53 (-13.0%)** |

## Methodology & Engineering Design

1. **Direct 7-Day Lead-Time Target:** Models cumulative demand $Y_{i,t} = \sum_{k=0}^{6} y_{i, t+k}$ over the replenishment protection window directly in `Polars` lazy frames, avoiding multi-step error compounding and capturing lead-time variance cleanly.
2. **Temporal Purge & Rolling-Origin CV:** Uses 4 rolling 28-day validation folds spaced 90 days apart (`train_days: 365`), enforcing a strict **7-day purge gap** (`train_end <= val_start - 7 days`) so cumulative training targets do not overlap validation dates.
3. **Leak-Free Feature Registry:**
   * *Autoregressive History:* Daily sales lags (`1, 7, 14, 28`) and shifted rolling means/stds (`7, 28`, `shift=1`) computed strictly prior to forecast origin $t$.
   * *Known-Future Lead-Time Covariates:* Forward 7-day price averages/minimums, weekend counts, holiday/event counts, and state-matched SNAP benefit days (`is_snap_day`, `lt_snap_days`).
   * *State-Scoped Leave-One-Out (LOO) Cross-Store Signals:* Peer-store 7-day and 28-day demand averages (`item_peer_rmean_7_s1`, `item_peer_rmean_28_s1`) and relative store-vs-state pricing (`price_rel_state`), isolating local stockouts from regional demand shifts without self-overlap.
4. **Probabilistic LightGBM + Scaled CQR:** Trains a Tweedie point model (`variance_power=1.1`) alongside four pinball-loss quantile models (`0.50, 0.80, 0.90, 0.95`), applies row-wise monotonic sorting to resolve quantile crossings (`2.80%` of lockbox rows), and calibrates upper quantiles via out-of-fold spread-scaled conformal residuals.
5. **Periodic-Review `(R, S)` Carryover Simulator:** Simulates weekly replenishment across 9 policies, carrying unsold inventory forward between cycles and linearly interpolating order-up-to levels across the quantile grid at each SKU's critical ratio ($P83.3$ for `FOODS`, $P92.1$ for `HOUSEHOLD`, $P94.7$ for `HOBBIES`).

## Interactive Decision Dashboard

![M5 Probabilistic Inventory Dashboard](docs/assets/dashboard_overview.png)

The Streamlit application (`src/m5_forecasting/app/dashboard.py`) supports:
* **Dynamic Run Profile Switching:** Toggle live between `base`, `ca_all`, and `all_stores` artifacts.
* **Hierarchical Roll-Ups:** Drill down from `ALL_STORES` $\rightarrow$ `Store` $\rightarrow$ `Category` $\rightarrow$ `Department`.
* **Live What-If Economics Sliders:** Adjust category gross margin and weekly holding rates in real time to recompute critical ratios, re-run the `(R, S)` simulator in memory, and observe shifts along the Fill Rate vs. Holding Cost efficient frontier.
* **SKU Forecast Fan Inspector:** Inspect 28-day `P50`–`P95` demand bands against actual 7-day cumulative demand for top-volume SKUs.

## Repository Structure

```text
m5-forecasting/
├── configs/
│   ├── base.yaml                  # Single-store baseline profile (CA_1)
│   ├── ca_all.yaml                # 4-store California profile + LOO cross-store features
│   └── all_stores.yaml            # Full 10-store (CA, TX, WI) profile + state-matched SNAP
├── src/m5_forecasting/
│   ├── config.py                  # Recursive YAML inheritance & feature-list merging
│   ├── data/ingest.py             # Polars lazy melt, downcasting, calendar & price joins
│   ├── features/build.py          # Declarative feature registry & leak-free window ops
│   ├── models/train.py            # Purged CV, LightGBM Tweedie/Quantiles, Scaled CQR, MLflow
│   ├── evaluation/metrics.py      # Dollar-Weighted RMSSE & WSPL evaluation scorecard
│   ├── simulation/simulate.py     # Periodic-review (R, S) carryover simulator & roll-ups
│   └── app/dashboard.py           # Interactive Streamlit decision dashboard
└── tests/                         # Unit tests for config, features, CQR, metrics, simulator, UI
```

## Quickstart & Reproducibility

### 1. Environment & Data Setup
Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). Place the raw M5 Kaggle files (`calendar.csv`, `sell_prices.csv`, `sales_train_evaluation.csv`) inside `data/raw/`.

```powershell
uv sync
```

### 2. Run the Pipeline (Choose Any Profile)

```powershell
# Single-store fast run (CA_1 — 3,049 SKUs)
uv run python -m m5_forecasting.data.ingest --config configs/base.yaml
uv run python -m m5_forecasting.features.build --config configs/base.yaml
uv run python -m m5_forecasting.models.train --config configs/base.yaml
uv run python -m m5_forecasting.simulation.simulate --config configs/base.yaml
uv run python -m m5_forecasting.evaluation.metrics --config configs/base.yaml

# Full 10-store M5 benchmark (CA, TX, WI — 30,490 SKUs)
uv run python -m m5_forecasting.data.ingest --config configs/all_stores.yaml
uv run python -m m5_forecasting.features.build --config configs/all_stores.yaml
uv run python -m m5_forecasting.models.train --config configs/all_stores.yaml
uv run python -m m5_forecasting.simulation.simulate --config configs/all_stores.yaml
uv run python -m m5_forecasting.evaluation.metrics --config configs/all_stores.yaml
```

### 3. Launch the Dashboard & Run Checks

```powershell
uv run streamlit run src/m5_forecasting/app/dashboard.py
uv run pytest
uv run ruff check .
```

## Key Modeling Assumptions & Future Extensions

* **Synthetic Unit Economics:** M5 provides retail sell prices without wholesale cost or storage overhead; category gross margins and weekly holding rates are parameterized in YAML and exposed via interactive dashboard sliders for sensitivity testing.
* **Non-Perishable Carryover & Lost Sales:** Unsold units carry forward across weekly cycles without expiration shrinkage, and unfulfilled demand is treated as lost margin rather than backordered. Adding FIFO shelf-life decay on `FOODS` or cross-SKU substitution elasticity is a natural extension.