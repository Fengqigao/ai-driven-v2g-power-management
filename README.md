# AI-Driven V2G Power Management

**15-minute load forecasting and predictive electric-vehicle power compensation**

This Python research project combines neural power-demand forecasting with vehicle-to-grid (V2G) control for building-level microgrids. Its purpose is to coordinate active and reactive power support from an EV fleet while accounting for vehicle availability, battery energy and converter power limits.

The project includes four neural forecasting architectures, a common Kalman filter, four EV operating scenarios, and selected results from the Python experiments.

## Architecture

```mermaid
flowchart TD
    A[Building active and reactive load history] --> B[Neural one-step forecasting]
    B --> C[Kalman filter]
    C -->|Predictive power reference| D[V2G resource allocation]
    E[Vehicle availability, battery SOC and charger limits] --> D
    D --> F[EV charge, discharge and reactive support]
    F --> G[Net building power and power factor]
```

## Core algorithms

### Neural load forecasting

Four architectures predict active power (P, kW) and reactive power (Q, kVAr) one quarter-hour ahead. They use the current load, historical daily average, time of day and school-day indicator. Lagged models also incorporate measured load history.

| Model | Architecture and training |
| --- | --- |
| FFNN-LM | 20-neuron feedforward network, Levenberg–Marquardt updates using analytic derivatives |
| FFNN-BR | Feedforward network with adaptive Bayesian evidence regularization |
| Lag-FFNN-BR | Bayesian-regularized network with additional daily and weekly load history |
| NARX | Two delayed input/output histories with 10- and 5-neuron hidden layers, open-loop one-step LM training |

The models share chronological training, validation and evaluation partitions. Input and target normalization and historical averages are fitted using training data. A common four-state Kalman filter refines the estimated forecast channels. Both raw and filtered predictions are evaluated so that smoothing benefits and lag effects can be compared directly.

### V2G control

The controller operates over 96 quarter-hour intervals, representing a 24-vehicle fleet of trucks, vans, SUVs and regular vehicles. It models daytime/nighttime availability, returning vehicle energy, SOC bounds, charge/discharge limits and reactive power headroom under the charger apparent-power constraint. A bounded equal-rate allocator distributes active and reactive power requests across available vehicles while maintaining energy-consistent updates.

Four operating conditions are supported: active-power peaks, reactive-power compensation, low power factor and limited EV availability. The controller can use the preceding measurement as its reference or receive aligned held-out forecasts for predictive operation.

## Selected Python experiment results

### 1. Forecasting performance

All four models were evaluated on a common annual series of 35,040 quarter-hour records, using a chronological 70/10/20 split, 7,008 held-out evaluation records, seed 2026 and at most 100 training iterations. The following results were produced by the Python implementation.

![Four model RMSE comparison](figures/forecast_rmse_comparison.png)

| Model | Raw P RMSE (kW) | Filtered P RMSE (kW) | Raw Q RMSE (kVAr) | Filtered Q RMSE (kVAr) |
| --- | ---: | ---: | ---: | ---: |
| FFNN-LM | 15.55 | 15.91 | 3.78 | 3.75 |
| FFNN-BR | 15.44 | 15.77 | 3.80 | 3.77 |
| Lag-FFNN-BR | 15.50 | 16.08 | 3.69 | 3.76 |
| NARX | 15.45 | 16.01 | 3.68 | 3.73 |

In this run, filter smoothing slightly increases active-power RMSE for all four models. Reactive-power performance varies by model; the raw NARX forecast achieves the lowest Q RMSE.

![NARX active power forecast and held-out error](figures/narx_active_power.png)

![NARX reactive power forecast and held-out error](figures/narx_reactive_power.png)

[Forecast metrics](selected_results/forecast_comparison.csv) · [Training summary](selected_results/training_comparison.csv) · [Run configuration](selected_results/run_manifest.json)

### 2. EV scheduling and power compensation

The following results use the four included representative operating-day profiles and the preceding-measurement controller reference. All four simulations completed 96 intervals.

![Active power peak case](figures/active_power_operation.png)

In the active-power case, the observed peak grid demand decreased from 961.49 kW to 874.23 kW.

![Power factor correction case](figures/power_factor_operation.png)

| Scenario | Mean power factor before | Mean power factor after |
| --- | ---: | ---: |
| Active power peak | 0.9769 | 0.9783 |
| Reactive power compensation | 0.9701 | 0.9725 |
| Low power factor | 0.9483 | 0.9651 |
| Limited EV availability | 0.9743 | 0.9756 |

[Controller results summary](selected_results/v2g_summary.csv)

## Example datasets

The repository includes four processed 24-hour building-load profiles (96 records each), plus a synthetic 42-day training workbook (4,032 quarter-hour records) for reproducing the entire comparative forecasting workflow locally.

| File | Purpose |
| --- | --- |
| `data/PEV_9_21.xlsx` | Active-power demand case |
| `data/PEV_7_19.xlsx` | Reactive-power demand case |
| `data/PEV_12_25.xlsx` | Power-factor correction case |
| `data/PEV_4_8.xlsx` | Limited-vehicle-availability case |
| `data/synthetic_training.xlsx` | Synthetic multi-week forecasts and training demonstration |

The synthetic example contains generated daily and weekly patterns, variability and noise. It is separate from the annual source data used for the selected forecast figures. Full annual building records and individual vehicle logs remain external. See [data documentation](data/README.md) for expected input columns and scope.

## Installation

Python 3.12 is recommended. Install NumPy, pandas, openpyxl, scikit-learn and Matplotlib in a virtual environment.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

## Running the project

Run commands from the repository root.

### Compare the four forecasting models

Use the included synthetic multi-week dataset to run all four methods:

```bash
python compare_forecasters.py --input data/synthetic_training.xlsx --iterations 100 --out-dir results/forecast_comparison
```

For an independent annual run, replace the input with a local building-load workbook containing timestamp, active and reactive power columns. The available forecasting metrics include RMSE, MAE, MAPE, SMAPE, correlation, R² and absolute-error statistics. Generated output includes one prediction CSV and two plots per model, a combined RMSE chart, a training summary and the experiment manifest.

### Run all V2G scheduling cases

```bash
python run_experiments.py --scenario all
```

Select `active_power`, `reactive_power`, `power_factor` or `limited_ev` to run an individual case. Results include a quarter-hour time series CSV, a power/energy plot, and a summary of demand and power factor.

### Use predictive EV scheduling

The standalone forecasting utility supports short illustrative NARX-style or regularized FFNN prediction using an operating-day workbook. This utility uses L-BFGS training; the four-model comparison entry point above uses the explicit LM and Bayesian-evidence implementations.

```bash
python load_forecaster.py --input data/PEV_9_21.xlsx --model narx --out-dir results/day_forecast
python run_experiments.py --scenario active_power --forecast results/day_forecast/forecast.csv --out-dir results/predictive_demo
```

The controller uses aligned held-out forecasts where available, and the preceding measurement during warm-up and training intervals. Running all four operating cases without a forecast and the predictive demonstration are separate experiments.

## Repository layout

```text
ai-driven-v2g-power-management/
├── compare_forecasters.py       # Four-model training and evaluation
├── load_forecaster.py           # Forecasting, filtering and plotting utilities
├── v2g_controller.py            # EV fleet allocation and simulation
├── run_experiments.py           # V2G case orchestration
├── requirements.txt
├── data/                        # Representative inputs and synthetic training data
├── figures/                     # Selected Python experimental plots
├── selected_results/            # Archived model and controller summaries
└── results/                     # Generated locally, ignored by Git
```

The implementation is intended for research simulation and algorithm evaluation. The published plots and metrics describe the recorded Python experiment settings; new runs on the synthetic dataset will yield different numerical results.
