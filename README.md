# ENSO and Eastern Sierra Precipitation Research Project Using Neural Networks

This project is intended to answer the question of the extent of the correlation between precipitation across a month in the Eastern Sierra Nevada and readings in the El Niño 3.4 region, a region that straddles the equator in the Central Pacific which often acts as a thermometer for researchers around the world. These readings are referred to as the Oceanic Niño Index (ONI).

This project extracts an 11x11 window of PRISM 4 km daily precipitation measurements around Buttermilks, CA, across the temporal window of 1981-2025 and joins it with the adjacent readings of the National Oceanic and Atmospheric Administration for ONI. The project compares three neural architectures (MLP, GRU, 2D CNN) with and without these ONI against a per-calendar-month climatology baseline.

## Main Findings

The models across all subsets proved to be unable to reliably beat the baseline climatology, and ONI showed no detectable relationship with monthly precipitation anomalies, with Spearman correlation between .01 and .04 at ONI lag relationships of 0–6 months, and every 95% interval includes zero.

**Authors:** Morgan De Vera  
**Course:** CS 4210, Machine Learning and Applications with Professor Hao Ji  
**Date:** 12/6/26

## Repository Contents

| File | Purpose |
|---|---|
| `PrecipitationModel.ipynb` | Configuration, ONI download, Initial PRISM download, exploratory checks, combining datasets |
| `download_prism.py` | Resumable, rate-limited download and extraction of the PRISM window, intended to run in the background after testing confirms data efficacy |
| `ensoPredictionModels.ipynb` | Builds monthly samples, runs MLP/GRU/CNN architecture, writes tables and figures, verifies data correlation initially to weigh against models |

## Pipeline Overview

### ONI - PrecipitationModel.ipynb

Scrape NOAA’s ONI V6 table, convert seasonal labels (DJF, JFM, . .) to their center months, build a continuous monthly series with lagged versions, save CSVs.

### PRISM - download_prism.py

Download one daily grid at a time, extract the 11 × 11 window around the center point, save it as `ppt_YYYYMMDD.npy`, and delete the downloaded ZIP.

### Models - ensoPredictionModels.ipynb

For each month *t*, use its daily grids (31 × 11 × 11, short months zero-padded) plus ONI and calendar features to predict month *t+1*'s total precipitation grid. Models learn the residual from a training-only climatology, so predicting zero reproduces the baseline.

### ONI variants

| Variant | Features |
|---|---|
| `none` | Calendar features only |
| `lag1` | ONI at m-1 |
| `current` | ONI at m (overlaps with month t+1) |

## Evaluation

Chronological splits are targeted by year. The training window grows (first 10, 15, 20, 25, 30 years from 1981); validation is 2011-2017, test is 2018-2025. Metrics are RMSE and MAE (mm), skill versus climatology (1 − MSE_model / MSE_baseline), and ONI gain (RMSE without ONI − RMSE with ONI). Each configuration runs with 3 seeds.

## Requirements

- Python 3.13
- Packages: numpy, pandas, torch, matplotlib, tqdm, requests, rasterio, xarray, netCDF4, scipy, lxml (for pandas.read_html), jupyter

`pip install numpy pandas torch matplotlib tqdm requests rasterio xarray netCDF4 scipy lxml jupyter`

A GPU is optional; the scripts use CUDA if available and otherwise run on CPU.

## Setup

### Set the project folder

Edit PROJECT_DIR near the top of download_prism.py (and ensoPredictionModels.ipynb, which also reads a PROJECT_DIR environment variable) so all files point to the same folder. The scripts build every path from it, and an inconsistent value makes them look in an empty folder and re-download everything. In the notebook, replace Path.cwd() with the same path.

### Check the site settings

(LOCATION_NAME, CENTER_LAT, CENTER_LON, GRID_SIZE, START_DATE, END_DATE). Defaults: Buttermilks, 37.327655, −118.575566, 11, 1981-01-01, 2025-12-31.

## Running

Run in this particular order. . .

### ONI Processing

Run the PrecipitationModel.ipynb notebook's configuration and ONI cells. This creates data/processed/oni/noaa_oni_monthly_full.csv (and a 1981–2025 slice), which enso_models.py reads.

### PRISM download

From a terminal, using the same Python environment as the notebook:

`python download_prism.py`

WINTER_ONLY = True (default) fetches Dec–Feb days first, in shuffled-winter order, which is quick but yields only a few consecutive-month pairs. For the full experiment set, set WINTER_ONLY = False and run again; finished days are skipped.

The full record is 16,436 requests (one grid per request). At the default 1.5 s minimum between requests, expect roughly 7–10 hours or more, depending on server response time. The script is safe to stop (Ctrl+C) and restart. Writes are atomic, so an interruption does not leave a half-written file. It stops after 5 consecutive failures or if free disk space falls below MIN_FREE_GB. Please keep the request rate polite and follow the PRISM Climate Group's data use terms.

### Models

Run the ensoPredictionModels.ipynb notebook’s configuration cells first, and make sure each cell is producing valid results. For a quick test, set N_SEEDS = 1, TRAIN_WINDOWS = [30], and MAX_EPOCHS = 30. The script prints sample counts for each split before training, so you can see whether the downloaded data covers the validation and test years. Key settings in ensoPredictionModels.ipynb: FIRST_YEAR, VAL_YEARS, TEST_YEARS, TRAIN_WINDOWS, MODELS, ONI_MODES, N_SEEDS, MAX_EPOCHS, PATIENCE, BATCH_SIZE, LR, WEIGHT_DECAY. The script overwrites its output folder, so copy model_results before rerunning if you want to keep a previous run.

## Data Layout

```text
data/
├── raw/prism/daily/                    # temporary ZIPs (deleted after extraction)
└── processed/
    ├── buttermilks_11x11/
    │   ├── ppt_YYYYMMDD.npy            # one 11 x 11 grid per day (mm)
    │   ├── grid_coordinates.npz        # latitude and longitude of each cell
    │   └── prism_daily_precip.nc       # combined dataset (from the notebook)
    ├── oni/
    │   ├── noaa_oni_monthly_full.csv
    │   └── noaa_oni_monthly_1981_2025.csv
    └── model_results/
        ├── all_runs.csv                # every run: model, ONI mode, window, seed, metrics
        ├── summary.csv                 # means over seeds
        ├── rmse_by_window.png
        ├── oni_gain_by_window.png
        └── lag_correlation.png         # from the lag-correlation snippet

```


### Results
Test-set results (2018–2025, 96 months), averaged over 3 seeds.

Climatology baseline RMSE was 59.5–61.4 mm depending on the training window. Test MAE for all models was 32.8–38.4 mm. 83% of the 135 runs finished within 0.5 mm of the baseline, and half scored below it. Skill scores were about 0.00 for the MLP and GRU; the CNN was unstable at 25–30 years (skill down to −0.19). 86% of runs picked their best epoch at 3 or earlier, so early stopping effectively returned the climatology baseline. The large CNN "ONI gains" at 30 years (3.8 and 3.3 mm) came from seed-dependent early stopping, not from information in ONI.

Lagged correlation (ONI 0–6 months before the target month) was 0.01–0.04 for all months (n = 539) and for Nov–Apr (n = 269). The data rule out correlations above about 0.13 (all months) and 0.17 (Nov–Apr). There are several cells in the ensoPredictionModels.ipynb that are essentially code snippets dedicated to looking at the correlation between ONI and the precipitation data to verify against the models results.

### Limitations
Monthly totals and a single 44 km window at one site; other valleys or the 800 m PRISM product could differ. For 539 monthly samples and 96 test months: differences of a few percent in RMSE are not interpretable. Correlation intervals are approximate and test monotonic relationships with the area-mean anomaly only. They do not rule out nonlinear, phase-dependent, or spatial effects, or an effect on winter-season totals or extremes (not tested). Only 4 km PRISM is supported by the download URL as written.


### Data sources and citation
PRISM Climate Group, Oregon State University. 4 km daily precipitation. https://prism.oregonstate.edu

NOAA Climate Prediction Center. Oceanic Niño Index (ONI), version 6. https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v6/index.php

