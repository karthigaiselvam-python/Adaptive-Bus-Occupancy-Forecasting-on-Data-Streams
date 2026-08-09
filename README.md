# Adaptive Bus Occupancy Forecasting on Data Streams

From Data Mining to a Validated, Bias-Corrected KNN Model — forecasting public transit vehicle load 30 and 60 minutes ahead using adaptive online learning, so transport managers can act before crowding happens.

## Overview

Passenger boarding, alighting, and vehicle load are streamed every 5 minutes from 10 bus stops (SUNT dataset, Salvador, Brazil). This project builds and validates an adaptive streaming regression model that forecasts vehicle load ahead of time, then classifies the forecast into **Normal**, **Busy**, or **Overcrowded** — giving transit managers enough lead time to dispatch, reroute, or alert before overcrowding occurs.

**Research question:** Which adaptive online learning approach most reliably forecasts bus occupancy at a 30/60-minute horizon — and how should it be corrected before deployment?

## Pipeline

1. **Data Mining** — 21,840 instances per stop, 91 days (Mar–May 2024), 83 candidate features
2. **Model Search** — 11 online learning algorithms tested (Adaptive Random Forest, ARFFIMTDD, kNN variants, etc.)
3. **Feature Engineering** — narrowed to 20 optimal features (lag features, time-of-day, day-of-week, holiday flags)
4. **Bug Fix** — diagnosed and corrected a persistence/leakage issue in the pipeline
5. **Model Tuning** — kNN regressor, k=3 → k=1 (RMSE 23.94 → 17.09)
6. **Bias Correction** — hourly bias correction applied per stop (e.g. −56% error reduction at Lapa Terminal)
7. **Validation** — held-out validation showing +89% improvement at the 3-hour mark
8. **Final Result** — −80.6% RMSE vs. a naive persistence baseline

## Data

- **Stops:** 10, across 3 volume tiers (High: Lapa Terminal, Rodoviária · Medium: 5 stops incl. Comércio, UFBA · Low: Souza Brito, Calçada, Canabrava)
- **Boarding** — directly measured (AFC tap-on)
- **Alighting** — estimated, inferred from the next boarding event
- **Load (target)** — derived: `load(t+1) = load(t) + boarding − alighting`
- External calendar data (holidays) qualified as useful; weather data was tested and disqualified

## Tech Stack

Python · CapyMOA (streaming ML) · pandas · NumPy · scikit-learn (evaluation/classification reporting)

## Project Structure

```
├── Code_COMPX523_Assignment_3.py   # Full pipeline: feature engineering, model comparison, tuning, bias correction, validation
└── data/                             # boarding_5min.csv, alighting_5min.csv, load_5min.csv (not included — see note)
```

## Setup

```
pip install "numpy<2.1" capymoa suntdataset
```

Originally run on Google Colab with data mounted from Google Drive. Update the `folder` path in the script to point to your local data directory if running elsewhere.

## Notes

This was a group project completed for COMPX523. Dataset files are not included in this repository — see the SUNT dataset source for access.
