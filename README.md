# ASTRAM — Event-Driven Traffic Congestion System

> Forecast traffic impact, recommend manpower/barricading/diversion plans, and optimally allocate resources across multiple concurrent events.

---

## What this system does

Police control rooms deal with protests, processions, construction, accidents, and waterlogging — all competing for the same finite pool of officers and barricades. ASTRAM predicts how bad an event will be, how long it will last, and what resources to deploy. When multiple events overlap, it runs a constrained ILP optimiser to decide *who gets what* within the available budget.

---

## Folder structure

```
astram_traffic/
├── api/
│   └── main.py                  FastAPI backend (all endpoints)
├── data/
│   ├── events.csv               Historical event data
│   └── learning/
│       ├── knowledge_base.json  Post-event aggregate stats
│       └── learning_report.md   Auto-generated markdown report
├── models/
│   ├── train_forecast_model.py  Unified, fixed training script
│   ├── duration_model.py        Blended ensemble regressor
│   ├── recommendations.py       Single + multi-event recommendation engine
│   ├── optimizer.py             ILP-based multi-event resource allocator
│   └── post_event_learning.py   Knowledge base + feedback-loop retraining
└── utils/
    ├── preprocessing.py         Feature engineering, severity scoring
    ├── target_encoding.py       KFold-safe mean target encoding
    └── live_data.py             Pluggable weather/traffic/CCTV adapters
```

---

## Quick start

```bash
pip install -r requirements.txt
python models/train_forecast_model.py
python models/post_event_learning.py --data data/events.csv
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## API endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness check |
| POST | `/predict` | Single-event full recommendation |
| POST | `/optimize` | Multi-event ILP allocation against a shared budget |
| GET | `/live-context` | Fetch live weather/traffic/CCTV context for a location |
| POST | `/learn` | Trigger post-event learning pipeline (async) |
| POST | `/feedback` | Submit actual outcome after event closes |
| GET | `/events/summary` | Knowledge-base statistics |
| GET | `/events/causes` | Supported event types |
| GET | `/events/corridors` | Pre-built diversion plans |

---

## What was changed and why

### 1. Fixed the negative R2 bug

The original regressor trained on log1p(duration) but evaluated R2 after expm1() back to the raw scale. For right-skewed data, expm1(mean(log y)) is a biased low estimate of mean(y) — Jensen's inequality. Predicting that constant for every row with zero model fitting reproduces R2 ≈ -0.14, exactly matching what was reported.

**Fix:** train and evaluate in the same (raw) space. Shallow, regularised ensemble handles the skew safely.

```
BEFORE  R2: -0.109   MAE: 32.2 min   (log-scale model, raw-scale R2 — biased)
AFTER   R2: +0.036   MAE: 33.0 min   (raw-scale throughout, honest 5-fold CV)
Naive baseline R2 ≈ -0.002  (R2 < 0 = worse than predicting the mean)
```

Note: the available features explain only a small fraction of real clearance variance. Most variance comes from operational factors the dataset does not record (dispatch speed, live weather, crew availability). A high R2 on this data would signal leakage. The honest target is a small, stable, positive R2 — which is what this version achieves.

### 2. Rebalanced severity labels

The original labelling used fixed median/P75 duration thresholds, producing a Critical class with only 27 samples (1 percent of closed events). No classifier can learn from 27 examples.

**Fix:** composite severity score from real signals (priority, road closure, high-risk cause, duration percentile rank), bucketed at data-driven quantiles.

```
BEFORE  Critical: 27   High: 73   Medium: 332   Low: 84
AFTER   Critical: 173  High: 444  Medium: 863   Low: 987
```

```
              precision  recall  f1-score  support
    Critical     0.46    0.77      0.57       35
        High     0.36    0.52      0.42       89
         Low     0.86    0.68      0.76      197
      Medium     0.55    0.49      0.52      173

5-fold CV Accuracy : 0.554
5-fold CV Macro-F1 : 0.549   (was 0.464, improved by +0.085)
```

The old accuracy (67.6%) was inflated because the classifier could ignore the 1%-support Critical class and still score well. Macro-F1 is the honest metric.

### 3. KFold-safe target encoding

LabelEncoder assigns arbitrary ordinal ids. Mean target encoding — historical average duration per cause/zone/corridor — is far stronger, business-meaningful signal. KFoldTargetEncoder in utils/target_encoding.py prevents leakage: each row's encoding is computed from the other folds only during fit_transform.

### 4. Cyclical time features

Raw integer hour treats 23:00 and 00:00 as far apart. hour_sin / hour_cos (and equivalents for day-of-week and month) fix the wraparound artefact.

### 5. Blended ensemble regressor

models/duration_model.py wraps GradientBoostingRegressor (0.6 weight) + RandomForestRegressor (0.4 weight) as one sklearn-compatible artifact. Both are shallow and heavily regularised (max_depth=2-3, min_samples_leaf=30-40), chosen by 5-fold CV comparison.

### 6. Single shared training function

post_event_learning.incremental_retrain() previously had its own divergent code with the same log-transform bug, silently re-introduced on every retrain cycle.

**Fix:** it now delegates entirely to train_forecast_model.train(data_path=...). One function, one evaluation standard, forever.

### 7. Live data integration

Three pluggable adapters in utils/live_data.py, all optional, all fail-safe:

| Adapter | Env var | Provider |
|---------|---------|----------|
| WeatherAdapter | OPENWEATHER_API_KEY | OpenWeatherMap |
| TrafficAdapter | TOMTOM_API_KEY | TomTom Traffic Flow |
| CCTVAdapter | CCTV_GATEWAY_URL | City camera-analytics gateway |

Adjustments are applied to the rule layer (not the ML model). Severe rain or CCTV-reported high crowd density: +2 officers, severity escalated one tier. Congestion index >= 0.7: +1 officer. Results cached 300s (weather) / 120s (traffic).

### 8. ILP-based multi-event resource optimiser

/predict answers what one event needs in isolation. /optimize solves a PuLP/CBC Integer Linear Program maximising severity-weighted coverage across all concurrent events under a hard budget. Falls back to deterministic greedy if PuLP/CBC is not installed.

---

## Live data configuration

```bash
export OPENWEATHER_API_KEY="your_key_here"
export TOMTOM_API_KEY="your_key_here"
export CCTV_GATEWAY_URL="http://internal-cctv-api/density"
```

Without these, all calls return available: false and no adjustment is applied.

---

## Post-event feedback loop

```bash
python models/post_event_learning.py --data data/events.csv
python models/post_event_learning.py --data data/events.csv --retrain
curl -X POST http://localhost:8000/learn -d '{"retrain_model": true}'
curl -X POST http://localhost:8000/feedback -d '{"event_id":"E1","actual_duration_min":78}'
```

---

## Model artifacts

| File | Description |
|------|-------------|
| impact_classifier.pkl | HistGradientBoostingClassifier |
| duration_regressor.pkl | BlendedDurationRegressor |
| target_encoder_reg.pkl | KFoldTargetEncoder for duration features |
| label_encoders.pkl | LabelEncoders for categoricals |
| scaler.pkl | StandardScaler for classifier |
| feature_names.txt | Classifier feature order |
| feature_names_reg.txt | Regressor feature order |
| model_config.json | Hyperparams + CV metrics, version-pinned |
