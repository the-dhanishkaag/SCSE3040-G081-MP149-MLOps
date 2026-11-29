# Stage 4 Final Summary and Results Validation (MP149 - Group G081)

## Overview
- **Project:** Fishing Boat Catch Prediction (Patna) - Problem ID `MP149`, Group `G081`
- **Stage 4 Focus:** Post-deployment data drift monitoring, candidate model retraining, MLflow champion registration, holdout inference, and results validation.
- **Validation Lead:** Daksh Pratap Singh

## Team Contributions in Stage 4
1. **Data Drift Detection (Dhanishka Agarwal):** Implemented PSI-based drift detection in `src/mp149/drift.py` (`tests/test_drift.py`) comparing `data/processed/train_clean.csv` (1,000 rows) against `data/processed/later_clean.csv` (300 rows), producing `reports/drift_report.json`.
2. **Model Retraining (Rudraksh Singh):** Implemented chronological retraining in `src/mp149/retrain.py` (`tests/test_retrain.py`) on 1,210 records (`1,000` train + `210` later) and evaluated against `90` reserved records (13 Aug 2026 - 31 Aug 2026), producing `models/model_retrained.joblib` and `reports/retraining_report.md`.
3. **Holdout Predictions (Agam Bhatia):** Implemented reproducible holdout inference in `src/mp149/predict_holdout.py`, generating `predictions/holdout_predictions.csv` (250 records) and `predictions/holdout_prediction_report.md`.
4. **Results Validation & Documentation (Daksh Pratap Singh):** Cross-checked all reported metrics against `reports/drift_report.json`, `reports/retraining_report.md`, `predictions/holdout_predictions.csv`, and `mlflow.db`, updated `reports/findings.yaml`, and compiled this final Stage 4 summary.

## Validated Data Drift Results (`reports/drift_report.json`)
Population Stability Index (PSI) across 10 bins (`low`: PSI < 0.10, `moderate`: 0.10 <= PSI < 0.25, `high`: PSI >= 0.25):

| Feature | PSI | Drift Level |
|---|---:|---|
| `trip_hours` | 3.6973 | High |
| `net_length_m` | 0.0681 | Low |
| `wave_height_m` | 0.0515 | Low |
| `distance_from_shore_km` | 0.0366 | Low |
| `water_temp_c` | 0.0347 | Low |
| `crew` | 0.0324 | Low |

- **Most Drifted Feature:** `trip_hours` (`PSI = 3.6973`), confirming significant covariate shift in later operational data.

## Model Evaluation Comparison (`reports/retraining_report.md` & `mlflow.db`)

| Model / Version | Evaluation Split | MAE (kg) | Notes |
|---|---|---:|---|
| Baseline V1 (`model.joblib`) | Check set | 144.5846 | Initial baseline model |
| Promoted V2 (`model_v2.joblib`) | Reserved check set (90 rows) | 63.5533 | Promoted over V1 (`decision: promote`) |
| Retrained Candidate (`model_retrained.joblib`) | Reserved check set (90 rows) | 62.8025 | `0.7508 kg` (~1.18%) lower MAE; registered as `MP149_Fishing_Boat_Catch_Model` v2 (`run_id: 8a2c773ca07e4bc2bf931c190a4bb940`) |

## Holdout Prediction Validation (`predictions/holdout_predictions.csv`)
- **Model Used:** `MP149_Fishing_Boat_Catch_Model@champion` (MLflow Version `2`)
- **Input Dataset:** `data/processed/holdout_clean.csv` (250 records)
- **Output Format:** 250 prediction rows with columns `record_id,prediction`
- **Summary Statistics:** Mean = `541.2661 kg`, Min = `197.7003 kg`, Max = `1067.3570 kg`
- **Holdout MAE Status:** Ground-truth `catch_kg` labels are unavailable in `holdout_clean.csv`; therefore, holdout predictions were generated and verified for completeness and range, and holdout MAE could not be calculated.

## Verification Checklist
- All numbers in `reports/findings.yaml` and `reports/stage4_summary.md` verified directly against generated artifacts and `mlflow.db`.
- No teammate source scripts or model artifacts were overwritten.
- All 18 automated tests (`pytest`) pass.
