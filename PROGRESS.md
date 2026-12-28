# CricketIQ Improvement Progress (`cricketiq-improvement` branch)

## Completed
- [x] Full read-only audit of raw/processed data, all 5 notebooks, saved model, and scenarios.
- [x] Created branch `cricketiq-improvement` (raw datasets untouched; not pushed/merged).
- [x] Renamed `notebooks/dataset_understadning_01.ipynb` → `notebooks/dataset_understanding_01.ipynb`.
- [x] Added `cricketiq_utils.py` (team/city/venue mappings, `calculate_chase_features`, `predict_chase_win_probability` with validation & boundary guards).
- [x] Rebuilt and executed `notebooks/data_cleaning_02.ipynb` (team normalization on both datasets, `Deccan Chargers` kept separate, D/L & tie/no-result exclusion, `is_wicket` excluding `retired hurt`, restored umpire drops, column-targeted `.replace()`).
- [x] Rebuilt and executed `notebooks/feature_engineering_03.ipynb` (legal-ball counting, no raw reload or non-unique merge, active chase filter, `matchId` & `season` retained for splitting, assertions passing).
- [x] Rebuilt and executed `notebooks/model_building_04.ipynb` (independent pipelines, `StandardScaler` for LR, compact 3-fold `GroupKFold` RF tuning, `GroupShuffleSplit` + 5-fold `GroupKFold` OOF + chronological `2024–2025` holdout, calibration curve, saved `pipe.pkl`, `df.pkl`, `model_metrics.json`).
- [x] Rebuilt and executed `notebooks/model_testing.ipynb` (fixed Cell 14 SyntaxError, verified realistic/renamed-team/boundary/invalid scenarios).
- [x] Added & executed `tests/test_cricketiq.py` (`53 passed, 0 failed`).
- [x] Cleaned `requirements.txt` to minimal compatible pinned dependencies.
- [x] Updated `README.md` with corrected methodology, actual metrics, run instructions, and limitations.

## Pending / Optional Future Work (Not in Current Scope)
- [ ] User review & explicit approval before committing/pushing/merging `cricketiq-improvement`.
- [ ] Optional: Switch `LogisticRegression(C=1.0)` to `alpha=1.0` to silence scikit-learn 1.10 `FutureWarning` (removed in 1.14).
- [ ] Optional: Evaluate era-weighted / nonlinear primary model (e.g., Random Forest Tuned or gradient boosting) to address 2024–2025 high-scoring distribution shift.
- [ ] Optional: Add UI / API / deployment only when requested.
