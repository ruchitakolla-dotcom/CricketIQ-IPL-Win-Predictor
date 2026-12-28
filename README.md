# CricketIQ — IPL Second-Innings Win Probability Predictor

CricketIQ is an end-to-end **Supervised Machine Learning** project that estimates the **winning probability of the chasing team** during the second innings of an IPL match using historical ball-by-ball data (2008–2025, `1,127` valid regulation matches).

The project preserves a clean **notebook-based architecture** backed by a small shared utility module (`cricketiq_utils.py`) and an automated `pytest` test suite (`tests/test_cricketiq.py`).

---

## Problem Statement

Given the live state of a second-innings IPL chase — batting team, bowling team, city, current score, target, runs left, balls left, current run rate (`CRR`), required run rate (`RRR`), and wickets remaining — predict the probability that the chasing team wins in regulation play.

---

## Project Structure

```text
CricketIQ-IPL-Win-Predictor/
├── cricketiq_utils.py                 # Shared mappings, cricket math & safe prediction wrapper
├── data/
│   ├── rawdata/                       # Original IPL matches & deliveries CSVs (unmodified)
│   └── processed/                     # Regenerated cleaned & feature-engineered CSVs
├── models/
│   ├── pipe.pkl                       # Saved selected sklearn Pipeline
│   ├── df.pkl                         # Corrected modeling dataset snapshot
│   └── model_metrics.json             # Exact held-out evaluation metrics & metadata
├── notebooks/
│   ├── dataset_understanding_01.ipynb # EDA on raw datasets
│   ├── data_cleaning_02.ipynb         # Deduplication, normalization, D/L & tie exclusion
│   ├── feature_engineering_03.ipynb   # Legal-ball CRR/RRR, wickets, active chase filtering
│   ├── model_building_04.ipynb        # Leakage-free training, RF tuning, calibration & saving
│   └── model_testing.ipynb            # Scenario, renamed-team, boundary & invalid-input tests
├── tests/
│   └── test_cricketiq.py              # 53 automated pytest checks
├── PROGRESS.md                        # Incremental task tracker
├── requirements.txt                   # Tested minimal dependencies
└── README.md
```

---

## Data & Methodology

### Dataset Summary (After Cleaning)
- **Raw data**: `1,169` matches (`2008-04-18` to `2025-06-03`), `278,205` deliveries.
- **Exclusions**:
  - `15` **tied / Super Over** matches (`winner` is `NaN`; Super Over winner is recorded in `eliminator`, and `inning >= 3` rows are excluded).
  - `8` **no-result / abandoned** matches (`winner` is `NaN`).
  - `19` **Duckworth-Lewis (D/L)** rain-affected matches (`method == "D/L"`), excluded because revised targets and overs are unavailable in the raw dataset.
  - `3` exact duplicate delivery rows.
  - `1,186` non-active second-innings delivery rows (`balls_bowled == 0`, `balls_left == 0`, `runs_left <= 0`, or `wickets_left == 0`).
- **Final modeling dataset** (`data/processed/final_dataset.csv`):
  - **`129,546` active chase rows** across **`1,127` matches** (`0` duplicates, `0` NaNs, `0` infs).
  - **Chase win rate**: **`51.77%`** (`67,069` wins / `62,477` losses).
  - **`15` canonical teams** and **`34` normalized cities**.
  - `matchId` and `season` are retained **solely for splitting** and excluded from model input features `X`.

### Data Cleaning & Normalization
- Renamed franchises normalized identically in **both** `matches` and `deliveries`:
  - `Royal Challengers Bangalore` → `Royal Challengers Bengaluru`
  - `Kings XI Punjab` → `Punjab Kings`
  - `Delhi Daredevils` → `Delhi Capitals`
  - `Rising Pune Supergiant` → `Rising Pune Supergiants`
  - **`Deccan Chargers` is intentionally kept separate from `Sunrisers Hyderabad`.**
- City normalization:
  - `Bangalore` → `Bengaluru` (official rename).
  - `New Chandigarh` → `Mohali` (same venue: Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur).
  - `Navi Mumbai` → `Mumbai` (same venue: Dr DY Patil Sports Academy in the Mumbai Metropolitan Region, which appears under both labels in raw data). `Chandigarh` (PCA IS Bindra Stadium) remains distinct from `Mohali` (Mullanpur).
- Wickets: `is_wicket` is derived directly from `player_dismissed` and `dismissal_kind` **before** dropping text columns, excluding `17` `retired hurt` entries and retaining `5` `retired out` dismissals (per Laws of Cricket).

### Feature Engineering (10 Model Features)
- Categorical: `batting_team`, `bowling_team`, `city` (`OneHotEncoder(handle_unknown="ignore")`).
- Numerical: `current_score`, `target`, `runs_left`, `balls_left`, `crr`, `rrr`, `wickets_left`.
- **Legal deliveries only**: `is_legal = (isWide == 0) & (isNoBall == 0)`. `balls_bowled` is the cumulative sum of legal deliveries per `(matchId, inning)`, preventing wides (`9,080`), no-balls (`1,163`), and raw `ball`-numbering anomalies (e.g., `ball=11`) from distorting `balls_left`, `crr`, and `rrr`.
- Preserves original chronological delivery row order within `(matchId, inning)`.

### Validation & Model Selection
- **Zero match-level leakage**: `GroupShuffleSplit` (80/20: `901` train / `226` test matches) and 5-fold `GroupKFold` grouped by `matchId`.
- **Preprocessing inside `Pipeline`**: All encoders and `StandardScaler` (for Logistic Regression) are fitted exclusively on training folds.
- **Random Forest tuning**: Compact 6-configuration `GridSearchCV` (`3`-fold `GroupKFold`, scored on `neg_log_loss`) on the **training split only**.
  - Best parameters: `max_depth=12`, `max_features="sqrt"`, `min_samples_leaf=20`, `n_estimators=150` (3-fold CV `neg_log_loss = -0.4711`).
- **Chronological holdout**: Train on `2007/08–2023` (`987` matches, `113,570` rows) and evaluate on unseen `2024–2025` seasons (`140` matches, `15,976` rows).

---

## Model Comparison (Leakage-Free, Corrected Dataset)

### 1. 5-Fold `GroupKFold` Out-of-Fold (`1,127` matches)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (StandardScaler)** | **0.7784** | 0.7792 | **0.7981** | **0.7885** | **0.8638** | **0.4659** | **0.1516** | 0.0352 |
| Random Forest (Default) | 0.7594 | 0.7637 | 0.7752 | 0.7694 | 0.8424 | 0.5071 | 0.1629 | **0.0318** |
| Random Forest (Tuned) | 0.7763 | **0.7810** | 0.7891 | 0.7850 | 0.8621 | 0.4680 | 0.1530 | 0.0370 |

### 2. Held-Out `GroupShuffleSplit` (`226` unseen matches, `25,812` rows)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (StandardScaler)** | 0.7737 | 0.8174 | 0.7674 | 0.7916 | **0.8749** | **0.4393** | **0.1468** | **0.0446** |
| Random Forest (Default) | 0.7732 | **0.8182** | 0.7649 | 0.7906 | 0.8568 | 0.4974 | 0.1549 | 0.0470 |
| Random Forest (Tuned) | **0.7771** | 0.8102 | **0.7861** | **0.7979** | 0.8723 | 0.4599 | 0.1496 | 0.0594 |

### 3. Chronological Holdout (`2024–2025`: `140` unseen recent matches, `15,976` rows)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (StandardScaler) | 0.7626 | 0.8279 | 0.6430 | 0.7238 | 0.8511 | 0.5381 | 0.1682 | 0.0924 |
| Random Forest (Default) | 0.7924 | 0.8439 | **0.7003** | 0.7654 | 0.8560 | 0.5949 | 0.1549 | **0.0731** |
| **Random Forest (Tuned)** | **0.8069** | **0.8885** | 0.6870 | **0.7749** | **0.8818** | **0.4581** | **0.1457** | 0.0840 |

### Selected Model: **Logistic Regression (`StandardScaler`)**
Under our pre-committed selection rule (require Random Forest to outperform Logistic Regression on **both** 5-fold `GroupKFold` probability quality and chronological holdout `log_loss`), **Logistic Regression (`StandardScaler`)** is retained as the primary model because it achieved better out-of-fold `log_loss` (`0.4659` vs `0.4680`), `brier` (`0.1516` vs `0.1530`), `ROC-AUC` (`0.8638` vs `0.8621`), and `ECE` (`0.0352` vs `0.0370`), converged in `72` iterations (down from `4,425`), and remains simple and interpretable.

> **Important finding (distribution shift):** On the `2024–2025` chronological holdout, **Random Forest (Tuned)** outperformed Logistic Regression substantially (`0.4581` vs `0.5381` log loss, `80.69%` vs `76.26%` accuracy, `0.8818` vs `0.8511` ROC-AUC). Modern high-scoring IPL seasons shift linear feature relationships (`rrr`, `target`), causing LR recall to drop (`0.6430`). A tree-based model or era-weighted training is a strong candidate for future work.

*(Note: The earlier README claimed `86%` accuracy, which was artificially inflated by un-normalized `deliveries` team names flipping `16,750` win labels to losses and by random row-level `train_test_split` causing `100%` match leakage.)*

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Execute the full pipeline in order
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/dataset_understanding_01.ipynb \
  notebooks/data_cleaning_02.ipynb \
  notebooks/feature_engineering_03.ipynb \
  notebooks/model_building_04.ipynb \
  notebooks/model_testing.ipynb

# 3. Run automated tests
pytest -v tests/test_cricketiq.py
```

### Safe Prediction Usage

```python
import pickle
from cricketiq_utils import calculate_chase_features, predict_chase_win_probability

with open("models/pipe.pkl", "rb") as f:
    pipe = pickle.load(f)

features = calculate_chase_features(
    current_score=150, target=180, balls_bowled=96, wickets_fallen=4
)
result = predict_chase_win_probability(
    pipe,
    {
        "batting_team": "Royal Challengers Bangalore",  # automatically normalized
        "bowling_team": "Mumbai Indians",
        "city": "Bangalore",                            # automatically normalized
        **features,
    },
)
print(result)
```

---

## Handling of Special & Boundary Cases

- **Completed chases**: `runs_left <= 0` → `100%` win (`completed_chase_won`); `wickets_left == 0` or `balls_left == 0` with `runs_left > 0` → `0%` win (`completed_chase_lost`).
- **Tied matches & Super Overs**: Excluded from training (`15` matches); Super Over innings (`inning >= 3`) are not modeled.
- **D/L matches**: Excluded (`19` matches) due to missing revised targets/overs.
- **Unknown teams/cities**: Accepted safely via `OneHotEncoder(handle_unknown="ignore")` without crashing (predictions fall back to numeric match state).
- **Invalid inputs**: `NaN`, `inf`, negative scores/runs/rates, out-of-range balls/wickets, inconsistent `current_score + runs_left != target`, and identical batting/bowling teams raise `ValueError`.

---

## Limitations

1. **No match-context features beyond team/city/score**: Does not model batter/bowler quality, pitch wear, dew, Powerplay/death-over phase, or Impact Player rules.
2. **D/L and Super Over matches unsupported**: Excluded from training data.
3. **2024–2025 concept drift**: Higher scoring rates in recent IPL seasons reduce linear model calibration (`ECE = 0.0924` on `2024–2025` holdout vs `0.0352` overall OOF).
4. **Multicollinearity**: `current_score + runs_left == target` is linearly dependent (handled safely via L2 regularization in `LogisticRegression`).
5. **Pickle version coupling**: `models/pipe.pkl` was serialized with `scikit-learn==1.10.0`; install pinned versions from `requirements.txt` when loading it.

### Evaluation limitations

- Random Forest hyperparameters were selected using grouped training data that may include recent seasons.
- The 2024–2025 chronological evaluation is used for temporal validation and model selection, rather than as a fully independent final test.
- Nested cross-validation and independent temporal tuning are potential future improvements.
