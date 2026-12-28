# CricketIQ – IPL Win Probability Predictor

CricketIQ is a machine learning project that estimates the winning probability of a chasing team in an Indian Premier League (IPL) match based on the current match situation.

## Project Overview

The project uses historical IPL match and ball-by-ball delivery data to learn patterns associated with successful and unsuccessful run chases. It estimates winning and losing probabilities based on factors such as runs remaining, balls remaining, wickets in hand and required run rate.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Pytest
- Pickle

## Dataset

The project uses two datasets:

- **Matches dataset:** Match-level information, including teams, city, season and official match winner.
- **Deliveries dataset:** Ball-by-ball information, including runs, wickets and extras.

After data cleaning and feature engineering, the final dataset contains 129,546 match situations from 1,127 matches.

## Project Workflow

### 1. Data Cleaning

- Standardized inconsistent team, city and venue names.
- Removed duplicate records and handled missing values.
- Excluded D/L-affected, tied and no-result matches.
- Corrected legal delivery counting and wicket calculations.

### 2. Feature Engineering

The model uses ten input features:

| Feature | Description |
|---|---|
| Batting Team | Team chasing the target |
| Bowling Team | Opposing team |
| City | Match location |
| Current Score | Runs scored so far |
| Target | Runs required to win |
| Runs Left | Remaining runs required |
| Balls Left | Remaining legal deliveries |
| CRR | Current run rate |
| RRR | Required run rate |
| Wickets Left | Remaining wickets |

The target variable represents whether the chasing team eventually won or lost.

### 3. Data Preprocessing

- One-hot encoding for categorical features.
- Standard scaling for numerical features in Logistic Regression.
- Scikit-learn pipelines for consistent preprocessing and prediction.

### 4. Model Development

Two classification models were trained and evaluated:

- Logistic Regression
- Random Forest

Match-level grouped splitting and cross-validation were used to prevent deliveries from the same match appearing in both training and testing sets.

Chronological evaluation was also performed to assess model performance on recent seasons.

## Model Evaluation and Performance

Logistic Regression and Random Forest were evaluated using match-level grouped cross-validation, holdout testing and chronological evaluation.

Model performance was assessed using accuracy, precision, recall, F1-score, ROC-AUC, log loss and Brier score.

Logistic Regression was selected as the final model based on its slightly better probability estimation metrics during grouped cross-validation.

**Final Model – Logistic Regression**

- Grouped Cross-Validation Accuracy: 77.84%
- Holdout Test Accuracy: 77.37%
- ROC-AUC (Grouped Cross-Validation): 0.8638

The trained model, along with its preprocessing pipeline, was saved using Pickle for future predictions.


## Prediction and Validation

Reusable utility functions are implemented to:

- Calculate cricket-related input features.
- Normalize team and city names.
- Validate match inputs.
- Handle completed chase situations using deterministic rules.
- Generate winning and losing probabilities for ongoing chases.

The trained preprocessing and classification pipeline is saved using Pickle for reuse without retraining.

The project also includes 53 automated tests covering feature calculations, input validation, dataset integrity and match-level separation.

## How to Run

1. Clone the repository.
2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Execute the notebooks in their numbered order.

To execute the automated tests:

```bash
python -m pytest tests/ -v
```

## Limitations

- The model is designed for standard 20-over IPL run chases.
- D/L-affected matches and Super Over outcomes are not supported.
- Individual player performance, pitch conditions and weather are not included.
- Predictions are estimates based on historical data and do not guarantee match outcomes.
- Hyperparameter tuning was not fully isolated from all evaluation periods, which may influence reported performance.

## Future Improvements

- Develop an interactive user interface.
- Incorporate player-level and venue-specific features.
- Improve probability calibration and temporal validation.
- Explore model deployment and MLOps practices.
