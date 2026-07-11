#  CricketIQ – IPL Second Innings Win Probability Predictor

CricketIQ is an end-to-end **Supervised Machine Learning** project that predicts the **winning probability of the chasing team** during the second innings of an IPL match using historical IPL ball-by-ball data.

The project demonstrates the complete machine learning workflow, including data preprocessing, exploratory data analysis (EDA), feature engineering, model training, evaluation, and prediction using Scikit-learn.

---

##  Problem Statement

Predicting the outcome of a cricket match becomes increasingly important as the second innings progresses. This project estimates the **probability of the chasing team winning** based on the current match situation.

The model considers various match-state parameters such as the current score, wickets remaining, required run rate, current run rate, balls remaining, and target score to make predictions.

---

##  Dataset

The project uses historical **IPL ball-by-ball** and **match-level** datasets.

The datasets include:

- Match information
- Ball-by-ball delivery data
- Teams
- Venue
- Match winner
- Runs scored
- Wickets
- Extras

---

##  Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

---

##  Machine Learning Workflow

### 1. Data Collection

- Loaded IPL Matches dataset
- Loaded IPL Deliveries dataset

### 2. Exploratory Data Analysis (EDA)

- Examined missing values
- Checked duplicate records
- Analyzed dataset structure
- Understood feature distributions

### 3. Data Preprocessing

- Removed unnecessary columns
- Handled missing values
- Standardized team names
- Cleaned inconsistent records
- Merged ball-by-ball and match datasets

### 4. Feature Engineering

Created match-state features including:

- Current Score
- Target Score
- Runs Left
- Balls Left
- Wickets Left
- Current Run Rate (CRR)
- Required Run Rate (RRR)

These features represent the real-time state of a chase.

---

##  Machine Learning Model

The project follows a **Supervised Learning** approach.

### Data Encoding

Categorical features were encoded using:

- OneHotEncoder

Feature preprocessing was performed using:

- ColumnTransformer

A complete preprocessing and prediction workflow was built using:

- Scikit-learn Pipeline

### Models Implemented

- Logistic Regression
- Random Forest Classifier

After comparing both models, **Logistic Regression** was selected as the final model due to its better generalization performance.

---

##  Model Evaluation

The model was evaluated using:

- Accuracy Score
- Cross Validation
- Confusion Matrix
- Classification Report
- Manual Scenario Testing

### Final Accuracy

**86%**

---

## Manual Testing

The trained model was tested on multiple custom match scenarios, including:

- Easy chase
- Balanced chase
- Difficult chase
- Almost impossible chase

The predicted probabilities aligned well with realistic cricket match situations.

---
## 📁 Project Structure

The repository is organized as follows:

```text
CricketIQ
-> data/               # Raw and processed IPL datasets
-> models/             # Saved trained models
-> notebooks/          # Jupyter notebooks
-> requirements.txt    # Required Python libraries
-> README.md           # Project documentation
```
---

## Future Improvements

- FastAPI deployment
- Interactive web application
- Real-time IPL match prediction

---

## Key Machine Learning Concepts Demonstrated

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Feature Engineering
- Supervised Learning
- Classification
- One-Hot Encoding
- Scikit-learn Pipelines
- Cross Validation
- Model Evaluation
- Probability Prediction

---
