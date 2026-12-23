# Credit Scoring Model

## CodeAlpha Machine Learning Internship

An end-to-end machine learning project that predicts
credit risk using the German Credit dataset.

## Objective

Build a classification model to predict whether a
financial record belongs to the good-credit or
bad-credit class.

## Features

- Dataset collection from UCI
- Exploratory data analysis
- Feature engineering
- Missing-value handling
- One-hot encoding
- Feature scaling
- Model comparison
- Cross-validation
- Model evaluation
- Streamlit web application

## Dataset

German Credit Dataset - UCI Machine Learning Repository

Dataset contains financial attributes such as:

- Credit amount
- Loan duration
- Credit history
- Savings
- Employment
- Loan purpose
- Installment rate
- Existing credits

Dataset:
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## Machine Learning Algorithms

- Logistic Regression
- Random Forest Classifier

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

## Project Structure

```text
CodeAlpha_CreditScoringModel/
├── train.py
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── credit_model.joblib
└── reports/
    └── evaluation.json
```

## Workflow

1. Download the dataset.
2. Inspect and preprocess the data.
3. Engineer additional features.
4. Split training and testing data.
5. Compare models using cross-validation.
6. Evaluate the selected model on test data.
7. Save the trained model.
8. Build a Streamlit application.

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

## Run the Application

```bash
streamlit run app.py
```

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib
- Streamlit

## Results

The actual evaluation metrics are generated in:

`reports/evaluation.json`

## Disclaimer

This project is for educational purposes only.
It is not suitable for real-world lending decisions.
Historical financial datasets may contain bias.

## Internship

CodeAlpha - Machine Learning Internship