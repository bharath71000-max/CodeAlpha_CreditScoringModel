# Credit Scoring Model

> Explainable credit-risk scorecard: L2-regularised logistic regression written in NumPy, served with Flask.

**Live demo:** (https://codealphacreditscoringmodel2.vercel.app/) · CodeAlpha Machine Learning internship

> ⚠️ Educational project. The model is trained on **synthetic data** and must not be used for real lending decisions.

## Features
- Probability of default (PD) for an applicant
- Credit score from 300 to 850
- Risk band and decision: Approve, Review or Decline
- Top 3 drivers behind each prediction
- Input validation with Pydantic
- Web UI and JSON API

## Model performance

| Metric | Value |
|---|---|
| ROC-AUC (5-fold, out-of-fold) | 0.7438 |
| Gini | 0.4876 |
| Training rows | 12,000 (synthetic) |

## Tech stack
Python · Flask · NumPy · Pydantic · HTML/CSS/JavaScript · Vercel

## Project structure
```text
├── app.py               # Flask API and scoring logic
├── train_credit.py      # Data generation, cross-validation, training
├── models/credit_model.npz
├── model_metadata.json  # Saved metrics
├── templates/index.html # Web UI
├── requirements.txt
└── Procfile
```

## Run locally
```bash
git clone https://github.com/bharath71000-max/codealpha_creditscoringmodel2.git
cd codealpha_creditscoringmodel2
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py        # http://127.0.0.1:5001
```

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Status and model metadata |
| POST | `/score` | Score one applicant |

Request:
```json
{
  "monthly_income": 65000,
  "debt_to_income": 0.28,
  "credit_utilization": 0.32,
  "num_open_accounts": 5,
  "num_late_payments_12m": 0,
  "credit_history_months": 72,
  "loan_amount": 200000,
  "employment_years": 4.5
}
```
Response:
```json
{
  "credit_score": 729,
  "probability_of_default": 0.1431,
  "risk_band": "Low",
  "decision": "Approve",
  "top_risk_drivers": [
    {"feature": "credit_history_months", "impact": 0.3586},
    {"feature": "num_late_payments_12m", "impact": -0.3056},
    {"feature": "monthly_income", "impact": -0.2694}
  ]
}
```

## Deployment (Vercel)

1. Push the repository to GitHub.
2. In Vercel: **Add New → Project** and import the repository.
3. Keep the detected Flask settings. Vercel loads the `app` object in `app.py` and installs `requirements.txt`.
4. Deploy. Every push to the production branch redeploys.

The app runs as a serverless function, so the first request after idle time can be slower. `Procfile` and `gunicorn` are not used by Vercel; they are for Procfile-based hosts.

## Author
Bharath Kumar · [GitHub](https://github.com/bharath71000-max) · [LinkedIn](https://linkedin.com/in/bharath-kumar-833471391)
