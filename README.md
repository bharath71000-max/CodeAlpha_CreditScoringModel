# Credit Scoring Model (`CodeAlpha_CreditScoringModel`)

L2-regularized logistic regression credit scorecard served through a Flask API with Pydantic validation and a clean web UI. Predicts **probability of default (PD)**, maps it to a **300–850 credit score**, assigns a **Risk Band & Decision** (`Approve` / `Review` / `Decline`), and surfaces the **top 3 risk drivers**.

## Project Structure

```text
CodeAlpha_CreditScoringModel/
├── app.py                   # Flask API + web UI server
├── train_credit.py          # 5-fold CV training script (NumPy L2 Logit)
├── requirements.txt         # Clean pip dependencies
├── model_metadata.json      # Saved CV metrics (OOF ROC-AUC, Gini, features)
├── models/
│   └── credit_model.npz     # Trained weights, bias, scaler params
├── templates/
│   └── index.html           # Interactive scorecard UI
├── Procfile                 # Production start command for Render
├── .gitignore
└── README.md
```

## Quick Start (Windows PowerShell)

```powershell
# 1. Create ONE virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train model (optional — pre-trained credit_model.npz is already included)
python train_credit.py

# 4. Run Flask app
python app.py
```

Open `http://127.0.0.1:5001` in your browser.

### Train on Your Own CSV Dataset

```powershell
python train_credit.py --csv path\to\credit_data.csv --target default_flag
```

Required feature columns: `monthly_income`, `debt_to_income`, `credit_utilization`, `num_open_accounts`, `num_late_payments_12m`, `credit_history_months`, `loan_amount`, `employment_years`.

## API Endpoints

| Method | Route | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive scorecard web UI |
| `GET` | `/health` | Health check + loaded model metadata |
| `POST` | `/score` | Returns credit score, PD, risk band, decision, and top risk drivers |

### Example Request (`POST /score`)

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

## Deploy on Render (Free Tier)

1. Push this folder to GitHub (`CodeAlpha_CreditScoringModel`).
2. Create a new **Web Service** on Render connected to the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`
