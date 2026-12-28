import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
from flask import Flask, jsonify, render_template, request
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "credit_model.npz"
META_PATH = BASE_DIR / "model_metadata.json"

app = Flask(__name__)


class ApplicantInput(BaseModel):
    monthly_income: float = Field(..., gt=0)
    debt_to_income: float = Field(..., ge=0.0, le=5.0)
    credit_utilization: float = Field(..., ge=0.0, le=2.0)
    num_open_accounts: int = Field(..., ge=0, le=100)
    num_late_payments_12m: int = Field(..., ge=0, le=50)
    credit_history_months: int = Field(..., ge=0, le=1200)
    loan_amount: float = Field(..., gt=0)
    employment_years: float = Field(..., ge=0.0, le=70.0)


class ScoreResponse(BaseModel):
    credit_score: int = Field(..., ge=300, le=850)
    probability_of_default: float = Field(..., ge=0.0, le=1.0)
    risk_band: Literal["Low", "Medium", "High"]
    decision: Literal["Approve", "Review", "Decline"]
    top_risk_drivers: list[dict[str, float | str]]


def load_artifact():
    if not MODEL_PATH.exists():
        return None
    data = np.load(MODEL_PATH, allow_pickle=False)
    return {
        "weights": np.asarray(data["weights"], dtype=np.float32),
        "bias": float(data["bias"][0]),
        "mean": np.asarray(data["mean"], dtype=np.float32),
        "std": np.asarray(data["std"], dtype=np.float32),
        "features": [str(x) for x in data["feature_names"]],
    }


artifact = load_artifact()
metadata = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}


def pd_to_score(pd_val: float) -> int:
    # Log-odds scaling anchored around 600 at pd=0.5 (PDO = 50)
    pd_clamped = min(max(pd_val, 1e-6), 1.0 - 1e-6)
    odds = (1.0 - pd_clamped) / pd_clamped
    factor = 50.0 / math.log(2.0)
    score = 600.0 + factor * math.log(odds)
    return int(max(300, min(850, round(score))))


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": artifact is not None, "metadata": metadata})


@app.get("/")
def index():
    return render_template("index.html", metadata=metadata)


@app.post("/score")
def score_applicant():
    if artifact is None:
        return jsonify({"error": "Run train_credit.py first to generate models/credit_model.npz"}), 500

    payload = request.get_json(silent=True)
    if payload is None and request.form:
        payload = dict(request.form)

    try:
        applicant = ApplicantInput.model_validate(payload or {})
    except ValidationError as exc:
        return jsonify({"error": "Invalid applicant payload", "details": exc.errors()}), 400

    features = artifact["features"]
    x = np.array([[getattr(applicant, name) for name in features]], dtype=np.float32)
    x_scaled = (x - artifact["mean"]) / artifact["std"]

    # Per-feature contribution to log-odds (positive = higher default risk)
    contributions = (x_scaled[0] * artifact["weights"]).astype(float)
    logit = float(np.sum(contributions) + artifact["bias"])
    pd_val = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
    score = pd_to_score(pd_val)

    if score >= 700:
        risk_band, decision = "Low", "Approve"
    elif score >= 600:
        risk_band, decision = "Medium", "Review"
    else:
        risk_band, decision = "High", "Decline"

    ranked = sorted(
        zip(features, contributions),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:3]
    drivers = [{"feature": k, "impact": round(float(v), 4)} for k, v in ranked]

    resp = ScoreResponse(
        credit_score=score,
        probability_of_default=round(pd_val, 4),
        risk_band=risk_band,
        decision=decision,
        top_risk_drivers=drivers,
    )
    return jsonify(resp.model_dump())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)