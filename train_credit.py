import argparse
import json
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_NAMES = [
    "monthly_income",
    "debt_to_income",
    "credit_utilization",
    "num_open_accounts",
    "num_late_payments_12m",
    "credit_history_months",
    "loan_amount",
    "employment_years",
]


def generate_synthetic_credit_data(n: int = 12000, seed: int = 42):
    rng = np.random.default_rng(seed)
    income = rng.lognormal(mean=10.6, sigma=0.55, size=n)  # ~INR/USD scale-invariant
    dti = np.clip(rng.beta(2.2, 5.0, size=n) * 1.2, 0.02, 1.2)
    util = np.clip(rng.beta(2.0, 3.2, size=n), 0.0, 1.0)
    open_accts = rng.integers(1, 18, size=n).astype(np.float32)
    late_12m = rng.poisson(lam=0.6, size=n).astype(np.float32)
    hist_months = rng.integers(6, 240, size=n).astype(np.float32)
    loan_amt = rng.lognormal(mean=9.8, sigma=0.7, size=n)
    emp_years = np.clip(rng.exponential(scale=5.0, size=n), 0.0, 35.0)

    X = np.column_stack(
        [income, dti, util, open_accts, late_12m, hist_months, loan_amt, emp_years]
    ).astype(np.float32)

    # Log-odds of default (higher = riskier)
    log_income = np.log1p(income)
    loan_to_income = loan_amt / (income * 12.0 + 1.0)
    logits = (
        -2.4
        - 0.45 * ((log_income - 10.6) / 0.55)
        + 1.8 * dti
        + 1.6 * util
        + 0.04 * open_accts
        + 0.65 * late_12m
        - 0.008 * hist_months
        + 0.9 * np.clip(loan_to_income, 0.0, 3.0)
        - 0.04 * emp_years
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(np.float32)
    return X, y


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = np.sum(y_sorted == 1)
    n_neg = np.sum(y_sorted == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    pos_rank_sum = np.sum(ranks[y_sorted == 1])
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, lr: float = 0.08, reg: float = 1e-2, epochs: int = 350):
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(epochs):
        z = X @ w + b
        pred = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        err = pred - y
        gw = (X.T @ err) / n + reg * w
        gb = float(np.mean(err))
        w -= lr * gw
        b -= lr * gb
    return w.astype(np.float32), float(b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV path")
    parser.add_argument("--target", type=str, default="default_flag")
    args = parser.parse_args()

    if args.csv:
        import csv

        rows = []
        targets = []
        with open(args.csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                targets.append(float(row[args.target]))
                rows.append([float(row[col]) for col in FEATURE_NAMES])
        X = np.asarray(rows, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
    else:
        X, y = generate_synthetic_credit_data()

    # 5-fold stratified-style split using index interleaving
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    oof_preds = np.zeros_like(y, dtype=np.float64)

    n_splits = 5
    for fold in range(n_splits):
        val_idx = np.concatenate([pos_idx[fold::n_splits], neg_idx[fold::n_splits]])
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[val_idx] = False

        X_tr, y_tr = X[train_mask], y[train_mask]
        X_va = X[val_idx]

        mean = X_tr.mean(axis=0)
        std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))

        X_tr_s = (X_tr - mean) / std
        X_va_s = (X_va - mean) / std

        w, b = fit_logistic_l2(X_tr_s, y_tr)
        logits = X_va_s @ w + b
        oof_preds[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    oof_auc = roc_auc_numpy(y, oof_preds)
    gini = 2.0 * oof_auc - 1.0

    # Final full-fit weights
    mean = X.mean(axis=0)
    std = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
    X_s = (X - mean) / std
    w, b = fit_logistic_l2(X_s, y)

    out_npz = MODELS_DIR / "credit_model.npz"
    np.savez(
        out_npz,
        weights=w,
        bias=np.array([b], dtype=np.float32),
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        feature_names=np.array(FEATURE_NAMES),
    )

    meta = {
        "model": "CreditScorecard_L2_Logit",
        "oof_roc_auc": round(oof_auc, 4),
        "gini": round(gini, 4),
        "features": FEATURE_NAMES,
    }
    (BASE_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out_npz} | OOF ROC-AUC: {oof_auc:.4f} | Gini: {gini:.4f}")


if __name__ == "__main__":
    main()