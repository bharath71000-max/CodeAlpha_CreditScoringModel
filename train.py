from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# 1. Create output folders
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# 2. Download dataset
URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/statlog/german/german.data"
)

columns = [
    "checking_account",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings",
    "employment",
    "installment_rate",
    "personal_status",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_installment",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "target"
]

print("Downloading dataset...")

df = pd.read_csv(
    URL,
    sep=r"\s+",
    header=None,
    names=columns
)

print("Dataset shape:", df.shape)
print(df.head())
print("Missing values:", df.isnull().sum().sum())

# 3. Prepare target
# Original dataset: 1 = Good, 2 = Bad
# Model target: 0 = Good, 1 = Bad

df["target"] = df["target"].map({1: 0, 2: 1})

X = df.drop(
    columns=[
        "target",
        "personal_status",
        "age",
        "foreign_worker"
    ]
)

y = df["target"]

# 4. Feature engineering
X = X.copy()

X["amount_per_month"] = (
    X["credit_amount"] / X["duration"].clip(lower=1)
)

# 5. Identify feature types
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Preprocessing pipelines
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 8. Define ML algorithms
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=42
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

best_score = -1
best_name = None
best_pipeline = None
cv_results = {}

# 9. Compare models
for name, model in models.items():

    print(f"Evaluating {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    mean_score = float(scores.mean())
    cv_results[name] = mean_score

    print(f"CV ROC-AUC: {mean_score:.4f}")

    if mean_score > best_score:
        best_score = mean_score
        best_name = name
        best_pipeline = pipeline

# 10. Train best model
print("Training selected model:", best_name)

best_pipeline.fit(X_train, y_train)

# 11. Evaluate model
y_pred = best_pipeline.predict(X_test)
y_prob = best_pipeline.predict_proba(X_test)[:, 1]

metrics = {
    "selected_model": best_name,
    "cross_validation_roc_auc": cv_results,
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(
        precision_score(y_test, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, y_pred, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, y_pred, zero_division=0)
    ),
    "roc_auc": float(roc_auc_score(y_test, y_prob)),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred
    ).tolist()
}

print(json.dumps(metrics, indent=4))

print(classification_report(
    y_test,
    y_pred,
    target_names=["Good Credit", "Bad Credit"],
    zero_division=0
))

# 12. Generate input metadata for Flask webpage
input_features = [
    col for col in X_train.columns
    if col != "amount_per_month"
]

metadata = {}

for col in input_features:

    if col in numeric_features:
        metadata[col] = {
            "type": "numeric",
            "default": int(X_train[col].median()),
            "min": int(X_train[col].min()),
            "max": int(X_train[col].max())
        }

    else:
        metadata[col] = {
            "type": "categorical",
            "options": sorted(
                X_train[col].dropna().unique().tolist()
            )
        }

# 13. Save trained model
artifact = {
    "model": best_pipeline,
    "metadata": metadata,
    "model_name": best_name
}

joblib.dump(
    artifact,
    MODEL_DIR / "credit_model.joblib"
)

# 14. Save evaluation report
with open(
    REPORT_DIR / "evaluation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

print("Model saved successfully.")
print("Evaluation report saved successfully.")