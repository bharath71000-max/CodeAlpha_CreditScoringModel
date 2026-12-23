from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "credit_model.joblib"

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
metadata = artifact["metadata"]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None
    error = None
    values = {}

    if request.method == "POST":
        try:
            for feature, info in metadata.items():
                raw = request.form.get(feature)

                if raw is None:
                    raise ValueError("Missing input.")

                if info["type"] == "numeric":
                    value = int(raw)

                    if not info["min"] <= value <= info["max"]:
                        raise ValueError("Input outside allowed range.")

                    values[feature] = value
                else:
                    if raw not in info["options"]:
                        raise ValueError("Invalid category.")

                    values[feature] = raw

            values["amount_per_month"] = (
                values["credit_amount"] /
                max(values["duration"], 1)
            )

            input_df = pd.DataFrame([values])
            prediction = int(model.predict(input_df)[0])

            classes = list(model.classes_)
            bad_class_index = classes.index(1)

            probability = round(
                float(
                    model.predict_proba(input_df)[0][bad_class_index]
                ) * 100,
                2
            )

            result = (
                "Good Credit"
                if prediction == 0
                else "Bad Credit"
            )

        except (ValueError, TypeError):
            error = "Please check your inputs and try again."

    return render_template(
        "index.html",
        metadata=metadata,
        values=values,
        result=result,
        probability=probability,
        error=error,
        model_name=artifact["model_name"]
    )


if __name__ == "__main__":
    app.run(debug=True)