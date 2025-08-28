from flask import Flask, render_template, request, redirect, url_for, flash
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib



app = Flask(__name__)

app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")


MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
DATA_PATH = os.path.join(os.path.dirname(__file__), "insurance.csv")


def load_or_train_model():

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        return model

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "insurance.csv not found. Place it in the project root next to app.py."
        )

    df = pd.read_csv(DATA_PATH)

    df["sex_int"] = df["sex"].map({"female": 0, "male": 1})
    df["smoker_int"] = df["smoker"].map({"no": 0, "yes": 1})
    df["region_int"] = df["region"].map(
        {"southwest": 1, "southeast": 2, "northwest": 3, "northeast": 4}
    )

    new_order = [
        "age",
        "sex_int",
        "bmi",
        "children",
        "smoker_int",
        "region_int",
        "charges",
    ]
    df = df[new_order]

    X = df.iloc[:, :-1].values
    y = df["charges"].values

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.3, random_state=1
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)
    return model


model = load_or_train_model()


def safe_int(value, field_name):

    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be an integer")


def safe_float(value, field_name):

    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a number")


def encode_sex(sex_raw: str) -> int:

    if sex_raw is None:
        raise ValueError("sex is required")
    value = sex_raw.strip().lower()
    if value == "male":
        return 1
    if value == "female":
        return 0
    raise ValueError("sex must be 'male' or 'female'")


def encode_smoker(smoker_raw: str) -> int:

    if smoker_raw is None:
        raise ValueError("smoker is required")
    value = smoker_raw.strip().lower()
    if value in ("yes", "y", "1", "true", "t"):  
        return 1
    if value in ("no", "n", "0", "false", "f"):  
        return 0
    raise ValueError("smoker must be 'yes' or 'no'")


def encode_region(region_raw: str) -> int:

    if region_raw is None:
        raise ValueError("region is required")
    value = region_raw.strip().lower()
    mapping = {
        "southwest": 1,
        "southeast": 2,
        "northwest": 3,
        "northeast": 4,
    }
    if value not in mapping:
        raise ValueError(
            "region must be one of: southwest, southeast, northwest, northeast"
        )
    return mapping[value]


def build_feature_vector(form_data) -> np.ndarray:

    age = safe_int(form_data.get("age"), "age")
    sex_int = encode_sex(form_data.get("sex"))
    bmi = safe_float(form_data.get("bmi"), "bmi")
    children = safe_int(form_data.get("children"), "children")
    smoker_int = encode_smoker(form_data.get("smoker"))
    region_int = encode_region(form_data.get("region"))

    features = np.array([[age, sex_int, bmi, children, smoker_int, region_int]])
    return features



@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():

    try:
        features = build_feature_vector(request.form)

        prediction = model.predict(features)[0]

        display_value = round(float(prediction), 2)

        return render_template(
            "index.html",
            result=display_value,
            form_values=request.form,
        )

    except Exception as exc:  
        flash(str(exc), category="error")
        return redirect(url_for("index"))


if __name__ == "__main__":

    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))


