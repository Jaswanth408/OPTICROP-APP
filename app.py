import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/feature_order.pkl", "rb") as f:
    FEATURE_ORDER = pickle.load(f)


@app.route("/")
def home():
    return render_template("home.html", active="home")


@app.route("/about")
def about():
    return render_template("about.html", active="about")


@app.route("/findyourcrop", methods=["GET", "POST"])
def findyourcrop():
    prediction = None
    confidence = None
    alternatives = None
    form_values = None

    if request.method == "POST":
        form_values = {
            "N": float(request.form["N"]),
            "P": float(request.form["P"]),
            "K": float(request.form["K"]),
            "temperature": float(request.form["temperature"]),
            "humidity": float(request.form["humidity"]),
            "ph": float(request.form["ph"]),
            "rainfall": float(request.form["rainfall"]),
        }
        x = pd.DataFrame([[form_values[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

        pred = model.predict(x)[0]
        prediction = pred

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(x)[0]
            classes = model.classes_
            order = np.argsort(probs)[::-1]
            confidence = round(float(probs[order[0]]) * 100, 1)
            alternatives = [
                (classes[i], round(float(probs[i]) * 100, 1))
                for i in order[1:4] if probs[i] > 0.01
            ]

    return render_template(
        "findyourcrop.html",
        active="find",
        prediction=prediction,
        confidence=confidence,
        alternatives=alternatives,
        form_values=form_values,
    )


if __name__ == "__main__":
    app.run(debug=True)
