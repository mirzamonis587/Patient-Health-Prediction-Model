import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier
from flask import Flask, render_template, redirect, request
import os

app = Flask(__name__)

model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')


@app.route("/predict", methods=["POST"])
def predict():

    admission_status = request.form['admission_status']

    data = [
        float(request.form['age']),
        float(request.form['gender']),
        float(request.form['heart_rate']),
        float(request.form['systolic_bp']),
        float(request.form['diastolic_bp']),
        float(request.form['respiratory_rate']),
        float(request.form['temperature_c']),
        float(request.form['spo2']),
        float(request.form['wbc_count']),
        float(request.form['hemoglobin']),
        float(request.form['platelets']),  
        float(request.form['creatinine']),
        float(request.form['blood_urea']),
        float(request.form['lactate']),
        float(request.form['shock_index'])
    ]

    import numpy as np
    final_input = np.array([data])

    pred = model.predict(final_input)[0]

    if admission_status == 'admitted':
        if pred == 1:
            result = "The patient is normal, no need to worry"
        elif pred == 2:
            result = "The patient needs attention and regular care"
        else:
            result = "The patient is in critical situation and has less chances of survival"
    elif admission_status == 'not_admitted':
        if pred == 1:
            result = "The patient is normal, no need to admit"
        elif pred == 2:
            result = "The patient needs proper doctor's consult and regular follow up"
        else:
            result = "The patient needs to be admitted urgently and treatment should be started"
    return render_template("index.html", prediction_text=result)
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 10000)))