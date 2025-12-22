from flask import Flask, render_template, request
from pathlib import Path
import joblib
import pandas as pd

app = Flask(__name__)

# Resolve project root
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "artifacts/model_trainer/model.pkl"
PREPROCESSOR_PATH = PROJECT_ROOT / "artifacts/data_transformation/preprocessor.pkl"

# Load model and preprocessor
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        input_data = {
            "gender": request.form["gender"],
            "race/ethnicity": request.form["race_ethnicity"],
            "parental level of education": request.form["parental_level"],
            "lunch": request.form["lunch"],
            "test preparation course": request.form["test_prep"]
        }

        input_df = pd.DataFrame([input_data])

        transformed_data = preprocessor.transform(input_df)
        prediction = model.predict(transformed_data)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
