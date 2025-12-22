import joblib
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


class ModelTrainer:
    def __init__(self):
        self.model_path = Path("artifacts/model_trainer/model.pkl")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

    def train(self, train_arr, test_arr):
        X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
        X_test, y_test = test_arr[:, :-1], test_arr[:, -1]

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        score = r2_score(y_test, y_pred)

        joblib.dump(model, self.model_path)

        print(f"✅ Model trained")
        print(f"📦 Model saved at: {self.model_path}")
        print(f"📊 R2 Score: {score:.4f}")

        return score
