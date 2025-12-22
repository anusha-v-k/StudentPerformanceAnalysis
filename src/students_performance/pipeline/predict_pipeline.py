from pathlib import Path
import joblib
import pandas as pd

class PredictPipeline:
    def __init__(self):
        # Project root = go up from this file
        self.project_root = Path(__file__).resolve().parents[3]

        self.model_path = self.project_root / "artifacts/model_trainer/model.pkl"
        self.preprocessor_path = (
            self.project_root / "artifacts/data_transformation/preprocessor.pkl"
        )

        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ Trained model not found at {self.model_path}")

        if not self.preprocessor_path.exists():
            raise FileNotFoundError(f"❌ Preprocessor not found at {self.preprocessor_path}")

        self.model = joblib.load(self.model_path)
        self.preprocessor = joblib.load(self.preprocessor_path)

    def predict(self, input_dict: dict):
        df = pd.DataFrame([input_dict])
        transformed = self.preprocessor.transform(df)
        prediction = self.model.predict(transformed)
        return prediction[0]
