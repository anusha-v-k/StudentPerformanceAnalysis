import yaml
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class DataTransformation:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = Path(config_path)
        self.config = self._read_config()

        # Configs
        ingestion_cfg = self.config["data_ingestion"]
        transform_cfg = self.config["data_transformation"]

        # Paths
        self.train_path = Path(ingestion_cfg["train_data_path"])
        self.test_path = Path(ingestion_cfg["test_data_path"])
        self.root_dir = Path(transform_cfg["root_dir"])
        self.preprocessor_path = Path(transform_cfg["preprocessor_path"])

        # Processed data paths
        self.processed_train_path = self.root_dir / "train_processed.csv"
        self.processed_test_path = self.root_dir / "test_processed.csv"

        # Columns
        self.numerical_columns = transform_cfg["numerical_columns"]
        self.categorical_columns = transform_cfg["categorical_columns"]

        # Ensure directories exist
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _read_config(self) -> dict:
        """Read config.yaml file"""
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def _create_average_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create average_score column and return updated df."""
        df["average_score"] = (
            df["math score"] + df["reading score"] + df["writing score"]
        ) / 3
        return df

    def _get_preprocessor(self):
        """Build preprocessor with scaling and one-hot encoding."""
        transformers = []

        if self.numerical_columns:
            numeric_pipeline = Pipeline(
                steps=[("scaler", StandardScaler())]
            )
            transformers.append(("num", numeric_pipeline, self.numerical_columns))

        if self.categorical_columns:
            categorical_pipeline = Pipeline(
                steps=[("one_hot_encoder", OneHotEncoder(handle_unknown="ignore"))]
            )
            transformers.append(("cat", categorical_pipeline, self.categorical_columns))

        preprocessor = ColumnTransformer(transformers=transformers)
        return preprocessor

    def initiate_data_transformation(self):
        """
        Execute the data transformation pipeline:
        - Create average_score
        - Drop original score columns
        - Encode categorical columns
        - Save processed train/test data and preprocessor
        """

        if not self.train_path.exists() or not self.test_path.exists():
            raise FileNotFoundError(
                "❌ Train or Test data not found. Run data ingestion first."
            )

        # Load raw data
        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)

        # Create average_score
        train_df = self._create_average_score(train_df)
        test_df = self._create_average_score(test_df)

        target_column = "average_score"

        # Drop original score columns
        score_columns = ["math score", "reading score", "writing score"]

        X_train = train_df.drop(columns=score_columns + [target_column])
        y_train = train_df[target_column]

        X_test = test_df.drop(columns=score_columns + [target_column])
        y_test = test_df[target_column]

        # Build preprocessor
        preprocessor = self._get_preprocessor()

        # Fit & transform
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)

        # 🔥 FIX 1: convert sparse → dense
        if hasattr(X_train_transformed, "toarray"):
            X_train_transformed = X_train_transformed.toarray()
            X_test_transformed = X_test_transformed.toarray()

        # 🔥 FIX 2: reshape target
        y_train = y_train.to_numpy().reshape(-1, 1)
        y_test = y_test.to_numpy().reshape(-1, 1)

        # Combine features + target
        train_arr = np.hstack((X_train_transformed, y_train))
        test_arr = np.hstack((X_test_transformed, y_test))

        # Save preprocessor
        joblib.dump(preprocessor, self.preprocessor_path)

        # Save processed data
        pd.DataFrame(train_arr).to_csv(self.processed_train_path, index=False)
        pd.DataFrame(test_arr).to_csv(self.processed_test_path, index=False)

        print(f"✅ Processed train data saved at: {self.processed_train_path}")
        print(f"✅ Processed test data saved at: {self.processed_test_path}")
        print(f"✅ Preprocessor saved at: {self.preprocessor_path}")
        print(f"📊 Train shape: {train_arr.shape}")
        print(f"📊 Test shape: {test_arr.shape}")

        return train_arr, test_arr, self.preprocessor_path

# Example usage
if __name__ == "__main__":
    print("🚀 Starting Data Transformation Pipeline")
    data_transformation = DataTransformation()
    train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation()
    print("✅ Data Transformation Completed")
    print(f"📦 Preprocessor saved at: {preprocessor_path}")
    print(f"📊 Train shape: {train_arr.shape}")
    print(f"📊 Test shape: {test_arr.shape}")
