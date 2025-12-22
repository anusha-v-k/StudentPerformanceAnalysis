from pathlib import Path
import pandas as pd
import yaml
import zipfile
from sklearn.model_selection import train_test_split
from kaggle.api.kaggle_api_extended import KaggleApi


class DataIngestion:
    def __init__(self, config_path=None):
        self.project_root = self._find_project_root()

        if config_path is None:
            self.config_path = self.project_root / "config.yaml"
        else:
            self.config_path = Path(config_path)

        self.config = self._read_config(self.config_path)
        cfg = self.config["data_ingestion"]

        self.dataset_name = cfg["kaggle"]["dataset"]

        self.raw_data_dir = self.project_root / cfg["raw_data_dir"]
        self.train_data_path = self.project_root / cfg["train_data_path"]
        self.test_data_path = self.project_root / cfg["test_data_path"]

        self.test_size = cfg["test_size"]
        self.random_state = cfg["random_state"]

        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.train_data_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _find_project_root() -> Path:
        current = Path(__file__).resolve()
        for parent in current.parents:
            if (parent / "config.yaml").exists():
                return parent
        raise FileNotFoundError("❌ config.yaml not found")

    @staticmethod
    def _read_config(path: Path) -> dict:
        with open(path, "r") as f:
            return yaml.safe_load(f)

    def _download_from_kaggle(self):
        api = KaggleApi()
        api.authenticate()

        print("⬇️ Downloading dataset from Kaggle...")
        api.dataset_download_files(
            self.dataset_name,
            path=self.raw_data_dir,
            unzip=True
        )

    def ingest_data(self):
        print("🚀 Starting data ingestion")

        # Step 1: Download dataset if raw directory is empty
        if not any(self.raw_data_dir.iterdir()):
            print("⬇️ Downloading dataset from Kaggle")
            self._download_from_kaggle()
        else:
            print("📁 Raw data already exists, skipping download")

        # Step 2: Find CSV file
        csv_files = list(self.raw_data_dir.glob("*.csv"))

        if len(csv_files) == 0:
            raise FileNotFoundError("❌ No CSV file found in raw data directory")

        dataset_path = csv_files[0]
        print(f"📄 Using dataset: {dataset_path}")

        # Step 3: Read dataset
        df = pd.read_csv(dataset_path)

        # Step 4: Train-test split
        train_df, test_df = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_state
        )

        # Step 5: Save train and test files
        train_df.to_csv(self.train_data_path, index=False)
        test_df.to_csv(self.test_data_path, index=False)

        print("✅ Data ingestion completed successfully")

        # ✅ CRITICAL: must return
        return self.train_data_path, self.test_data_path

