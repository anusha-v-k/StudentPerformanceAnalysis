from students_performance.components.data_ingestion import DataIngestion

ingestion = DataIngestion()
train_path, test_path = ingestion.ingest_data()


