from students_performance.components.data_transformation import DataTransformation
from students_performance.components.model_trainer import ModelTrainer

print("🚀 Starting Training Pipeline")

# Data Transformation
data_transformation = DataTransformation()
train_arr, test_arr, _ = data_transformation.initiate_data_transformation()

# Model Training
trainer = ModelTrainer()
trainer.train(train_arr, test_arr)

print("✅ Training Pipeline Completed")
