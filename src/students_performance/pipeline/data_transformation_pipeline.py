from students_performance.components.data_transformation import DataTransformation

print("🚀 Starting Data Transformation Pipeline")

data_transformation = DataTransformation()
train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation()

print("✅ Data Transformation Completed")
print(f"📦 Preprocessor saved at: {preprocessor_path}")
print(f"📊 Train shape: {train_arr.shape}")
print(f"📊 Test shape: {test_arr.shape}")
