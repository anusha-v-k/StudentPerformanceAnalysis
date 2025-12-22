# 🎓 Students Performance Analysis

An end-to-end **Machine Learning project** that analyzes students' academic performance and predicts scores based on various features such as gender, parental education, test preparation, and more.

---

## 📌 Project Overview

This project demonstrates a complete **Machine Learning lifecycle**, including:

* Data ingestion
* Data validation
* Data transformation
* Model training & evaluation
* Model persistence
* Prediction pipeline

The goal is to **predict students' performance scores** and analyze key factors affecting academic outcomes.

---

## 🗂 Project Structure

```text
Students-Performance/
│
├── artifacts/                  # Generated models, datasets, and reports
├── notebooks/                  # Jupyter notebooks for EDA
├── src/
│   └── students_performance/
│       ├── __init__.py
│       ├── components/         # Data ingestion, transformation, training
│       │    └──__init__.py
│       │    └── data  
│       │ 
│       ├── pipeline/           # Training & prediction pipelines
│       ├── utils/              # Utility functions
│       ├── logger/             # Logging configuration
│       └── exception/          # Custom exception handling
│
├── setup.py
├── requirements.txt
├── README.md
└── config.yaml                 # Project configuration
```

---

## 📊 Dataset

* **Source:** Kaggle – Students Performance Dataset
* **Description:** Contains demographic and academic details of students
* **Features include:**

  * Gender
  * Race/Ethnicity
  * Parental level of education
  * Lunch type
  * Test preparation course
* **Target variables:**

  * Math score
  * Reading score
  * Writing score

---

## ⚙️ Tech Stack

* **Programming Language:** Python 3.10+
* **Libraries:**

  * NumPy
  * Pandas
  * Scikit-learn
  * Matplotlib
  * Seaborn
  * PyYAML
* **Tools:**

  * Kaggle API
  * Virtual Environment
  * Git

---

## 🚀 Setup Instructions

### 1️⃣ Clone the repository

```bash
git clone <repository-url>
cd Students-Performance
```

### 2️⃣ Create and activate virtual environment

```bash
python -m venv demoenv
# Windows
demoenv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

---

## 🔄 Workflow

1. **Data Ingestion**

   * Downloads dataset from Kaggle
   * Splits data into train and test sets

2. **Data Transformation**

   * Handles missing values
   * Encodes categorical variables
   * Scales numerical features

3. **Model Training**

   * Linear Regression
   * Lasso / Ridge Regression
   * Random Forest Regressor
   * XGBoost (optional)

4. **Model Evaluation**

   * R² Score
   * MAE, MSE, RMSE

5. **Prediction Pipeline**

   * Accepts new student input data
   * Returns predicted scores

---

## 📈 Model Evaluation Metrics

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* R² Score

---

## 🧪 Example Prediction

```python
data = {
    "gender": "female",
    "race_ethnicity": "group B",
    "parental_level_of_education": "bachelor's degree",
    "lunch": "standard",
    "test_preparation_course": "completed"
}

prediction = predict_pipeline.predict(data)
print(prediction)
```

---

## 📝 Logging & Exception Handling

* Centralized logging using Python's `logging` module
* Custom exception handling for easier debugging and traceability

---

## 🔮 Future Enhancements

* Model deployment using Flask or FastAPI
* CI/CD pipeline integration
* Dockerization
* Model monitoring and retraining
* Web-based user interface

---

## 👩‍💻 Author

**Anusha V K**
Machine Learning & Data Science Enthusiast

---

## 📜 License

This project is licensed under the **MIT License**.
