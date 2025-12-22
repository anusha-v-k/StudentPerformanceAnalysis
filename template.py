import os
from pathlib import Path

# Project name
PROJECT_NAME = "students_performance"

# List of files and directories to create
list_of_files = [
    f"src/{PROJECT_NAME}/__init__.py",

    f"src/{PROJECT_NAME}/components/__init__.py",
    f"src/{PROJECT_NAME}/components/data_ingestion.py",
    f"src/{PROJECT_NAME}/components/data_transformation.py",
    f"src/{PROJECT_NAME}/components/model_trainer.py",

    f"src/{PROJECT_NAME}/pipeline/__init__.py",
    f"src/{PROJECT_NAME}/pipeline/train_pipeline.py",
    f"src/{PROJECT_NAME}/pipeline/predict_pipeline.py",

    f"src/{PROJECT_NAME}/utils/__init__.py",
    f"src/{PROJECT_NAME}/utils/common.py",

    f"src/{PROJECT_NAME}/logger/__init__.py",
    f"src/{PROJECT_NAME}/logger/logging.py",

    f"src/{PROJECT_NAME}/exception/__init__.py",
    f"src/{PROJECT_NAME}/exception/exception.py",

    "notebooks/eda.ipynb",
    "artifacts/.gitkeep",

    "config.yaml",
    "requirements.txt",
    "setup.py",
    "README.md",
]

def create_project_structure():
    for filepath in list_of_files:
        filepath = Path(filepath)
        filedir, filename = filepath.parent, filepath.name

        # Create directory if not exists
        if filedir != Path("."):
            filedir.mkdir(parents=True, exist_ok=True)

        # Create file if not exists
        if not filepath.exists():
            filepath.touch()
            print(f"Created: {filepath}")
        else:
            print(f"Already exists: {filepath}")

if __name__ == "__main__":
    create_project_structure()
