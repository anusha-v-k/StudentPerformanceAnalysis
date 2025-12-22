from setuptools import setup, find_packages
from typing import List


PROJECT_NAME = "students-performance-analysis"
VERSION = "0.0.1"
AUTHOR = "Anusha V K"
AUTHOR_EMAIL = "anusha@example.com"
DESCRIPTION = "End-to-End Machine Learning project for Students Performance Analysis"


def get_requirements(file_path: str) -> List[str]:
    """
    Reads requirements from requirements.txt
    """
    requirements = []
    with open(file_path) as file:
        requirements = file.readlines()
        requirements = [req.strip() for req in requirements]

        if "-e ." in requirements:
            requirements.remove("-e .")

    return requirements


setup(
    name=PROJECT_NAME,
    version=VERSION,
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    description=DESCRIPTION,
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=get_requirements("requirements.txt"),
    python_requires=">=3.9",
)
