import setuptools

# reading the readme file (fallback if missing):
try:
    with open("README.md", "r", encoding="utf-8") as f:
        long_description = f.read()
except FileNotFoundError:
    long_description = "Kidney Disease Classification from CT scans — research project comparing VGG16, ResNet50, GoogLeNet, and Custom CNN"


__version__ = "0.0.1"

REPO_NAME = "Kidney-Disease-Classification-Research"
AUTHOR_USER_NAME = "avan-codes"
SRC_REPO = "cnnClassifier"
AUTHOR_EMAIL = "pranjalsaini05858@gmail.com"


setuptools.setup(
    name=SRC_REPO,
    version=__version__,
    author=AUTHOR_USER_NAME,
    author_email=AUTHOR_EMAIL,
    description="Kidney Disease Classification from CT scans — research project comparing VGG16, ResNet50, GoogLeNet, and Custom CNN",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url=f"https://github.com/{AUTHOR_USER_NAME}/{REPO_NAME}",
    project_urls={
        "Bug Tracker": f"https://github.com/{AUTHOR_USER_NAME}/{REPO_NAME}/issues",
    },
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    python_requires=">=3.8",
    install_requires=[
        "tensorflow>=2.12.0",
        "pandas",
        "notebook",
        "numpy",
        "matplotlib",
        "seaborn",
        "python-box==6.0.2",
        "pyYAML",
        "tqdm",
        "ensure==1.0.2",
        "joblib",
        "scipy",
        "fastapi",
        "uvicorn",
        "gdown",
        "kagglehub",
    ],
)
