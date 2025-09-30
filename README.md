 🧠 ML-End-to-End-Breast-Cancer Project

An end-to-end machine learning project for Breast Cancer prediction, designed as a portfolio-ready R&D project. The system covers everything from data preprocessing to model training, evaluation, deployment, and a simple frontend for predictions.

✨ Features

Reproducible project structure with modular code

Data loading and preprocessing pipeline

Training & evaluation scripts with cross-validation and hyperparameter tuning

Model artifacts saved for reproducibility

Command Line Interface (CLI) for training and prediction

REST API using FastAPI for serving predictions

Simple HTML/JS frontend to interact with the API

🛠️ Tech Stack

Python 3.10+

scikit-learn – model training and evaluation

pandas, numpy – data preprocessing and manipulation

matplotlib, seaborn – visualizations

FastAPI – serving ML model as API

HTML, JavaScript – frontend

🚀 Quickstart
1. Clone the repo & install dependencies
git clone https://github.com/<your-username>/ML-End-to-End-Breast-Cancer.git
cd ML-End-to-End-Breast-Cancer
python -m venv .venv
. .venv/Scripts/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

2. Train a model

(Default dataset: Breast Cancer Wisconsin dataset from scikit-learn)

python scripts/train.py --model random_forest --output-dir artifacts/rf_default

3. Evaluate the trained model
python scripts/evaluate.py --model-path artifacts/rf_default/model.joblib

4. Predict on new samples
python scripts/predict.py --model-path artifacts/rf_default/model.joblib \
--input-csv path/to/samples.csv --output-csv predictions.csv

🌐 Run API & Frontend

Ensure a trained model exists (e.g., artifacts/rf_default/model.joblib).

Start the FastAPI server:

uvicorn server.app:app --app-dir src --reload --host 127.0.0.1 --port 8000


Open web/index.html in your browser and click Predict to get results.

📂 Project Structure
.
├─ src/ml_project/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data.py
│  ├─ features.py
│  ├─ model.py
│  └─ utils.py
├─ scripts/
│  ├─ train.py
│  ├─ evaluate.py
│  └─ predict.py
├─ notebooks/
│  └─ EDA.ipynb
├─ data/
│  └─ README.md
├─ artifacts/        # created at runtime
├─ web/              # frontend
│  └─ index.html
├─ requirements.txt
├─ .gitignore
└─ README.md

📊 Example Outputs

Training Accuracy: ~95% (varies by model/hyperparameters)

Evaluation Report: Confusion Matrix, Accuracy, Precision, Recall, F1-Score

📌 Notes

All randomness controlled using fixed seeds for reproducibility.

Default dataset avoids external downloads.

Extendable: replace dataset & adjust configs for new use cases.
