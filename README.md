# Customer Churn Prediction System (End-to-End)

An end-to-end machine learning project that predicts customer churn using a tuned Random Forest model and exposes predictions via a FastAPI REST API.

## What this project does
- Cleans and preprocesses customer data
- One-hot encodes categorical features
- Uses a tuned Random Forest classifier to predict churn probability
- Serves predictions through a FastAPI endpoint
- Provides interactive API documentation via Swagger UI

## Tech Stack
Python, Pandas, Scikit-learn, FastAPI, Uvicorn, Joblib

## Run locally (Mac/Linux)

### 1) Create and activate a virtual environment
```bash
python3 -m venv env
source env/bin/activate

