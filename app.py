from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(title="Customer Churn Prediction API")

# Load model + columns at startup
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")


class ChurnRequest(BaseModel):
    tenure: int = Field(..., ge=0, description="Number of months the customer has been with the company")
    monthly_charges: float = Field(..., ge=0, description="Monthly charges")
    total_charges: float = Field(..., ge=0, description="Total charges")
    support_calls: int = Field(..., ge=0, description="Number of customer support calls")

    contract: str = Field(..., description='Example: "One year" or "Two year"')
    payment_method: str = Field(..., description='Example: "Debit", "Credit", "UPI"')
    internet_service: str = Field(..., description='Example: "Fiber", "No Internet"')
    tech_support: str = Field(..., description='"Yes" or "No"')
    online_security: str = Field(..., description='"Yes" or "No"')


@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running"}


@app.post("/predict")
def predict(req: ChurnRequest):
    data = req.model_dump()

    input_df = pd.DataFrame([data])

    categorical_cols = ['contract', 'payment_method', 'internet_service', 'tech_support', 'online_security']
    input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)

    # Align with training columns (fill missing columns with 0)
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

    pred = int(model.predict(input_encoded)[0])
    proba = float(model.predict_proba(input_encoded)[0][1])

    return {
        "churn_prediction": pred,
        "churn_probability": proba
    }
