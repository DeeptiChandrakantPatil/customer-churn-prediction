import joblib

model = joblib.load("churn_model.pkl")
columns = joblib.load("model_columns.pkl")

print("Model loaded successfully!")
print("Model expects these features:")
print(columns)
