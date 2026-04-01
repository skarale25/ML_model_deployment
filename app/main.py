from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os


class SalaryPredictionRequest(BaseModel):
    features: dict
 
app = FastAPI()   

model_path = os.path.join('model', 'salary_prediction_model.pkl')
model = joblib.load(model_path)

print("Model loaded successfully.", model.named_steps)

# @app.post("/predict")
# def predict_salary(data: SalaryPredictionRequest):
#     input_data = data.features
#     input_df = pd.DataFrame([input_data])
#     prediction = model.predict(input_df)
#     return {"predicted_salary": prediction[0]}
    

