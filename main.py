import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

model = joblib.load("model.joblib")   # loaded once, at startup

app = FastAPI(title="Bank Loan Prediction API", version="1.0")

class Features(BaseModel):
    age: int
    job: str         
    marital: str      
    education: str   
    default: str      
    balance: int     
    housing: str      

@app.post("/predict")
def predict(features: Features):
    row = pd.DataFrame([features.model_dump()])
    pred = model.predict(row)[0]
    return {"prediction": pred.item() if hasattr(pred, "item") else pred}