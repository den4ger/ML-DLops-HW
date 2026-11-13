
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"

app = FastAPI(
    title="Airbnb Price Prediction API",
    description="API for predicting Airbnb listing prices.",
    version="1.0.0",)

model = None

class PredictionInput(BaseModel):
    latitude: float
    longitude: float
    accommodates: int = Field(gt=0)
    bathrooms: float = Field(ge=0)
    bedrooms: float = Field(ge=0)
    beds: float = Field(ge=0)
    minimum_nights: int = Field(ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.on_event("startup")
def load_model():
    global model

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)


@app.get("/")
def root():
    return {
        "message": "Airbnb Price Prediction API",
        "docs": "/docs",}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/predict")
def predict(data: PredictionInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    input_df = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_df)[0]

    return {
        "predicted_price": round(float(prediction), 2),
    }
