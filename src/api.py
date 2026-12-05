"""Serve the trained churn pipeline without training or S3 access."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.data import FEATURES
from src.pipeline import load_pipeline


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    CreditScore: int = Field(ge=0)
    Age: int = Field(ge=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)
    Geography: str = Field(min_length=1)
    Gender: str = Field(min_length=1)


class Prediction(BaseModel):
    prediction: int
    churn_probability: float


def create_app(model_path: str | Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = model_path or os.getenv("MODEL_PATH", "artifacts/model.pkl")
        app.state.pipeline = load_pipeline(path)
        yield

    app = FastAPI(title="Bank Customer Churn API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=Prediction)
    def predict(customer: CustomerFeatures, request: Request):
        frame = pd.DataFrame([customer.model_dump()], columns=FEATURES)
        pipeline = request.app.state.pipeline
        prediction = int(pipeline.predict(frame)[0])
        positive_index = list(pipeline.classes_).index(1)
        probability = float(pipeline.predict_proba(frame)[0, positive_index])
        return Prediction(prediction=prediction, churn_probability=probability)

    return app


app = create_app()
