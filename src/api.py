"""Load a trained rental-price Pipeline; no S3 calls or training during inference."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.data import FEATURES
from src.pipeline import load_pipeline


class ListingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class Prediction(BaseModel):
    prediction: float


def create_app(model_path: str | Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = model_path or os.getenv("MODEL_PATH", "artifacts/model.pkl")
        app.state.pipeline = load_pipeline(path)
        yield

    app = FastAPI(title="Rental Listing Price API", version="2.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=Prediction)
    def predict(listing: ListingFeatures, request: Request):
        frame = pd.DataFrame([listing.model_dump()], columns=FEATURES)
        return Prediction(prediction=float(request.app.state.pipeline.predict(frame)[0]))

    return app


app = create_app()
