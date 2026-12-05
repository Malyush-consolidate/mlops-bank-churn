import os
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FEATURES = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Exited"


def s3_settings():
    load_dotenv(PROJECT_ROOT / ".env")
    return os.environ["S3_BUCKET"], os.environ["S3_KEY"]


def s3_client():
    load_dotenv(PROJECT_ROOT / ".env")
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        config=Config(s3={"addressing_style": "path"}),
    )


def read_dataset():
    bucket, key = s3_settings()
    response = s3_client().get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as body:
        frame = pd.read_csv(body)
    missing = sorted(set(FEATURES + [TARGET]) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return frame


def split_features_target(frame):
    y = frame[TARGET]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Exited must contain both binary classes and no missing labels")
    return frame[FEATURES].copy(), y.astype(int)
