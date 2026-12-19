"""Read the course listings dataset and enforce a leakage-free temporal split."""
import os
from contextlib import closing
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"
ID = "listing_id"
DATE = "snapshot_date"
REQUIRED = [ID, DATE, *FEATURES, TARGET]


def load_settings():
    # An explicit local .env takes priority over stale VS Code terminal variables.
    # Docker excludes .env and receives its settings through the environment.
    load_dotenv(PROJECT_ROOT / ".env", override=True)


def s3_settings():
    load_settings()
    return (
        os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        os.getenv("S3_KEY", "prepared/listings.csv"),
    )


def s3_client():
    load_settings()
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def read_dataset(local_path=None):
    """Default: stream CSV directly from S3; explicit local copy is for offline checks."""
    local_path = local_path or os.getenv("LISTINGS_LOCAL_CSV")
    if local_path:
        return pd.read_csv(local_path, dtype={ID: "string"})
    bucket, key = s3_settings()
    response = s3_client().get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as body:
        return pd.read_csv(body, dtype={ID: "string"})


def prepare_dataset(frame):
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    clean = frame[REQUIRED].copy()
    clean[ID] = clean[ID].astype("string")
    clean[DATE] = pd.to_datetime(clean[DATE], errors="raise").dt.normalize()
    if clean[[ID, DATE]].isna().any().any():
        raise ValueError("Missing listing_id or snapshot_date")

    for column in NUMERIC_FEATURES + [TARGET]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
        clean[column] = clean[column].replace([np.inf, -np.inf], np.nan)
    for column in CATEGORICAL_FEATURES:
        # Keep np.nan (not pd.NA) for sklearn SimpleImputer.
        clean[column] = clean[column].astype(object).where(clean[column].notna(), np.nan)

    if clean[TARGET].isna().any() or (clean[TARGET] <= 0).any():
        raise ValueError("price must be finite, positive and non-missing")
    clean = clean.drop_duplicates()
    if clean.duplicated([ID, DATE]).any():
        raise ValueError("Conflicting rows for identical listing_id and snapshot_date")
    return clean.sort_values([DATE, ID], kind="stable").reset_index(drop=True)


def split_by_time_and_listing(frame):
    """Train: earlier dates; test: only previously unseen IDs in the newest snapshot."""
    dates = frame[DATE].sort_values().unique()
    if len(dates) < 2:
        raise ValueError("At least two snapshots are required for temporal holdout")
    cutoff = dates[-1]
    train = frame.loc[frame[DATE] < cutoff].copy()
    latest = frame.loc[frame[DATE] == cutoff].copy()
    test = latest.loc[~latest[ID].isin(train[ID])].copy()
    if train.empty or test.empty:
        raise ValueError("Empty split: newest snapshot needs previously unseen listings")
    if set(train[ID]) & set(test[ID]) or train[DATE].max() >= test[DATE].min():
        raise AssertionError("Temporal or listing_id leakage")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_features_target(frame):
    return frame[FEATURES].copy(), frame[TARGET].astype(float)
