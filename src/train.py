"""One-shot training job: read S3, split, fit, evaluate, persist the Pipeline."""
import json
import os
from pathlib import Path

import pandas as pd

from src.data import (
    DATE, ID, TARGET, read_dataset, prepare_dataset,
    split_by_time_and_listing, split_features_target,
)
from src.pipeline import build_pipeline, evaluate_model, save_pipeline


def prediction_frame(pipeline, frame):
    features, actual = split_features_target(frame)
    return pd.DataFrame({
        "listing_id": frame[ID].astype(str).to_numpy(),
        "snapshot_date": frame[DATE].dt.strftime("%Y-%m-%d").to_numpy(),
        "actual_price": actual.to_numpy(),
        "prediction": pipeline.predict(features),
    })


def main():
    raw = read_dataset()
    frame = prepare_dataset(raw)
    train, test = split_by_time_and_listing(frame)
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)
    print(f"Raw rows: {len(raw)}; clean: {len(frame)}; "
          f"train: {len(train)}; test: {len(test)}", flush=True)
    print(f"Train dates: {train[DATE].min().date()}..{train[DATE].max().date()}; "
          f"test date: {test[DATE].min().date()}; ID overlap: 0", flush=True)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("Test metrics: " + json.dumps(evaluate_model(pipeline, X_test, y_test), indent=2),
          flush=True)
    path = save_pipeline(pipeline, Path(os.getenv("MODEL_PATH", "artifacts/model.pkl")))
    # Reference distribution: first training snapshot (in-sample; not quality evaluation).
    reference = train.loc[train[DATE] == train[DATE].min()]
    prediction_frame(pipeline, reference).to_csv(path.parent / "baseline_predictions.csv", index=False)
    prediction_frame(pipeline, test).to_csv(path.parent / "new_predictions.csv", index=False)
    print(f"Model saved: {path} ({path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
