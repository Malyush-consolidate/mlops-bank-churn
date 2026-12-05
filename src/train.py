"""One-shot training job: read S3, fit, evaluate, persist the pipeline."""
import json
import os
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data import read_dataset, split_features_target
from src.pipeline import RANDOM_STATE, build_pipeline, evaluate_model, save_pipeline


def main():
    frame = read_dataset()
    X, y = split_features_target(frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    print(f"Dataset: {len(frame)} rows; train: {len(X_train)}; test: {len(X_test)}", flush=True)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)
    print("Test metrics: " + json.dumps(metrics, indent=2), flush=True)
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    # Publish only a complete artifact, even if a previous model exists.
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_pipeline(pipeline, temporary)
    temporary.replace(path)
    print(f"Model saved: {path} ({path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
