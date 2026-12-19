import numpy as np
from fastapi.testclient import TestClient

from src.api import create_app
from src.pipeline import save_pipeline


def test_predict_without_s3(tmp_path, fitted_pipeline, split):
    _, _, X_test, _ = split
    model_path = save_pipeline(fitted_pipeline, tmp_path / "model.pkl")
    row = X_test.iloc[0]
    payload = {key: None if value != value else value for key, value in row.to_dict().items()}

    with TestClient(create_app(model_path)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert np.isclose(response.json()["prediction"], fitted_pipeline.predict(X_test.iloc[[0]])[0])
        assert client.post("/predict", json={}).status_code == 422
        assert client.post("/predict", json={**payload, "latitude": 1000}).status_code == 422
