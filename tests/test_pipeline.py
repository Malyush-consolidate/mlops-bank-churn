import numpy as np

from src.data import NUMERIC_FEATURES
from src.pipeline import evaluate_model, load_pipeline, save_pipeline


def test_transform_and_predictions(fitted_pipeline, split):
    X_train, _, X_test, y_test = split
    pre = fitted_pipeline.named_steps["preprocessor"]
    transformed = pre.transform(X_test)
    assert transformed.shape[0] == len(X_test)
    matrix = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert np.isfinite(matrix).all()
    medians = pre.named_transformers_["numeric"].statistics_
    np.testing.assert_allclose(medians, X_train[NUMERIC_FEATURES].median().to_numpy())
    assert fitted_pipeline.predict(X_test).shape == (len(y_test),)
    assert np.isfinite(fitted_pipeline.predict(X_test)).all()
    assert set(evaluate_model(fitted_pipeline, X_test, y_test)) == {"mae", "rmse", "r2"}


def test_pickle_roundtrip(tmp_path, fitted_pipeline, split):
    _, _, X_test, _ = split
    path = save_pipeline(fitted_pipeline, tmp_path / "model.pkl")
    restored = load_pipeline(path)
    np.testing.assert_allclose(restored.predict(X_test),
                               fitted_pipeline.predict(X_test), rtol=1e-12, atol=1e-10)
