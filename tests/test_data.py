from io import BytesIO

import pandas as pd
import pytest

from src import data


def test_s3_read_mock(raw_listings, monkeypatch):
    monkeypatch.delenv("LISTINGS_LOCAL_CSV", raising=False)
    monkeypatch.setattr(data, "s3_settings", lambda: ("test-bucket", "prepared/listings.csv"))

    class FakeS3:
        def get_object(self, **kwargs):
            assert kwargs == {"Bucket": "test-bucket", "Key": "prepared/listings.csv"}
            return {"Body": BytesIO(raw_listings.to_csv(index=False).encode())}

    monkeypatch.setattr(data, "s3_client", lambda: FakeS3())
    loaded = data.read_dataset()
    assert len(loaded) == len(raw_listings)
    assert list(loaded.columns) == list(raw_listings.columns)


def test_prepare_removes_exact_duplicates(raw_listings):
    clean = data.prepare_dataset(raw_listings)
    assert len(clean) == len(raw_listings) - 1
    assert clean[data.DATE].dtype.kind == "M"
    assert clean["beds"].isna().any()  # imputation happens inside Pipeline


def test_temporal_group_split(raw_listings):
    train, test = data.split_by_time_and_listing(data.prepare_dataset(raw_listings))
    assert train[data.DATE].max() < test[data.DATE].min()
    assert not set(train[data.ID]) & set(test[data.ID])
    assert set(test[data.ID]) == {"6", "7"}
    X, y = data.split_features_target(train)
    assert list(X.columns) == data.FEATURES
    assert len(X) == len(y)


def test_conflicting_duplicates(raw_listings):
    conflict = raw_listings.iloc[[0]].copy()
    conflict[data.TARGET] = 999.0
    with pytest.raises(ValueError, match="Conflicting"):
        data.prepare_dataset(pd.concat([raw_listings, conflict], ignore_index=True))


def test_missing_target_or_column(raw_listings):
    with pytest.raises(ValueError, match="Missing columns"):
        data.prepare_dataset(raw_listings.drop(columns=data.TARGET))
    raw_listings.loc[0, data.TARGET] = float("nan")
    with pytest.raises(ValueError, match="price"):
        data.prepare_dataset(raw_listings)
