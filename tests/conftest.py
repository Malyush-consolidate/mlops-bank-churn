import pandas as pd
import pytest

from src.data import prepare_dataset, split_by_time_and_listing, split_features_target
from src.pipeline import build_pipeline


@pytest.fixture
def raw_listings():
    def row(id_, date, price, beds=1.0, room="Entire home/apt"):
        return {
            "listing_id": str(id_), "snapshot_date": date,
            "latitude": 51.51, "longitude": -0.19, "accommodates": 2,
            "bathrooms": 1.0, "bedrooms": 1.0, "beds": beds, "minimum_nights": 2.0,
            "neighbourhood_cleansed": "Camden", "property_type": "Entire rental unit",
            "room_type": room, "price": price,
        }

    rows = [
        row(1, "2026-03-21", 100), row(2, "2026-03-21", 150, None),
        row(3, "2026-03-21", 140), row(4, "2026-06-19", 200, 2),
        row(5, "2026-06-19", 170), row(1, "2026-06-19", 120),
        row(1, "2026-09-17", 160),  # old ID must not enter test
        row(6, "2026-09-17", 190, 2),
        row(7, "2026-09-17", 130, None, "Unknown room type"),
    ]
    rows.append(rows[0].copy())  # exact duplicate
    return pd.DataFrame(rows)


@pytest.fixture
def split(raw_listings):
    train, test = split_by_time_and_listing(prepare_dataset(raw_listings))
    return (*split_features_target(train), *split_features_target(test))


@pytest.fixture
def fitted_pipeline(split):
    X_train, y_train, _, _ = split
    model = build_pipeline(n_estimators=5, max_depth=3, min_samples_leaf=1, n_jobs=1)
    return model.fit(X_train, y_train)
