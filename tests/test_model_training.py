import pandas as pd
import pytest

from scripts.model_training import select_features


def test_distance_target_excludes_other_distance_units():
    frame = pd.DataFrame({
        "name": ["a", "b", "c", "d"],
        "diameter_km": [1.0, 2.0, 3.0, 4.0],
        "distance_km": [10.0, 20.0, 30.0, 40.0],
        "distance_ly": [1.0, 2.0, 3.0, 4.0],
    })
    features, target = select_features(frame, "distance_ly")
    assert list(features.columns) == ["diameter_km"]
    assert target.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_names_are_not_one_hot_encoded():
    frame = pd.DataFrame({"name": ["a", "b", "c", "d"], "radius": [1., 2., 3., 4.], "target": [2., 4., 6., 8.]})
    features, _ = select_features(frame, "target")
    assert list(features.columns) == ["radius"]


def test_target_must_exist():
    with pytest.raises(ValueError):
        select_features(pd.DataFrame({"x": [1, 2, 3]}), "missing")
