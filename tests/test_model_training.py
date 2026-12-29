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


def test_train_model_saves_only_when_save_path_is_provided(monkeypatch, tmp_path):
    import numpy as np
    from scripts import model_training

    frame = pd.DataFrame({
        "radius": np.arange(20, dtype=float),
        "target": np.arange(20, dtype=float) * 2 + 1,
    })
    saved = []
    monkeypatch.setattr(model_training.joblib, "dump", lambda model, path: saved.append(path))

    model_training.train_model(frame, "target")
    assert saved == []

    output = tmp_path / "pipeline.pkl"
    model_training.train_model(frame, "target", save_path=output)
    assert saved == [output]
