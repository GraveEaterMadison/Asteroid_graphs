from datetime import date

import pandas as pd
import pytest

from scripts import data_analysis


def asteroid(name="Test", approaches=None):
    return {
        "name": name,
        "estimated_diameter": {"kilometers": {"estimated_diameter_max": 0.2}},
        "close_approach_data": approaches,
    }


def test_asteroid_uses_lunar_distance_and_handles_empty_approaches():
    payload = [
        asteroid("with approach", [{"close_approach_date": "2030-01-01", "miss_distance": {"lunar": "2.5", "kilometers": "960000"}}]),
        asteroid("empty", []),
        asteroid("none", None),
    ]
    frame = data_analysis.process_data(payload, "asteroids")
    assert frame.loc[0, "distance_lunar"] == pytest.approx(2.5)
    assert frame.loc[0, "approach_date"] == "2030-01-01"
    assert len(frame) == 1


def test_uses_next_upcoming_approach_or_latest_past():
    approaches = [
        {"close_approach_date": "2020-01-01", "miss_distance": {"lunar": "1"}},
        {"close_approach_date": "2030-01-01", "miss_distance": {"lunar": "3"}},
        {"close_approach_date": "2029-01-01", "miss_distance": {"lunar": "2"}},
    ]
    chosen = data_analysis._selected_approach(approaches, today=date(2028, 1, 1))
    assert chosen == {"approach_date": "2029-01-01", "distance_lunar": 2.0}
    past = data_analysis._selected_approach(approaches, today=date(2031, 1, 1))
    assert past == {"approach_date": "2030-01-01", "distance_lunar": 3.0}


def test_exoplanet_parsec_conversion():
    frame = data_analysis.process_data([{"pl_name": "Planet b", "sy_dist": 10, "pl_rade": 1.2}], "exoplanets")
    assert frame.loc[0, "distance_light_years"] == pytest.approx(10 * 3.26156)


def test_fetch_data_sets_timeout_and_does_not_log_key(monkeypatch, caplog):
    class Response:
        def raise_for_status(self):
            raise data_analysis.requests.HTTPError("https://host/?api_key=SECRET")
    def fake_get(*args, **kwargs):
        assert kwargs["timeout"] == data_analysis.REQUEST_TIMEOUT
        return Response()
    monkeypatch.setattr(data_analysis.requests, "get", fake_get)
    with pytest.raises(RuntimeError):
        data_analysis.fetch_data("https://host/?api_key=SECRET")
    assert "SECRET" not in caplog.text


def test_load_exoplanets_uses_tap_query_and_mocked_response(monkeypatch):
    seen = {}
    def fake_fetch(url, *, params=None):
        seen["url"] = url
        seen["params"] = params
        return [{"pl_name": "Mock b", "sy_dist": 2, "pl_rade": 1}]
    monkeypatch.setattr(data_analysis, "fetch_data", fake_fetch)
    frame = data_analysis.load_data("exoplanets")
    assert seen["url"] == data_analysis.EXOPLANET_ENDPOINT
    assert seen["params"] == {"query": data_analysis.EXOPLANET_QUERY, "format": "json"}
    assert frame.loc[0, "distance_light_years"] == pytest.approx(2 * 3.26156)


def test_plot_handles_nonconsecutive_dataframe_indices():
    frame = pd.DataFrame({"name": ["a", "b"], "x": [1.0, 2.0], "y": [3.0, 4.0]}, index=[4, 9])
    axis = data_analysis.scatter_plot(frame, "x", "y")
    assert len(axis.collections) == 1
    import matplotlib.pyplot as plt
    plt.close(axis.figure)


def test_asteroid_scatter_labels_ten_smallest_lunar_distances():
    frame = pd.DataFrame({
        "name": [f"asteroid-{i}" for i in range(12)],
        "diameter_km": [float(i + 1) for i in range(12)],
        "distance_lunar": [float(i + 1) for i in range(12)],
    })
    axis = data_analysis.scatter_plot(frame, "diameter_km", "distance_lunar")
    assert {text.get_text() for text in axis.texts} == {f"asteroid-{i}" for i in range(10)}
    import matplotlib.pyplot as plt
    plt.close(axis.figure)
