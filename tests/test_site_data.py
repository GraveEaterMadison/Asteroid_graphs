from datetime import datetime, timezone
import pytest
from scripts import build_site_data as site_data

def test_cad_records_map_fields_and_convert_distance():
    payload = {"fields": ["des", "cd", "dist", "dist_min", "dist_max", "v_rel", "diameter", "h", "fullname"],
        "data": [["99942", "2029-Apr-13 21:46", "0.000254", "0.000253", "0.000255",
                  "7.42", "0.34", "19.7", "99942 Apophis"]]}
    record = site_data._display_approach(site_data.cad_records(payload)[0])
    assert record["name"] == "99942 Apophis"
    assert record["distance_km"] == pytest.approx(0.000254 * site_data.AU_KM)
    assert record["distance_lunar"] == pytest.approx(0.000254 * site_data.AU_LD)
    assert record["diameter_km"] == pytest.approx(0.34)

def test_cad_records_reject_missing_arrays():
    with pytest.raises(ValueError):
        site_data.cad_records({"count": 0})

def test_build_data_fetches_all_sources_serially(monkeypatch, tmp_path):
    calls = []
    now = datetime(2026, 12, 28, tzinfo=timezone.utc)
    fields = ["des", "cd", "dist", "dist_min", "dist_max", "v_rel", "diameter", "h", "fullname"]
    general = {"fields": fields, "data": [["2026 AB", "2027-Jan-02 00:00", "0.01", "0.009",
        "0.011", "12.0", None, "25.0", "2026 AB"]]}
    apophis = {"fields": fields, "data": [["99942", "2029-Apr-13 21:46", "0.000254",
        "0.000253", "0.000255", "7.42", "0.34", "19.7", "99942 Apophis"]]}
    payloads = {
        (site_data.CAD_URL, "2026-12-28"): general,
        (site_data.CAD_URL, "2029-04-12"): apophis,
        (site_data.SENTRY_URL, "sentry"): {"signature": {"version": "2.0"}, "error": "specified object removed", "removed": "2021-02-21 08:22:28"},
        (site_data.SBDB_URL, "sbdb"): {"object": {"fullname": "99942 Apophis"}},
        (site_data.HORIZONS_URL, "horizons"): {"result": "$$SOE\nvector data\n$$EOE"},
    }
    def fake_fetch(url, params, cache_dir, *, now=None, allow_removed=False):
        calls.append(url)
        if url == site_data.SENTRY_URL:
            assert allow_removed is True
        if url == site_data.CAD_URL: key = params["date-min"]
        elif url == site_data.SENTRY_URL: key = "sentry"
        elif url == site_data.SBDB_URL: key = "sbdb"
        else: key = "horizons"
        return payloads[(url, key)], now.isoformat()
    monkeypatch.setattr(site_data, "fetch_cached_json", fake_fetch)
    result = site_data.build_data(tmp_path, now=now)
    assert calls == [site_data.CAD_URL, site_data.CAD_URL, site_data.SENTRY_URL,
                     site_data.SBDB_URL, site_data.HORIZONS_URL]
    assert result["apophis"]["approach"]["distance_km"] == pytest.approx(0.000254 * site_data.AU_KM)
    assert len(result["next_approaches"]) == 1
    assert result["apophis"]["horizons_vectors"] == "$$SOE\nvector data\n$$EOE"
    assert set(result["sources"]) == {"cad_upcoming", "cad_apophis", "sentry", "sbdb", "horizons"}

def test_cache_reuses_fresh_response(monkeypatch, tmp_path):
    now = datetime(2026, 12, 28, tzinfo=timezone.utc)
    cache = site_data._cache_path(tmp_path, site_data.CAD_URL, {"x": "1"})
    tmp_path.mkdir(exist_ok=True)
    cache.write_text('{"fetched_at":"2026-12-28T00:00:00+00:00","payload":{"ok":true}}', encoding="utf-8")
    def unexpected_request(*args, **kwargs):
        raise AssertionError("Fresh cache should prevent an HTTP request")
    monkeypatch.setattr(site_data.requests, "get", unexpected_request)
    payload, fetched_at = site_data.fetch_cached_json(site_data.CAD_URL, {"x": "1"}, tmp_path, now=now)
    assert payload == {"ok": True}
    assert fetched_at == now.isoformat()


def test_sentry_removed_object_is_preserved_as_official_status(monkeypatch, tmp_path):
    now = datetime(2026, 12, 28, tzinfo=timezone.utc)
    payload = {
        "signature": {"version": "2.0"},
        "error": "specified object removed",
        "removed": "2021-02-21 08:22:28",
    }
    seen = {}
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return payload
    def fake_get(url, *, params, headers, timeout):
        seen.update(url=url, params=params, headers=headers, timeout=timeout)
        return Response()
    monkeypatch.setattr(site_data.requests, "get", fake_get)
    result, fetched = site_data.fetch_cached_json(
        site_data.SENTRY_URL, {"des": "99942"}, tmp_path, now=now, allow_removed=True
    )
    assert result == payload
    assert result["removed"] == "2021-02-21 08:22:28"
    assert "GraveEaterMadison/Asteroid_graphs" in seen["headers"]["User-Agent"]
    assert seen["timeout"] == site_data.TIMEOUT_SECONDS
