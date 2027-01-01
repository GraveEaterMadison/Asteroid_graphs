from datetime import datetime, timezone
import pytest
from scripts import build_site_data as site_data


def test_cad_records_map_fields_convert_distance_and_estimate_size():
    payload = {"fields": ["des", "cd", "dist", "dist_min", "dist_max", "v_rel", "diameter", "h", "fullname"],
        "data": [["99942", "2029-Apr-13 21:46", "0.000254", "0.000253", "0.000255",
                  "7.42", None, "19.7", "99942 Apophis"]]}
    record = site_data._display_approach(site_data.cad_records(payload)[0])
    assert record["name"] == "99942 Apophis"
    assert record["distance_km"] == pytest.approx(0.000254 * site_data.AU_KM)
    assert record["distance_lunar"] == pytest.approx(0.000254 * site_data.AU_LD)
    assert record["diameter_km"] is None
    estimate = record["diameter_estimate_km"]
    assert estimate["min"] < estimate["max"]
    assert estimate["min"] == pytest.approx(1329 / (0.25 ** 0.5) * 10 ** (-19.7 / 5))
    assert estimate["max"] == pytest.approx(1329 / (0.05 ** 0.5) * 10 ** (-19.7 / 5))
    assert "0.05–0.25" in estimate["method"]


def test_measured_diameter_is_preserved_alongside_estimate():
    record = site_data._display_approach({"des": "x", "diameter": "0.42", "h": "20"})
    assert record["diameter_km"] == pytest.approx(0.42)
    assert record["diameter_estimate_km"] is not None


def test_tdb_to_utc_crosses_midnight_for_india_local_time():
    # JPL CAD time is TDB; the converted UTC instant is then rendered in
    # the visitor's IANA time zone by Intl.DateTimeFormat in the browser.
    utc = site_data.tdb_to_utc("2029-Apr-13 21:46")
    assert utc.startswith("2029-04-13T21:44:")
    from datetime import datetime
    instant = datetime.fromisoformat(utc.removesuffix("Z")).replace(tzinfo=timezone.utc)
    from zoneinfo import ZoneInfo
    india = instant.astimezone(ZoneInfo("Asia/Kolkata"))
    assert india.date().isoformat() == "2029-04-14"
    assert india.hour == 3


def test_precise_cad_julian_date_to_utc():
    utc = site_data.tdb_jd_to_utc("2462240.407091595")
    assert utc == "2029-04-13T21:45:03.528Z"
    from datetime import datetime
    from zoneinfo import ZoneInfo
    instant = datetime.fromisoformat(utc.replace("Z", "+00:00"))
    assert instant.astimezone(ZoneInfo("Asia/Kolkata")).date().isoformat() == "2029-04-14"


def test_tdb_to_utc_rejects_unknown_format():
    with pytest.raises(ValueError):
        site_data.tdb_to_utc("not a JPL date")


def test_horizons_observer_csv_parser():
    text = "header\n$$SOE\n2029-Apr-13 21:46, 123.4, -12.3, 245.6, 34.5, 12.7\n$$EOE\nfooter"
    parsed = site_data.parse_horizons_observer(text)
    assert parsed["available"] is True
    assert parsed["azimuth_deg"] == pytest.approx(245.6)
    assert parsed["altitude_deg"] == pytest.approx(34.5)
    assert parsed["apparent_magnitude"] == pytest.approx(12.7)


def test_horizons_observer_parser_uses_named_columns_when_csv_is_short():
    text = (
        "Date__(UT), dummy, Azi_(a-app), Elev_(a-app), APmag\n"
        "\x24\x24SOE\n"
        "2029-Apr-13 21:45:03.528, 1, 245.6, -4.5, 5.7\n"
        "\x24\x24EOE"
    )
    parsed = site_data.parse_horizons_observer(text)
    assert parsed["available"] is True
    assert parsed["date_utc"] == "2029-Apr-13 21:45:03.528"
    assert parsed["azimuth_deg"] == pytest.approx(245.6)
    assert parsed["altitude_deg"] == pytest.approx(-4.5)
    assert parsed["apparent_magnitude"] == pytest.approx(5.7)


def test_sentry_summary_does_not_claim_removed_means_zero_risk():
    summary = site_data.sentry_plain_language({
        "error": "specified object removed", "removed": "2021-02-21 08:22:28"
    })
    assert summary["status"] == "removed"
    assert "Removed from Sentry monitoring" == summary["label"]
    assert "not an active Sentry risk entry" in summary["detail"]


def test_cad_records_reject_missing_arrays():
    with pytest.raises(ValueError):
        site_data.cad_records({"count": 0})


def test_build_data_fetches_sources_serially(monkeypatch, tmp_path):
    calls = []
    now = datetime(2026, 12, 28, tzinfo=timezone.utc)
    fields = ["des", "jd", "cd", "dist", "dist_min", "dist_max", "v_rel", "diameter", "h", "fullname"]
    general = {"fields": fields, "data": [["2026 AB", None, "2027-Jan-02 00:00", "0.01", "0.009",
        "0.011", "12.0", None, "25.0", "2026 AB"]]}
    apophis = {"fields": fields, "data": [["99942", "2462240.407091595", "2029-Apr-13 21:46", "0.000254",
        "0.000253", "0.000255", "7.42", "0.34", "19.7", "99942 Apophis"]]}
    observer = {"result": "$$SOE\n2029-Apr-13 21:46, 123.4, -12.3, 245.6, 34.5, 12.7\n$$EOE"}
    payloads = {
        "upcoming": general, "birthday": general, "apophis": apophis,
        "sentry": {"signature": {"version": "2.0"}, "error": "specified object removed",
                   "removed": "2021-02-21 08:22:28"},
        "sbdb": {"object": {"fullname": "99942 Apophis"}},
        "vectors": {"result": "$$SOE\nvector data\n$$EOE"},
    }

    def fake_fetch(url, params, cache_dir, *, now=None, allow_removed=False):
        calls.append((url, params.copy()))
        if url == site_data.CAD_URL:
            if params.get("limit") == 10:
                key = "upcoming"
            elif params.get("limit") == 1000:
                key = "birthday"
            else:
                key = "apophis"
            return payloads[key], now.isoformat()
        if url == site_data.SENTRY_URL:
            assert allow_removed is True
            return payloads["sentry"], now.isoformat()
        if url == site_data.SBDB_URL:
            return payloads["sbdb"], now.isoformat()
        if params.get("EPHEM_TYPE") == "OBSERVER":
            return observer, now.isoformat()
        return payloads["vectors"], now.isoformat()

    monkeypatch.setattr(site_data, "fetch_cached_json", fake_fetch)
    result = site_data.build_data(tmp_path, now=now)

    assert [url for url, _ in calls[:6]] == [
        site_data.CAD_URL, site_data.CAD_URL, site_data.CAD_URL,
        site_data.SENTRY_URL, site_data.SBDB_URL, site_data.HORIZONS_URL,
    ]
    assert len(calls) == 6 + len(site_data.CITY_SITES)
    assert result["apophis"]["approach"]["date_utc"] == "2029-04-13T21:45:03.528Z"
    assert result["apophis"]["sentry_summary"]["status"] == "removed"
    assert len(result["apophis"]["city_views"]) == len(site_data.CITY_SITES)
    assert result["apophis"]["city_views"][0]["altitude_deg"] == pytest.approx(34.5)
    assert len(result["birthday_approaches"]) == 1
    assert result["next_approaches"][0]["diameter_estimate_km"] is not None
    assert result["apophis"]["horizons_vectors"] == "$$SOE\nvector data\n$$EOE"
    assert set(result["sources"]) >= {
        "cad_upcoming", "cad_birthday_window", "cad_apophis", "sentry", "sbdb", "horizons"
    }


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
