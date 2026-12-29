from datetime import datetime, timedelta, timezone
import pytest
from scripts import build_site_data


def sample(rows=None):
    return {"signature":{"version":"1.3","source":"NASA/JPL Scout API"},
            "count":str(len(rows or [])),"data":rows or []}


def test_scout_normalizes_observations_brightness_distance_and_uncertainty():
    result=build_site_data.normalize_scout_summary(sample([{
        "objectName":"A11TEST","nObs":7,"Vmag":"22.4","caDist":"1.5",
        "unc":"3.2","uncP1":"8.4","lastRun":"2026-12-28 11:00"}]))
    row=result["candidates"][0]
    assert result["count"]==1
    assert row["observations"]==7
    assert row["brightness_vmag"]==pytest.approx(22.4)
    assert row["closest_distance_ld"]==pytest.approx(1.5)
    assert row["closest_distance_km"]==pytest.approx(576600)
    assert row["uncertainty_arcmin"]==pytest.approx(3.2)
    assert row["uncertainty_next_day_arcmin"]==pytest.approx(8.4)


def test_scout_empty_list_is_valid():
    result=build_site_data.normalize_scout_summary(sample())
    assert result["available"] is True
    assert result["count"]==0
    assert result["candidates"]==[]


def test_scout_missing_measurements_stay_null_not_zero():
    row=build_site_data.normalize_scout_summary(sample([{"objectName":"A11NULL","nObs":2}]))["candidates"][0]
    assert row["brightness_vmag"] is None
    assert row["closest_distance_km"] is None
    assert row["uncertainty_arcmin"] is None


def test_scout_rejects_unrecognized_api_signature():
    with pytest.raises(ValueError):
        build_site_data.normalize_scout_summary({"signature":{"source":"other"},"data":[]})


def test_scout_cache_ttl_is_one_hour(monkeypatch,tmp_path):
    now=datetime(2026,12,28,12,tzinfo=timezone.utc)
    calls=[]
    class Response:
        def raise_for_status(self): pass
        def json(self): return sample()
    def fake_get(*args,**kwargs):
        calls.append(1)
        return Response()
    monkeypatch.setattr(build_site_data.requests,"get",fake_get)
    build_site_data.fetch_cached_json(build_site_data.SCOUT_URL,{},tmp_path,now=now,ttl_seconds=3600)
    build_site_data.fetch_cached_json(build_site_data.SCOUT_URL,{},tmp_path,now=now+timedelta(minutes=59),ttl_seconds=3600)
    assert len(calls)==1
    build_site_data.fetch_cached_json(build_site_data.SCOUT_URL,{},tmp_path,now=now+timedelta(minutes=61),ttl_seconds=3600)
    assert len(calls)==2
