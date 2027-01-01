from datetime import datetime,timezone
import pytest
from scripts import build_sky_data

def test_horizons_observer_parses_direction_altitude_and_brightness(monkeypatch,tmp_path):
 now=datetime(2026,12,28,12,tzinfo=timezone.utc);seen=[]
 payload={"result":"Date, dummy, Azi_(a-app), Elev_(a-app), APmag\n$$SOE\n2026-Dec-28 12:00, 1, 123.4, 45.6, 5.2\n$$EOE"}
 def fake(url,params,cache_dir,*,now=None):
  seen.append((url,params,cache_dir));return payload,now.isoformat()
 monkeypatch.setattr(build_sky_data.site_data,"fetch_cached_json",fake)
 row=build_sky_data.horizons_observer("301",build_sky_data.CITIES[0],"2026-12-28 12:00:00",tmp_path,now=now)
 assert row["azimuth_deg"]==pytest.approx(123.4)
 assert row["altitude_deg"]==pytest.approx(45.6)
 assert row["apparent_magnitude"]==pytest.approx(5.2)
 assert seen[0][2]==tmp_path
 assert seen[0][1]["COMMAND"]=="'301'"

def test_path_request_uses_30_minute_horizons_samples(monkeypatch,tmp_path):
 seen=[]
 payload={"result":"Date, dummy, Azi_(a-app), Elev_(a-app), APmag\n$$SOE\n2029-Apr-13 12:00, 1, 180.0, -10.0, 8.0\n2029-Apr-13 12:30, 1, 181.0, -9.0, 7.9\n$$EOE"}
 def fake(url,params,cache_dir,*,now=None):
  seen.append(params);return payload,now.isoformat()
 monkeypatch.setattr(build_sky_data.site_data,"fetch_cached_json",fake)
 result=build_sky_data.horizons_path(build_sky_data.CITIES[0],tmp_path,now=datetime(2026,12,28,tzinfo=timezone.utc))
 assert result["step_minutes"]==30
 assert len(result["points"])==2
 assert result["points"][0]["altitude_deg"]==pytest.approx(-10)
 assert result["points"][0]["apparent_magnitude"]==pytest.approx(8)
 assert seen[0]["STEP_SIZE"]=="'30 m'"
 assert "START_TIME" in seen[0] and "STOP_TIME" in seen[0]

def test_four_required_cities_have_paths(monkeypatch,tmp_path):
 monkeypatch.setattr(build_sky_data,"horizons_observer",lambda target,city,epoch,cache_dir,**kw:{"available":True,"date_utc":epoch,"azimuth_deg":10.,"altitude_deg":-1.,"apparent_magnitude":7.})
 monkeypatch.setattr(build_sky_data,"horizons_path",lambda city,cache_dir,**kw:{"step_minutes":30,"points":[{"date_utc":"2029-Apr-13 12:00:00","azimuth_deg":10.,"altitude_deg":-1.,"apparent_magnitude":7.}]})
 result=build_sky_data.build(tmp_path,now=datetime(2026,12,28,tzinfo=timezone.utc))
 cities={c["id"]:c for c in result["cities"]}
 assert {"kolkata","delhi","london","cape-town"} <= set(cities)
 assert all(cities[name]["sky_path"]["step_minutes"]==30 for name in build_sky_data.PATH_CITY_IDS)
 assert cities["cape-town"]["apophis"]["altitude_deg"]==-1
