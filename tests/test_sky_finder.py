from datetime import datetime,timezone
import pytest
from scripts import build_sky_data

def test_sky_horizons_request_uses_shared_cache(monkeypatch,tmp_path):
 now=datetime(2026,12,28,12,tzinfo=timezone.utc);seen=[]
 payload={"result":"Date, dummy, Azi_(a-app), Elev_(a-app), APmag\n$$SOE\n2026-Dec-28 12:00, 1, 123.4, 45.6, 0\n$$EOE"}
 def fake(url,params,cache_dir,*,now=None):
  seen.append((url,params,cache_dir));return payload,now.isoformat()
 monkeypatch.setattr(build_sky_data.site_data,"fetch_cached_json",fake)
 row=build_sky_data.horizons_observer("301",build_sky_data.CITIES[0],"2026-12-28 12:00:00",tmp_path,now=now)
 assert row["azimuth_deg"]==pytest.approx(123.4)
 assert row["altitude_deg"]==pytest.approx(45.6)
 assert seen[0][2]==tmp_path
 assert seen[0][1]["COMMAND"]=="'301'"

def test_build_includes_three_horizons_moon_validation_sites(monkeypatch,tmp_path):
 now=datetime(2026,12,28,12,34,tzinfo=timezone.utc);calls=[]
 def fake(target,city,epoch,cache_dir,*,now=None):
  calls.append((target,city["id"],epoch))
  return {"available":True,"azimuth_deg":100.0,"altitude_deg":20.0,"date_utc":epoch}
 monkeypatch.setattr(build_sky_data,"horizons_observer",fake)
 result=build_sky_data.build(tmp_path,now=now)
 refs=result["moon_validation"]["cities"]
 assert [x["id"] for x in refs]==["kolkata","delhi","mumbai"]
 assert all(x["moon"]["available"] for x in refs)
 assert result["moon_validation"]["epoch_utc"]=="2026-12-28T12:00:00+00:00"
 assert len([x for x in calls if x[0]=="301"])==3
