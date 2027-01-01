"""Build cached Apophis sky paths from JPL Horizons; browsers use only this file."""
from __future__ import annotations
import argparse,csv,io,json,logging
from datetime import datetime,timedelta,timezone
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import build_site_data as site_data

TIME_UTC="2029-04-13 21:45:03.528"
CITIES=[
 {"id":"kolkata","name":"Kolkata","latitude":22.5726,"longitude":88.3639,"altitude_m":9,"timezone":"Asia/Kolkata"},
 {"id":"delhi","name":"Delhi","latitude":28.6139,"longitude":77.2090,"altitude_m":216,"timezone":"Asia/Kolkata"},
 {"id":"mumbai","name":"Mumbai","latitude":19.0760,"longitude":72.8777,"altitude_m":14,"timezone":"Asia/Kolkata"},
 {"id":"london","name":"London","latitude":51.5072,"longitude":-0.1276,"altitude_m":11,"timezone":"Europe/London"},
 {"id":"new-york","name":"New York","latitude":40.7128,"longitude":-74.0060,"altitude_m":10,"timezone":"America/New_York"},
 {"id":"tokyo","name":"Tokyo","latitude":35.6762,"longitude":139.6503,"altitude_m":40,"timezone":"Asia/Tokyo"},
 {"id":"sydney","name":"Sydney","latitude":-33.8688,"longitude":151.2093,"altitude_m":58,"timezone":"Australia/Sydney"},
]
PATH_CITY_IDS={"kolkata","delhi","mumbai","london","new-york","tokyo","sydney","cape-town"}
MOON_CITY_IDS={"kolkata","delhi","mumbai"}
CITIES.append({"id":"cape-town","name":"Cape Town","latitude":-33.9249,"longitude":18.4241,"altitude_m":25,"timezone":"Africa/Johannesburg"})

def _observer_params(target,city):
 return {"format":"json","COMMAND":f"'{target}'","OBJ_DATA":"NO","MAKE_EPHEM":"YES",
  "EPHEM_TYPE":"OBSERVER","CENTER":"coord","COORD_TYPE":"GEODETIC",
  "SITE_COORD":f'"{city["longitude"]},{city["latitude"]},{city["altitude_m"]/1000}"',
  "TIME_TYPE":"UT","QUANTITIES":"'4,20,23'","ANG_FORMAT":"DEG","CSV_FORMAT":"YES",
  "TIME_DIGITS":"SECONDS"}

def _parse_rows(result,city):
 if not isinstance(result,str) or "$$SOE" not in result or "$$EOE" not in result:
  raise RuntimeError(f"Horizons returned no observer rows for {city['name']}")
 header_line=next((line for line in result.split("$$SOE",1)[0].splitlines()
  if "Azi_(a-app)" in line and "Elev_(a-app)" in line),None)
 if not header_line: raise RuntimeError(f"Horizons azimuth/elevation headers missing for {city['name']}")
 headers=[v.strip() for v in next(csv.reader([header_line],skipinitialspace=True))]
 try: az_i,alt_i=headers.index("Azi_(a-app)"),headers.index("Elev_(a-app)")
 except ValueError as error: raise RuntimeError(f"Horizons columns not recognized for {city['name']}: {headers}") from error
 mag_i=headers.index("APmag") if "APmag" in headers else None
 block=result.split("$$SOE",1)[1].split("$$EOE",1)[0].strip()
 parsed=[]
 for row in csv.reader(io.StringIO(block),skipinitialspace=True):
  try:
   az,alt=float(row[az_i]),float(row[alt_i])
   mag=float(row[mag_i]) if mag_i is not None and row[mag_i].strip() not in {"","n.a.","--"} else None
   if 0<=az<360 and -90<=alt<=90:
    parsed.append({"date_utc":row[0].strip(),"azimuth_deg":az,"altitude_deg":alt,"apparent_magnitude":mag})
  except (ValueError,IndexError): continue
 if not parsed: raise RuntimeError(f"Horizons observer rows could not be parsed for {city['name']}")
 return parsed

def horizons_observer(target,city,epoch_utc,cache_dir,*,now=None):
 params={**_observer_params(target,city),"TLIST":f"'{epoch_utc}'","TLIST_TYPE":"CAL"}
 payload,fetched=site_data.fetch_cached_json(site_data.HORIZONS_URL,params,cache_dir,now=now)
 row=_parse_rows(payload.get("result",""),city)[0]
 return {"available":True,**row,"fetched_at":fetched}

def horizons_path(city,cache_dir,*,now=None):
 epoch=datetime.strptime(TIME_UTC,"%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
 start=(epoch-timedelta(hours=12)).strftime("%Y-%m-%d %H:%M")
 stop=(epoch+timedelta(hours=12)).strftime("%Y-%m-%d %H:%M")
 params={**_observer_params("99942",city),"START_TIME":f"'{start}'","STOP_TIME":f"'{stop}'","STEP_SIZE":"'30 m'"}
 payload,fetched=site_data.fetch_cached_json(site_data.HORIZONS_URL,params,cache_dir,now=now)
 return {"step_minutes":30,"start_utc":start+"Z","stop_utc":stop+"Z","points":_parse_rows(payload.get("result",""),city),"fetched_at":fetched}

def build(cache_dir,*,now=None):
 now=(now or datetime.now(timezone.utc)).astimezone(timezone.utc)
 cities=[]
 for city in CITIES:
  apophis=horizons_observer("99942",city,TIME_UTC,cache_dir,now=now)
  entry={**city,"apophis":apophis}
  if city["id"] in PATH_CITY_IDS: entry["sky_path"]=horizons_path(city,cache_dir,now=now)
  cities.append(entry)
 moon_epoch=now.replace(minute=0,second=0,microsecond=0)
 moon_epoch_text=moon_epoch.strftime("%Y-%m-%d %H:%M:%S")
 moon_validation=[]
 for city in CITIES:
  if city["id"] in MOON_CITY_IDS:
   moon=horizons_observer("301",city,moon_epoch_text,cache_dir,now=now)
   moon_validation.append({"id":city["id"],"name":city["name"],"latitude":city["latitude"],
    "longitude":city["longitude"],"altitude_m":city["altitude_m"],"moon":moon})
 return {"generated_at":now.isoformat(),"epoch_utc":TIME_UTC+"Z",
  "source":"JPL Horizons topocentric observer ephemeris","cities":cities,
  "moon_validation":{"epoch_utc":moon_epoch.isoformat(),"cities":moon_validation},
  "path_method":"30-minute Horizons observer samples from 12 hours before to 12 hours after closest approach; UTC",
  "brightness_method":"Horizons apparent V magnitude (APmag); naked-eye visibility is only a dark-sky guide, not a guarantee."}
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--output",type=Path,default=Path("web/sky-data.json"))
 parser.add_argument("--cache-dir",type=Path,default=Path(".cache/jpl"))
 args=parser.parse_args()
 data=build(args.cache_dir)
 args.output.parent.mkdir(parents=True,exist_ok=True)
 tmp=args.output.with_suffix(".tmp")
 tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
 tmp.replace(args.output)
 logging.info("Wrote Horizons positions for %d cities and 30-minute paths for %d cities",len(data["cities"]),len(PATH_CITY_IDS))

if __name__=="__main__":
 logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
 main()
