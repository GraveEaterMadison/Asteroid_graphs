"""Build offline Sky Finder observer positions from JPL Horizons.

This runs in GitHub Actions only. The browser consumes the generated JSON and
never contacts JPL. Directions are precomputed for the closest-approach instant.
"""
from __future__ import annotations
import argparse, csv, io, json, logging
from datetime import datetime, timezone
from pathlib import Path
import requests

URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
REPO = "https://github.com/GraveEaterMadison/Asteroid_graphs"
TIME_UTC = "2029-04-13 21:45:03.528"
CITIES = [
    {"id":"kolkata","name":"Kolkata","latitude":22.5726,"longitude":88.3639,"altitude_m":9,"timezone":"Asia/Kolkata"},
    {"id":"delhi","name":"Delhi","latitude":28.6139,"longitude":77.2090,"altitude_m":216,"timezone":"Asia/Kolkata"},
    {"id":"mumbai","name":"Mumbai","latitude":19.0760,"longitude":72.8777,"altitude_m":14,"timezone":"Asia/Kolkata"},
    {"id":"london","name":"London","latitude":51.5072,"longitude":-0.1276,"altitude_m":11,"timezone":"Europe/London"},
    {"id":"new-york","name":"New York","latitude":40.7128,"longitude":-74.0060,"altitude_m":10,"timezone":"America/New_York"},
    {"id":"tokyo","name":"Tokyo","latitude":35.6762,"longitude":139.6503,"altitude_m":40,"timezone":"Asia/Tokyo"},
    {"id":"sydney","name":"Sydney","latitude":-33.8688,"longitude":151.2093,"altitude_m":58,"timezone":"Australia/Sydney"},
]

def observer(target, city):
    params = {
        "format":"json","COMMAND":f"'{target}'","OBJ_DATA":"NO","MAKE_EPHEM":"YES",
        "EPHEM_TYPE":"OBSERVER","CENTER":"coord","COORD_TYPE":"GEODETIC",
        "SITE_COORD":f'{city["longitude"]},{city["latitude"]},{city["altitude_m"]/1000}',
        "TLIST":f"'{TIME_UTC}'","TLIST_TYPE":"CAL","TIME_TYPE":"UT",
        "QUANTITIES":"'4,20,23'" if target == "99942" else "'4'",
        "ANG_FORMAT":"DEG","CSV_FORMAT":"YES","TIME_DIGITS":"SECONDS",
    }
    response=requests.get(URL,params=params,headers={"User-Agent":f"Asteroid-graphs-Sky-Finder/1.0 (+{REPO})","Accept":"application/json"},timeout=45)
    response.raise_for_status()
    payload=response.json()
    result=payload.get("result","")
    if not isinstance(result,str) or "$$SOE" not in result or "$$EOE" not in result:
        raise RuntimeError(f"Horizons returned no observer row for {target} at {city['name']}: {payload.get('error','empty result')}")
    lines=result.split("$$SOE",1)[0].splitlines()
    header_line=next((line for line in lines if "Azi_(a-app)" in line and "Elev_(a-app)" in line),None)
    if not header_line:
        raise RuntimeError(f"Horizons observer columns were not found for {target} at {city['name']}")
    headers=[value.strip() for value in next(csv.reader([header_line],skipinitialspace=True))]
    try:
        az_index=headers.index("Azi_(a-app)")
        alt_index=headers.index("Elev_(a-app)")
    except ValueError as error:
        raise RuntimeError(f"Horizons azimuth/elevation columns were not recognized for {city['name']}: {headers}") from error
    rows=list(csv.reader(io.StringIO(result.split("$$SOE",1)[1].split("$$EOE",1)[0].strip()),skipinitialspace=True))
    for row in rows:
        try:
            az,alt=float(row[az_index]),float(row[alt_index])
            if not (0 <= az < 360 and -90 <= alt <= 90):
                continue
            return {"available":True,"azimuth_deg":az,"altitude_deg":alt,"apparent_magnitude":None,"date_utc":row[0].strip()}
        except (ValueError,IndexError):
            continue
    raise RuntimeError(f"Horizons row could not be parsed for {target} at {city['name']}")

def moon_calibration(city):
    """Find the first Moon position above the horizon during the flyby window."""
    params = {
        "format":"json","COMMAND":"'301'","OBJ_DATA":"NO","MAKE_EPHEM":"YES",
        "EPHEM_TYPE":"OBSERVER","CENTER":"coord","COORD_TYPE":"GEODETIC",
        "SITE_COORD":f'{city["longitude"]},{city["latitude"]},{city["altitude_m"]/1000}',
        "START_TIME":"'2029-04-13 18:00'","STOP_TIME":"'2029-04-14 18:00'",
        "STEP_SIZE":"'1 h'","TIME_TYPE":"UT","QUANTITIES":"'4'",
        "ANG_FORMAT":"DEG","CSV_FORMAT":"YES","TIME_DIGITS":"MINUTES",
    }
    response=requests.get(URL,params=params,headers={"User-Agent":f"Asteroid-graphs-Sky-Finder/1.0 (+{REPO})","Accept":"application/json"},timeout=45)
    response.raise_for_status()
    payload=response.json()
    result=payload.get("result","")
    if not isinstance(result,str) or "$SOE" not in result or "$EOE" not in result:
        return {"available":False,"reason":"No Moon calibration ephemeris was returned"}
    lines=result.split("$SOE",1)[0].splitlines()
    header_line=next((line for line in lines if "Azi_(a-app)" in line and "Elev_(a-app)" in line),None)
    if not header_line:
        return {"available":False,"reason":"Moon azimuth/elevation columns were not returned"}
    headers=[value.strip() for value in next(csv.reader([header_line],skipinitialspace=True))]
    try:
        az_index=headers.index("Azi_(a-app)")
        alt_index=headers.index("Elev_(a-app)")
    except ValueError:
        return {"available":False,"reason":"Moon azimuth/elevation columns could not be read"}
    rows=list(csv.reader(io.StringIO(result.split("$SOE",1)[1].split("$EOE",1)[0].strip()),skipinitialspace=True))
    for row in rows:
        try:
            az,alt=float(row[az_index]),float(row[alt_index])
            if 0 <= az < 360 and 5 <= alt <= 90:
                return {"available":True,"azimuth_deg":az,"altitude_deg":alt,"date_utc":row[0].strip()}
        except (ValueError,IndexError):
            continue
    return {"available":False,"reason":"The Moon stays too low for a useful calibration during this flyby window"}


def build():
    results=[]
    for city in CITIES:
        results.append({**city,"apophis":observer("99942",city),"moon":observer("301",city),"moon_calibration":moon_calibration(city)})
    return {"generated_at":datetime.now(timezone.utc).isoformat(),"epoch_utc":TIME_UTC+"Z","source":"JPL Horizons observer ephemeris","cities":results}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("web/sky-data.json"))
    args=parser.parse_args()
    data=build()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    logging.info("Wrote Horizons Sky Finder data for %d cities",len(data["cities"]))

if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
    main()
