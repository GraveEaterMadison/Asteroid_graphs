"""Build the static site's data from JPL APIs (never called by browsers)."""
from __future__ import annotations
import argparse, hashlib, json, logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import requests

REPO_URL = "https://github.com/GraveEaterMadison/Asteroid_graphs"
USER_AGENT = f"Asteroid-graphs-GitHub-Pages/1.0 (+{REPO_URL})"
CAD_URL = "https://ssd-api.jpl.nasa.gov/cad.api"
SENTRY_URL = "https://ssd-api.jpl.nasa.gov/sentry.api"
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
AU_KM, AU_LD = 149_597_870.7, 389.173
CACHE_TTL_SECONDS, TIMEOUT_SECONDS = 20 * 60 * 60, 45
SCOUT_URL = "https://ssd-api.jpl.nasa.gov/scout.api"
SCOUT_CACHE_TTL_SECONDS = 60 * 60
LUNAR_DISTANCE_KM = 384400.0
LOG = logging.getLogger("build_site_data")

def utc_now():
    return datetime.now(timezone.utc)

def _cache_path(cache_dir: Path, url: str, params: dict[str, Any]) -> Path:
    key = json.dumps([url, params], sort_keys=True, separators=(",", ":")).encode()
    return cache_dir / (hashlib.sha256(key).hexdigest() + ".json")

def fetch_cached_json(url, params, cache_dir, *, now=None, allow_removed=False, ttl_seconds=None):
    """Use fresh disk cache, otherwise make one synchronous JPL request."""
    now = now or utc_now()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, url, params)
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(cached["fetched_at"])
            age = (now - fetched_at).total_seconds()
            ttl = CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
            if 0 <= age < ttl:
                return cached["payload"], fetched_at.isoformat()
        except (KeyError, ValueError, OSError, json.JSONDecodeError):
            pass
    response = requests.get(url, params=params,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("JPL returned a non-JSON response for " + url)
    if payload.get("error") and not (allow_removed and payload.get("error") == "specified object removed" and payload.get("removed")):
        raise RuntimeError("JPL returned an API error for " + url + ": " + str(payload.get("error")) )
    fetched_at = now.isoformat()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"fetched_at": fetched_at, "payload": payload},
                                    ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return payload, fetched_at

def cad_records(payload):
    fields, records = payload.get("fields"), payload.get("data")
    if not isinstance(fields, list) or not isinstance(records, list):
        raise ValueError("JPL CAD response is missing its fields/data arrays")
    return [dict(zip(fields, row)) for row in records if isinstance(row, list)]

def _number(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None

def _display_approach(record):
    distance_au = _number(record.get("dist"))
    distance_min_au = _number(record.get("dist_min"))
    distance_max_au = _number(record.get("dist_max"))
    return {
        "designation": record.get("des"),
        "name": (record.get("fullname") or record.get("des") or "Unnamed object").strip(),
        "date_tdb": record.get("cd"),
        "jd_tdb": _number(record.get("jd")),
        "distance_au": distance_au,
        "distance_km": distance_au * AU_KM if distance_au is not None else None,
        "distance_lunar": distance_au * AU_LD if distance_au is not None else None,
        "distance_min_km": distance_min_au * AU_KM if distance_min_au is not None else None,
        "distance_max_km": distance_max_au * AU_KM if distance_max_au is not None else None,
        "relative_velocity_km_s": _number(record.get("v_rel")),
        "diameter_km": _number(record.get("diameter")),
        "absolute_magnitude": _number(record.get("h")),
        "diameter_estimate_km": estimated_diameter_range_km(record.get("h")),
    }

def _tdb_minus_utc_seconds(jd: float) -> float:
    """Approximate TDB−UTC using the latest known leap-second offset."""
    import math
    mean_anomaly = math.radians((357.53 + 0.9856003 * (jd - 2451545.0)) % 360.0)
    tdb_minus_tt = 0.001657 * math.sin(mean_anomaly) + 0.000022 * math.sin(2 * mean_anomaly)
    # TAI−UTC is currently 37 s. Future leap seconds are unknowable;
    # JPL also holds the latest known correction constant for future epochs.
    return 32.184 + 37.0 + tdb_minus_tt


def _utc_iso_from_tdb(parsed: datetime, jd: float) -> str:
    utc = parsed - timedelta(seconds=_tdb_minus_utc_seconds(jd))
    return utc.isoformat(timespec="milliseconds") + "Z"


def tdb_jd_to_utc(jd_value) -> str:
    """Convert JPL CAD's precise Julian Date (TDB) to an ISO UTC instant."""
    jd = _number(jd_value)
    if jd is None:
        raise ValueError("JPL CAD Julian Date is missing or invalid")
    epoch = datetime(2000, 1, 1, 12, 0, 0)
    tdb_datetime = epoch + timedelta(days=jd - 2451545.0)
    return _utc_iso_from_tdb(tdb_datetime, jd)


def tdb_to_utc(value: str) -> str:
    """Convert a JPL CAD calendar timestamp (TDB) to an ISO UTC instant.

    The minute-resolution calendar field is retained as a fallback only;
    prefer the more precise CAD Julian Date whenever it is available.
    """
    text = str(value).strip()
    parsed = None
    for pattern in ("%Y-%b-%d %H:%M:%S.%f", "%Y-%b-%d %H:%M:%S",
                    "%Y-%b-%d %H:%M", "%Y-%b-%d"):
        try:
            parsed = datetime.strptime(text, pattern)
            break
        except ValueError:
            continue
    if parsed is None:
        raise ValueError("Unsupported JPL CAD TDB date: " + text)
    jd = 2451545.0 + (parsed - datetime(2000, 1, 1, 12, 0, 0)).total_seconds() / 86400.0
    return _utc_iso_from_tdb(parsed, jd)


def estimated_diameter_range_km(absolute_magnitude):
    """Return a conservative H-based diameter range for albedo 0.05–0.25."""
    h = _number(absolute_magnitude)
    if h is None:
        return None
    # D(km) = 1329 / sqrt(p) * 10**(-H/5); lower D uses higher albedo.
    return {
        "min": 1329.0 / (0.25 ** 0.5) * 10 ** (-h / 5.0),
        "max": 1329.0 / (0.05 ** 0.5) * 10 ** (-h / 5.0),
        "albedo_min": 0.05,
        "albedo_max": 0.25,
        "method": "absolute magnitude H; assumed geometric albedo 0.05–0.25",
    }


def sentry_plain_language(payload):
    """Summarize Sentry status without turning absence into a safety claim."""
    if payload.get("error") == "specified object removed" and payload.get("removed"):
        return {
            "status": "removed",
            "label": "Removed from Sentry monitoring",
            "detail": "JPL removed Apophis from the Sentry impact-risk table on "
                      + str(payload["removed"]) + ". This is not an active Sentry risk entry.",
        }
    entries = payload.get("data")
    if isinstance(entries, list) and entries:
        return {
            "status": "listed",
            "label": "Listed in Sentry",
            "detail": "JPL currently lists one or more impact-monitoring solutions. "
                      "See the official Sentry record for probabilities and dates.",
        }
    if isinstance(entries, list):
        return {
            "status": "no_solutions",
            "label": "No current impact solutions listed",
            "detail": "JPL returned no current Sentry impact solutions for this object. "
                      "This describes the current database result, not a guarantee about all objects.",
        }
    return {
        "status": "unavailable",
        "label": "Sentry status unavailable",
        "detail": "The returned Sentry response did not contain a recognized status.",
    }


CITY_SITES = [
    {"id": "kolkata", "name": "Kolkata", "latitude": 22.5726, "longitude": 88.3639,
     "timezone": "Asia/Kolkata", "altitude_m": 9},
    {"id": "delhi", "name": "Delhi", "latitude": 28.6139, "longitude": 77.2090,
     "timezone": "Asia/Kolkata", "altitude_m": 216},
    {"id": "mumbai", "name": "Mumbai", "latitude": 19.0760, "longitude": 72.8777,
     "timezone": "Asia/Kolkata", "altitude_m": 14},
    {"id": "london", "name": "London", "latitude": 51.5072, "longitude": -0.1276,
     "timezone": "Europe/London", "altitude_m": 11},
    {"id": "new-york", "name": "New York", "latitude": 40.7128, "longitude": -74.0060,
     "timezone": "America/New_York", "altitude_m": 10},
    {"id": "tokyo", "name": "Tokyo", "latitude": 35.6762, "longitude": 139.6503,
     "timezone": "Asia/Tokyo", "altitude_m": 40},
    {"id": "sydney", "name": "Sydney", "latitude": -33.8688, "longitude": 151.2093,
     "timezone": "Australia/Sydney", "altitude_m": 58},
    {"id": "cape-town", "name": "Cape Town", "latitude": -33.9249, "longitude": 18.4241,
     "timezone": "Africa/Johannesburg", "altitude_m": 25},
]


def parse_horizons_observer(result_text):
    """Extract one Horizons CSV observer row: azimuth, elevation and APmag."""
    import csv
    import io
    if not isinstance(result_text, str) or "$$SOE" not in result_text or "$$EOE" not in result_text:
        return {"available": False, "reason": "No observer ephemeris row returned"}
    header_line = next((line for line in result_text.split("$$SOE", 1)[0].splitlines()
                        if "Azi_(a-app)" in line and "Elev_(a-app)" in line), None)
    if header_line:
        headers = [value.strip() for value in next(csv.reader([header_line], skipinitialspace=True))]
        try:
            az_index = headers.index("Azi_(a-app)")
            alt_index = headers.index("Elev_(a-app)")
        except ValueError:
            return {"available": False, "reason": "Horizons observer columns not recognized"}
        mag_index = headers.index("APmag") if "APmag" in headers else None
    else:
        az_index, alt_index, mag_index = -3, -2, -1
    block = result_text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()
    for row in csv.reader(io.StringIO(block), skipinitialspace=True):
        try:
            if len(row) < 3:
                continue
            azimuth = float(row[az_index].strip())
            altitude = float(row[alt_index].strip())
            magnitude = _number(row[mag_index].strip()) if mag_index is not None else None
            return {
                "available": True,
                "date_utc": row[0].strip(),
                "azimuth_deg": azimuth,
                "altitude_deg": altitude,
                "apparent_magnitude": magnitude,
            }
        except (ValueError, IndexError):
            continue
    return {"available": False, "reason": "Horizons observer row could not be parsed"}

def normalize_scout_summary(payload):
    """Normalize JPL Scout's unconfirmed-object summary for static display."""
    signature = payload.get("signature") if isinstance(payload, dict) else None
    if not isinstance(signature, dict) or "Scout" not in str(signature.get("source", "")):
        raise ValueError("JPL Scout response signature is not recognized")
    raw = payload.get("data", []) or []
    if not isinstance(raw, list):
        raise ValueError("JPL Scout data is not a list")
    candidates = []
    for row in raw:
        if not isinstance(row, dict) or not row.get("objectName"):
            continue
        ld = _number(row.get("caDist"))
        nobs = _number(row.get("nObs"))
        candidates.append({
            "designation": str(row["objectName"]),
            "observations": int(nobs) if nobs is not None else None,
            "observation_arc_hours": _number(row.get("arc")),
            "brightness_vmag": _number(row.get("Vmag")),
            "closest_distance_ld": ld,
            "closest_distance_km": ld * LUNAR_DISTANCE_KM if ld is not None else None,
            "uncertainty_arcmin": _number(row.get("unc")),
            "uncertainty_next_day_arcmin": _number(row.get("uncP1")),
            "last_updated_utc": row.get("lastRun"),
        })
    candidates.sort(key=lambda item: item["last_updated_utc"] or "", reverse=True)
    try:
        count = int(payload.get("count", len(candidates)))
    except (TypeError, ValueError):
        count = len(candidates)
    return {"available": True, "count": count, "candidates": candidates}


def fetch_scout_data(cache_dir: Path, *, now=None):
    payload, fetched = fetch_cached_json(SCOUT_URL, {}, cache_dir, now=now,
        ttl_seconds=SCOUT_CACHE_TTL_SECONDS)
    result = normalize_scout_summary(payload)
    result["fetched_at"] = fetched
    return result, fetched

def build_data(cache_dir: Path, *, now=None):
    """Fetch CAD, Sentry, SBDB and Horizons serially, using cached responses."""
    now = now or utc_now()
    today = now.date().isoformat()
    sources = {}
    try:
        scout, scout_fetched = fetch_scout_data(cache_dir, now=now)
        sources["scout"] = {"url": SCOUT_URL, "fetched_at": scout_fetched}
    except Exception as error:
        LOG.warning("JPL Scout data unavailable: %s", error)
        scout = {"available": False, "count": 0, "candidates": [], "fetched_at": None}
        sources["scout"] = {"url": SCOUT_URL, "fetched_at": None}
    cad, fetched = fetch_cached_json(CAD_URL, {
        "body": "Earth", "kind": "a", "date-min": today, "date-max": "+365", "sort": "date",
        "limit": 10, "fullname": "true", "diameter": "true"
    }, cache_dir, now=now)
    sources["cad_upcoming"] = {"url": CAD_URL, "fetched_at": fetched}
    next_approaches = [_display_approach(row) for row in cad_records(cad)]
    for approach in next_approaches:
        if approach["jd_tdb"] is not None:
            approach["date_utc"] = tdb_jd_to_utc(approach["jd_tdb"])
        elif approach["date_tdb"]:
            approach["date_utc"] = tdb_to_utc(approach["date_tdb"])

    birthday_cad, fetched = fetch_cached_json(CAD_URL, {
        "body": "Earth", "kind": "a", "date-min": today, "date-max": "+1825",
        "sort": "date", "limit": 1000, "fullname": "true", "diameter": "true"
    }, cache_dir, now=now)
    sources["cad_birthday_window"] = {"url": CAD_URL, "fetched_at": fetched}
    birthday_approaches = [_display_approach(row) for row in cad_records(birthday_cad)]
    for approach in birthday_approaches:
        if approach["jd_tdb"] is not None:
            approach["date_utc"] = tdb_jd_to_utc(approach["jd_tdb"])
        elif approach["date_tdb"]:
            approach["date_utc"] = tdb_to_utc(approach["date_tdb"])

    apophis_cad, fetched = fetch_cached_json(CAD_URL, {
        "des": "99942", "body": "Earth", "date-min": "2029-04-12",
        "date-max": "2029-04-15", "fullname": "true", "diameter": "true"
    }, cache_dir, now=now)
    sources["cad_apophis"] = {"url": CAD_URL, "fetched_at": fetched}
    apophis_rows = cad_records(apophis_cad)
    apophis_record = next((row for row in apophis_rows
        if str(row.get("des")) == "99942" or
        "apophis" in str(row.get("fullname", "")).lower()), None)
    if apophis_record is None:
        raise ValueError("JPL CAD did not return Apophis's 2029 Earth close approach")
    apophis_approach = _display_approach(apophis_record)
    apophis_approach["date_utc"] = (
        tdb_jd_to_utc(apophis_approach["jd_tdb"])
        if apophis_approach["jd_tdb"] is not None
        else tdb_to_utc(apophis_approach["date_tdb"])
    )

    sentry, fetched = fetch_cached_json(SENTRY_URL, {"des": "99942"}, cache_dir, now=now, allow_removed=True)
    sources["sentry"] = {"url": SENTRY_URL, "fetched_at": fetched}
    sbdb, fetched = fetch_cached_json(SBDB_URL,
        {"sstr": "99942", "phys-par": "1", "full-prec": "1"}, cache_dir, now=now)
    sources["sbdb"] = {"url": SBDB_URL, "fetched_at": fetched}
    horizons_params = {
        "format": "json", "COMMAND": "'99942'", "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES", "EPHEM_TYPE": "VECTORS", "CENTER": "'500@399'",
        "REF_PLANE": "FRAME", "VEC_TABLE": "2", "CSV_FORMAT": "YES",
        "START_TIME": "'2029-04-13 00:00'", "STOP_TIME": "'2029-04-14 00:00'",
        "STEP_SIZE": "'1 h'"
    }
    horizons, fetched = fetch_cached_json(HORIZONS_URL, horizons_params, cache_dir, now=now)
    sources["horizons"] = {"url": HORIZONS_URL, "fetched_at": fetched}
    if not horizons.get("result"):
        raise ValueError("JPL Horizons returned no Apophis vector ephemeris")

    city_views = []
    for city in CITY_SITES:
        observer_params = {
            "format": "json", "COMMAND": "'99942'", "OBJ_DATA": "NO",
            "MAKE_EPHEM": "YES", "EPHEM_TYPE": "OBSERVER", "CENTER": "coord",
            "COORD_TYPE": "GEODETIC",
            "SITE_COORD": f'"{city["longitude"]},{city["latitude"]},{city["altitude_m"] / 1000}"',
            "TLIST": f"'{apophis_approach['date_utc'].replace('T', ' ').replace('Z', '')}'",
            "TLIST_TYPE": "CAL", "TIME_TYPE": "UT", "QUANTITIES": "'4,20,23'",
            "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES", "TIME_DIGITS": "SECONDS"
        }
        observer, fetched = fetch_cached_json(HORIZONS_URL, observer_params, cache_dir, now=now)
        sources[f"horizons_{city['id']}"] = {"url": HORIZONS_URL, "fetched_at": fetched}
        city_views.append({
            **city,
            **parse_horizons_observer(observer.get("result", "")),
        })

    return {
        "schema_version": 2, "generated_at": now.isoformat(), "sources": sources,
        "apophis": {
            "designation": "99942", "name": "99942 Apophis",
            "approach": apophis_approach, "sentry": sentry,
            "sentry_summary": sentry_plain_language(sentry), "sbdb": sbdb,
            "horizons_vectors": horizons.get("result"),
            "city_views": city_views,
            "diameter_km": apophis_approach["diameter_km"],
            "size_comparison": {
                "reference": "Eiffel Tower height",
                "reference_m": 330,
                "apophis_diameter_m": (
                    apophis_approach["diameter_km"] * 1000
                    if apophis_approach["diameter_km"] is not None else None
                ),
            },
        },
        "next_approaches": next_approaches,
        "birthday_approaches": birthday_approaches,
        "scout": scout,
        "notes": {
            "cad_time_scale": "TDB",
            "utc_conversion": "TDB converted to UTC using the standard periodic TDB-TT correction and latest known TAI-UTC offset; future leap seconds are unknown",
            "distance_reference": "nominal CAD distance from Earth's centre",
            "diameter_estimate": "H-based estimate assuming geometric albedo 0.05–0.25",
            "birthday_window": "upcoming five years; limited to first 1000 CAD records",
        }
    }
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("web"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/jpl"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = build_data(args.cache_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "data.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    LOG.info("Wrote %s from %d JPL source datasets", output, len(data["sources"]))

if __name__ == "__main__":
    main()
