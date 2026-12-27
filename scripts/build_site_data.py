"""Build the static site's data from JPL APIs (never called by browsers)."""
from __future__ import annotations
import argparse, hashlib, json, logging
from datetime import datetime, timezone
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
LOG = logging.getLogger("build_site_data")

def utc_now():
    return datetime.now(timezone.utc)

def _cache_path(cache_dir: Path, url: str, params: dict[str, Any]) -> Path:
    key = json.dumps([url, params], sort_keys=True, separators=(",", ":")).encode()
    return cache_dir / (hashlib.sha256(key).hexdigest() + ".json")

def fetch_cached_json(url, params, cache_dir, *, now=None, allow_removed=False):
    """Use fresh disk cache, otherwise make one synchronous JPL request."""
    now = now or utc_now()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, url, params)
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(cached["fetched_at"])
            age = (now - fetched_at).total_seconds()
            if 0 <= age < CACHE_TTL_SECONDS:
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
        "distance_au": distance_au,
        "distance_km": distance_au * AU_KM if distance_au is not None else None,
        "distance_lunar": distance_au * AU_LD if distance_au is not None else None,
        "distance_min_km": distance_min_au * AU_KM if distance_min_au is not None else None,
        "distance_max_km": distance_max_au * AU_KM if distance_max_au is not None else None,
        "relative_velocity_km_s": _number(record.get("v_rel")),
        "diameter_km": _number(record.get("diameter")),
        "absolute_magnitude": _number(record.get("h")),
    }

def build_data(cache_dir: Path, *, now=None):
    """Fetch CAD, Sentry, SBDB and Horizons serially, using cached responses."""
    now = now or utc_now()
    today = now.date().isoformat()
    sources = {}
    cad, fetched = fetch_cached_json(CAD_URL, {
        "body": "Earth", "kind": "a", "date-min": today, "date-max": "+365", "sort": "date",
        "limit": 10, "fullname": "true", "diameter": "true"
    }, cache_dir, now=now)
    sources["cad_upcoming"] = {"url": CAD_URL, "fetched_at": fetched}
    next_approaches = [_display_approach(row) for row in cad_records(cad)]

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
    return {
        "schema_version": 1, "generated_at": now.isoformat(), "sources": sources,
        "apophis": {
            "designation": "99942", "name": "99942 Apophis",
            "approach": apophis_approach, "sentry": sentry, "sbdb": sbdb,
            "horizons_vectors": horizons.get("result")
        },
        "next_approaches": next_approaches,
        "notes": {
            "cad_time_scale": "TDB",
            "countdown_precision": "calendar date only; CAD approach time is TDB",
            "distance_reference": "nominal CAD distance from Earth's centre"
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
