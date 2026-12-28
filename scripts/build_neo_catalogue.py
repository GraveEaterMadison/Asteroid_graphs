"""Build a compact, static near-Earth asteroid orbital catalogue from JPL SBDB Query API."""
from __future__ import annotations
import argparse, json, logging, math, struct
from datetime import datetime, timezone
from pathlib import Path
import requests

API = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
FIELDS = "spkid,full_name,e,a,q,i,om,w,ma,ad,n,tp,per,H,diam,albedo,class"
PAGE_SIZE = 1000
TIMEOUT = 60
LOG = logging.getLogger("neo_catalogue")
# Fixed-width record: a,e,i,Ω,ω,M(epoch), mean motion, H, diameter (km).
RECORD = struct.Struct("<9d")

def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None

def fetch_rows(session=None, page_size=PAGE_SIZE):
    """Fetch every NEO page serially; never overlap requests."""
    session = session or requests.Session()
    offset, rows, total = 0, [], None
    while total is None or offset < total:
        params = {"sb-kind":"a", "neo":"Y", "fields":FIELDS,
                  "limit":page_size, "limit-from":offset}
        response = session.get(API, params=params, timeout=TIMEOUT,
            headers={"User-Agent":"Asteroid-graphs educational catalogue"})
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise RuntimeError("SBDB Query API: " + str(payload["error"]))
        names, data = payload.get("fields"), payload.get("data")
        if not isinstance(names,list) or not isinstance(data,list):
            raise RuntimeError("SBDB Query API response missing fields/data")
        batch = [dict(zip(names,row)) for row in data]
        if total is None:
            total = int(payload.get("count", len(batch)))
        if not batch and offset < total:
            raise RuntimeError(f"SBDB pagination stopped at {offset} of {total}")
        rows.extend(batch)
        offset += len(batch)
        LOG.info("Fetched %d / %d near-Earth asteroids", min(offset,total), total)
        if len(batch) < page_size:
            break
    return rows

def mean_anomaly_at_epoch(row, epoch_jd):
    m, n, tp = number(row.get("ma")), number(row.get("n")), number(row.get("tp"))
    if m is None or n is None:
        return None
    # SBDB orbital elements are referred to the row's epoch (Julian day).
    epoch = number(row.get("epoch"))
    if epoch is None:
        return None
    return (m + n * (epoch_jd - epoch)) % 360.0

def build_catalogue(rows, output_dir, epoch_jd=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch_jd = epoch_jd or 2461400.5
    metadata, binary = [], bytearray()
    for row in rows:
        values = [number(row.get(k)) for k in ("a","e","i","om","w")]
        ma = mean_anomaly_at_epoch(row, epoch_jd)
        motion = number(row.get("n"))
        h, diameter = number(row.get("H")), number(row.get("diam"))
        if any(v is None for v in values) or ma is None or motion is None:
            continue
        binary.extend(RECORD.pack(values[0],values[1],values[2],values[3],
                                  values[4],ma,motion,
                                  h if h is not None else math.nan,
                                  diameter if diameter is not None else math.nan))
        metadata.append({"id":str(row.get("spkid") or ""),
            "name":str(row.get("full_name") or row.get("spkid") or "Unnamed asteroid"),
            "class":row.get("class"),"H":h,"diameter_km":diameter,
            "albedo":number(row.get("albedo"))})
    (output_dir/"neo-orbits.bin").write_bytes(binary)
    (output_dir/"neo-index.json").write_text(json.dumps({
        "schema":1,"epoch_jd":epoch_jd,"record_bytes":RECORD.size,
        "count":len(metadata),"objects":metadata,
        "generated_utc":datetime.now(timezone.utc).isoformat()
    },separators=(",",":"),ensure_ascii=False)+"\n",encoding="utf-8")
    return len(metadata)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=Path("web"))
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
    rows=fetch_rows()
    count=build_catalogue(rows,args.output_dir)
    LOG.info("Wrote %d orbit records from %d SBDB rows",count,len(rows))

if __name__=="__main__":
    main()
