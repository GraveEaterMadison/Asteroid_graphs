"""Fetch cached SBDB details in rate-limited batches and publish lazy-load chunks."""
from __future__ import annotations
import argparse, json, logging, time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests

API = "https://ssd-api.jpl.nasa.gov/sbdb.api"
TIMEOUT = 45
RETRY_DELAY = timedelta(hours=6)
MIN_REQUEST_INTERVAL = 1.0
DEFAULT_CHUNK_SIZE = 100
LOG = logging.getLogger("neo_details")
USER_AGENT = "Asteroid-graphs/1.0 (+https://github.com/GraveEaterMadison/Asteroid_graphs)"

def utc_now():
    return datetime.now(timezone.utc)

def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

def _detail_payload(payload):
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("SBDB detail response is invalid")
    if not isinstance(payload.get("object"), dict):
        raise ValueError("SBDB detail response has no object record")
    return {
        "object": payload.get("object"),
        "orbit": payload.get("orbit"),
        "phys_par": payload.get("phys_par"),
        "ca_data": payload.get("ca_data"),
        "discovery": payload.get("discovery"),
        "orbit_defs": payload.get("orbit-defs"),
    }

def _write_chunks(objects, details, output_dir, chunk_size):
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks = defaultdict(dict)
    for position, obj in enumerate(objects):
        oid = str(obj.get("id") or "")
        if oid and oid in details:
            chunks[position // chunk_size][oid] = details[oid]
    for old in output_dir.glob("[0-9][0-9][0-9][0-9].json"):
        old.unlink()
    total_bytes = 0
    for number, records in sorted(chunks.items()):
        path = output_dir / f"{number:04d}.json"
        temporary = path.with_suffix(".tmp")
        encoded = json.dumps(records, ensure_ascii=False, separators=(",", ":")) + "\n"
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)
        total_bytes += path.stat().st_size
        LOG.info("Wrote detail chunk %s: %d records, %d bytes", path.name, len(records), path.stat().st_size)
    return len(chunks), total_bytes

def build_details(index_path, cache_dir, output_dir, *, batch_size=120, chunk_size=DEFAULT_CHUNK_SIZE,
                  legacy_path=None, now=None, session=None, clock=time.monotonic, sleeper=time.sleep):
    """Fetch at most batch_size records serially; pause globally on HTTP 429/503."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    now = now or utc_now()
    session = session or requests.Session()
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    objects = index.get("objects", [])
    cache_dir = Path(cache_dir)
    output_dir = Path(output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    details = {}
    legacy = _read_json(legacy_path) if legacy_path else None
    legacy = legacy if isinstance(legacy, dict) else {}
    for obj in objects:
        oid = str(obj.get("id") or "")
        if not oid:
            continue
        path = cache_dir / (oid + ".json")
        cached = _read_json(path)
        if cached is None and oid in legacy:
            cached = legacy[oid]
            path.write_text(json.dumps(cached, ensure_ascii=False) + "\n", encoding="utf-8")
        if cached is not None:
            details[oid] = cached

    # Publish cached records as chunks before making any new JPL request.
    initial_chunks, initial_bytes = _write_chunks(objects, details, output_dir, chunk_size)
    LOG.info("Prepared %d existing detail chunks (%d bytes) before fetching new records",
             initial_chunks, initial_bytes)

    fetched = attempted = 0
    rate_limit_path = cache_dir / "_rate_limit.json"
    active_pause = _read_json(rate_limit_path)
    if active_pause:
        try:
            if datetime.fromisoformat(active_pause["retry_after"]) > now:
                LOG.warning("SBDB detail batch paused until %s after HTTP %s",
                            active_pause["retry_after"], active_pause.get("status"))
                chunks, total_bytes = _write_chunks(objects, details, output_dir, chunk_size)
                total = sum(1 for obj in objects if obj.get("id"))
                return {"loaded": len(details), "remaining": max(0, total-len(details)),
                        "fetched": 0, "attempted": 0, "chunks": chunks, "bytes": total_bytes,
                        "paused": True}
        except (KeyError, ValueError, TypeError):
            pass
        rate_limit_path.unlink(missing_ok=True)

    last_request_started = None
    for obj in objects:
        if attempted >= batch_size:
            break
        oid = str(obj.get("id") or "")
        designation = str(obj.get("pdes") or oid)
        if not oid or oid in details:
            continue
        retry_path = cache_dir / (oid + ".retry.json")
        retry = _read_json(retry_path)
        if retry:
            try:
                if datetime.fromisoformat(retry["retry_after"]) > now:
                    continue
            except (KeyError, ValueError, TypeError):
                pass

        if last_request_started is not None:
            wait = MIN_REQUEST_INTERVAL - (clock() - last_request_started)
            if wait > 0:
                sleeper(wait)
        last_request_started = clock()
        attempted += 1
        try:
            response = session.get(
                API,
                params={"des": designation, "phys-par": "1", "ca-data": "1",
                        "discovery": "1", "full-prec": "1"},
                timeout=TIMEOUT,
                headers={"User-Agent": USER_AGENT},
            )
            status = getattr(response, "status_code", 200)
            if status in (429, 503):
                rate_limit_path.write_text(json.dumps({
                    "retry_after": (now + RETRY_DELAY).isoformat(),
                    "status": status,
                }) + "\n", encoding="utf-8")
                LOG.warning("SBDB returned HTTP %d; stopping this batch and backing off until %s",
                            status, (now + RETRY_DELAY).isoformat())
                break
            response.raise_for_status()
            payload = _detail_payload(response.json())
            path = cache_dir / (oid + ".json")
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(path)
            retry_path.unlink(missing_ok=True)
            details[oid] = payload
            fetched += 1
            LOG.info("Fetched SBDB detail %s (%d in this batch)", designation, fetched)
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            retry_path.write_text(json.dumps({
                "retry_after": (now + RETRY_DELAY).isoformat(),
                "reason": type(error).__name__,
            }) + "\n", encoding="utf-8")
            LOG.warning("SBDB detail unavailable for %s; it will be retried later", designation)

    chunks, total_bytes = _write_chunks(objects, details, output_dir, chunk_size)
    total = sum(1 for obj in objects if obj.get("id"))
    remaining = max(0, total - len(details))
    paused = _read_json(rate_limit_path) is not None
    LOG.info("Detail index: %d loaded, %d not yet loaded; fetched %d this run; %d chunks, %d bytes",
             len(details), remaining, fetched, chunks, total_bytes)
    return {"loaded": len(details), "remaining": remaining, "fetched": fetched,
            "attempted": attempted, "chunks": chunks, "bytes": total_bytes, "paused": paused}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("web/neo-index.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/neo/details"))
    parser.add_argument("--output-dir", type=Path, default=Path("web/neo-details"))
    parser.add_argument("--legacy", type=Path, default=Path("web/neo-details.json"))
    parser.add_argument("--batch-size", type=int, default=120)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = build_details(args.index, args.cache_dir, args.output_dir,
                           batch_size=args.batch_size, chunk_size=args.chunk_size,
                           legacy_path=args.legacy)
    LOG.info("Completed detail batch: %s", result)

if __name__ == "__main__":
    main()
