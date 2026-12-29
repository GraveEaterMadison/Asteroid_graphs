"""Fetch full SBDB details in small, resumable serial batches."""
from __future__ import annotations
import argparse, json, logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
API="https://ssd-api.jpl.nasa.gov/sbdb.api"
TIMEOUT=45
RETRY_DELAY=timedelta(hours=6)
LOG=logging.getLogger("neo_details")
def utc_now(): return datetime.now(timezone.utc)
def _read_json(path):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError): return None
def _detail_payload(payload):
    if not isinstance(payload,dict) or payload.get("error"): raise ValueError("SBDB detail response is invalid")
    if not isinstance(payload.get("object"),dict): raise ValueError("SBDB detail response has no object record")
    return {"object":payload.get("object"),"orbit":payload.get("orbit"),"phys_par":payload.get("phys_par"),
            "ca_data":payload.get("ca_data"),"discovery":payload.get("discovery"),"orbit_defs":payload.get("orbit-defs")}
def build_details(index_path,cache_dir,output_path,*,batch_size=20,now=None,session=None):
    """Merge cached records and fetch at most batch_size missing records serially."""
    if batch_size<1: raise ValueError("batch_size must be at least 1")
    now=now or utc_now();session=session or requests.Session()
    index=json.loads(Path(index_path).read_text(encoding="utf-8"));objects=index.get("objects",[])
    cache_dir=Path(cache_dir);output_path=Path(output_path);cache_dir.mkdir(parents=True,exist_ok=True)
    existing=_read_json(output_path) or {};details={}
    for obj in objects:
        oid=str(obj.get("id") or "")
        if not oid: continue
        path=cache_dir/(oid+".json");cached=_read_json(path)
        if cached is None and oid in existing:
            cached=existing[oid];path.write_text(json.dumps(cached,ensure_ascii=False)+"\n",encoding="utf-8")
        if cached is not None: details[oid]=cached
    attempted=fetched=0
    for obj in objects:
        if attempted>=batch_size: break
        oid=str(obj.get("id") or "");designation=str(obj.get("pdes") or oid)
        if not oid or oid in details: continue
        retry_path=cache_dir/(oid+".retry.json");retry=_read_json(retry_path)
        if retry:
            try:
                if datetime.fromisoformat(retry["retry_after"])>now: continue
            except (KeyError,ValueError,TypeError): pass
        attempted+=1
        try:
            response=session.get(API,params={"des":designation,"phys-par":"1","ca-data":"1","discovery":"1","full-prec":"1"},
                timeout=TIMEOUT,headers={"User-Agent":"Asteroid-graphs/1.0 (+https://github.com/GraveEaterMadison/Asteroid_graphs)"})
            response.raise_for_status();payload=_detail_payload(response.json())
            path=cache_dir/(oid+".json");tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload,ensure_ascii=False)+"\n",encoding="utf-8");tmp.replace(path)
            retry_path.unlink(missing_ok=True);details[oid]=payload;fetched+=1
            LOG.info("Fetched SBDB detail %s (%d in this batch)",designation,fetched)
        except (requests.RequestException,ValueError,KeyError,TypeError) as error:
            retry_path.write_text(json.dumps({"retry_after":(now+RETRY_DELAY).isoformat(),"reason":type(error).__name__})+"\n",encoding="utf-8")
            LOG.warning("SBDB detail unavailable for %s; it will be retried later",designation)
    output_path.parent.mkdir(parents=True,exist_ok=True);tmp=output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(details,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8");tmp.replace(output_path)
    total=sum(1 for o in objects if o.get("id"));remaining=max(0,total-len(details))
    LOG.info("Detail index: %d loaded, %d not yet loaded; fetched %d this run",len(details),remaining,fetched)
    return {"loaded":len(details),"remaining":remaining,"fetched":fetched,"attempted":attempted}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--index",type=Path,default=Path("web/neo-index.json"))
    p.add_argument("--cache-dir",type=Path,default=Path(".cache/neo/details"));p.add_argument("--output",type=Path,default=Path("web/neo-details.json"))
    p.add_argument("--batch-size",type=int,default=20);a=p.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
    LOG.info("Completed detail batch: %s",build_details(a.index,a.cache_dir,a.output,batch_size=a.batch_size))
if __name__=="__main__": main()
