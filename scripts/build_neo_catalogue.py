"""Build a compact, weekly near-Earth asteroid catalogue from JPL SBDB Query API."""
from __future__ import annotations
import argparse, json, logging, math, shutil, struct
from datetime import datetime, timezone, timedelta
from pathlib import Path
import requests

API="https://ssd-api.jpl.nasa.gov/sbdb_query.api"
FIELDS="spkid,pdes,full_name,epoch,e,a,q,i,om,w,ma,ad,n,tp,per,neo,pha,moid,orbit_id,equinox,sigma_e,sigma_a,sigma_q,sigma_i,sigma_om,sigma_w,sigma_tp,sigma_ma,sigma_per,sigma_n,sigma_ad,soln_date,producer,data_arc,first_obs,last_obs,n_obs_used,condition_code,rms,H,G,H_sigma,diameter,diameter_sigma,extent,GM,density,rot_per,pole,albedo,BV,UB,IR,spec_T,spec_B,class"
PAGE_SIZE=1000
RECORD=struct.Struct("<9d")
LOG=logging.getLogger("neo_catalogue")

def number(value):
    try:
        x=float(value)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def fetch_rows(session=None,page_size=PAGE_SIZE):
    """Serial pagination: the next request starts only after the prior page completes."""
    session=session or requests.Session()
    offset,rows,total=0,[],None
    while total is None or offset<total:
        response=session.get(API,params={"sb-kind":"a","sb-group":"neo","fields":FIELDS,
            "limit":page_size,"limit-from":offset},timeout=60,
            headers={"User-Agent":"Asteroid-graphs/1.0 (+https://github.com/GraveEaterMadison/Asteroid_graphs)"})
        if not response.ok:
            raise RuntimeError(f"SBDB Query API HTTP {response.status_code}: {response.text[:1000]}")
        payload=response.json()
        if payload.get("error"): raise RuntimeError("SBDB Query API: "+str(payload["error"]))
        fields,data=payload.get("fields"),payload.get("data")
        if not isinstance(fields,list) or not isinstance(data,list):
            raise RuntimeError("SBDB Query API response missing fields/data")
        batch=[dict(zip(fields,row)) for row in data]
        if total is None: total=int(payload.get("count",len(batch)))
        if not batch and offset<total: raise RuntimeError(f"SBDB pagination stopped at {offset} of {total}")
        rows.extend(batch);offset+=len(batch)
        LOG.info("Fetched %d / %d near-Earth asteroids",min(offset,total),total)
        if len(batch)<page_size: break
    return rows

def build_catalogue(rows,output_dir,epoch_jd):
    output_dir.mkdir(parents=True,exist_ok=True)
    metadata,binary=[],bytearray()
    for row in rows:
        vals=[number(row.get(k)) for k in ("a","e","i","om","w","ma","n")]
        epoch=number(row.get("epoch"))
        if any(v is None for v in vals) or epoch is None: continue
        vals[5]=(vals[5]+vals[6]*(epoch_jd-epoch))%360
        h,diam=number(row.get("H")),number(row.get("diameter"))
        binary.extend(RECORD.pack(*vals,h if h is not None else math.nan,
                                  diam if diam is not None else math.nan))
        metadata.append({"id":str(row.get("spkid") or ""),
          "name":str(row.get("full_name") or row.get("spkid") or "Unnamed asteroid"),"diameter_km":diam,
          **{key:(number(row.get(key)) if key in {"e","a","q","i","om","w","ma","ad","n","tp","per","moid","sigma_e","sigma_a","sigma_q","sigma_i","sigma_om","sigma_w","sigma_tp","sigma_ma","sigma_per","sigma_n","sigma_ad","data_arc","rms","H","G","H_sigma","diameter","diameter_sigma","GM","density","rot_per","albedo","BV","UB","IR"} else row.get(key))
             for key in ("class","pdes","neo","pha","orbit_id","equinox","soln_date","producer","first_obs","last_obs","n_obs_used","condition_code","extent","pole","spec_T","spec_B","e","a","q","i","om","w","ma","ad","n","tp","per","moid","sigma_e","sigma_a","sigma_q","sigma_i","sigma_om","sigma_w","sigma_tp","sigma_ma","sigma_per","sigma_n","sigma_ad","data_arc","rms","H","G","H_sigma","diameter","diameter_sigma","GM","density","rot_per","albedo","BV","UB","IR")}})
    (output_dir/"neo-orbits.bin").write_bytes(binary)
    (output_dir/"neo-index.json").write_text(json.dumps({"schema":4,"epoch_jd":epoch_jd,
      "record_bytes":RECORD.size,"count":len(metadata),"objects":metadata,
      "generated_utc":datetime.now(timezone.utc).isoformat()},
      separators=(",",":"),ensure_ascii=False)+"\n",encoding="utf-8")
    return len(metadata)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=Path("web"))
    parser.add_argument("--cache-dir",type=Path,default=Path(".cache/neo"))
    parser.add_argument("--force",action="store_true")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
    args.cache_dir.mkdir(parents=True,exist_ok=True)
    meta=args.cache_dir/"neo-index.json";blob=args.cache_dir/"neo-orbits.bin"
    fresh=False
    if not args.force and meta.exists() and blob.exists():
        try:
            cached=json.loads(meta.read_text())
            stamp=datetime.fromisoformat(cached["generated_utc"])
            fresh=cached.get("schema")==4 and datetime.now(timezone.utc)-stamp<timedelta(days=7)
        except (ValueError,KeyError,json.JSONDecodeError): fresh=False
    if not fresh:
        rows=fetch_rows()
        epoch_jd=2440587.5+(datetime.now(timezone.utc).timestamp()/86400)
        count=build_catalogue(rows,args.cache_dir,epoch_jd)
        LOG.info("Refreshed %d orbital records from %d SBDB rows",count,len(rows))
    else: LOG.info("Using SBDB catalogue cache younger than seven days")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    shutil.copy2(meta,args.output_dir/"neo-index.json")
    shutil.copy2(blob,args.output_dir/"neo-orbits.bin")

if __name__=="__main__": main()
