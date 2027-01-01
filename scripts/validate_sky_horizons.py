"""Compare the Sky Finder's cached topocentric snapshots with the site Horizons data."""
import json
from datetime import datetime,timezone
from pathlib import Path

CITIES=("kolkata","delhi","london","cape-town")

def parse_time(value):
 text=str(value).strip().replace(" UTC","")
 for fmt in ("%Y-%b-%d %H:%M:%S.%f","%Y-%b-%d %H:%M:%S","%Y-%b-%d %H:%M"):
  try:return datetime.strptime(text,fmt).replace(tzinfo=timezone.utc)
  except ValueError:pass
 return datetime.fromisoformat(text.replace("Z","+00:00"))

def signed_angle(a,b):
 return (a-b+180)%360-180

def main():
 root=Path("web")
 site=json.loads((root/"data.json").read_text())
 sky=json.loads((root/"sky-data.json").read_text())
 base={c["id"]:c for c in site["apophis"]["city_views"]}
 finder={c["id"]:c for c in sky["cities"]}
 print("| City | Δ time | Δ azimuth | Δ altitude | Δ V mag | Altitude | V mag | Visibility at closest approach |")
 print("|---|---:|---:|---:|---:|---:|---:|---|")
 for name in CITIES:
  a=base[name];b=finder[name]["apophis"]
  dt=abs((parse_time(a["date_utc"])-parse_time(b["date_utc"])).total_seconds())
  da=abs(signed_angle(float(a["azimuth_deg"]),float(b["azimuth_deg"])))
  dh=abs(float(a["altitude_deg"])-float(b["altitude_deg"]))
  ma=a.get("apparent_magnitude");mb=b.get("apparent_magnitude")
  dm=abs(float(ma)-float(mb)) if ma is not None and mb is not None else None
  altitude=float(b["altitude_deg"])
  if altitude<0: visibility="below horizon — not visible"
  elif mb is None: visibility="brightness unavailable"
  elif float(mb)>6: visibility="above horizon, not naked-eye visible"
  else: visibility="above horizon, potentially naked-eye visible in dark skies"
  mag="not reported" if mb is None else f"{float(mb):.2f}"
  delta_mag="not available" if dm is None else f"{dm:.3f} mag"
  print(f"| {finder[name]['name']} | {dt:.3f} s | {da:.4f}° | {dh:.4f}° | {delta_mag} | {altitude:.2f}° | {mag} | {visibility} |")
  if dt>1 or da>0.05 or dh>0.05 or (dm is not None and dm>0.05):
   raise SystemExit(f"Horizons validation tolerance exceeded for {name}")
  if len(finder[name].get("sky_path",{}).get("points",[]))<40:
   raise SystemExit(f"Sky path incomplete for {name}")
 print("\nAll four city snapshots agree with the independent site Horizons snapshots within 1 s and 0.05° / 0.05 mag.")
 for name in CITIES:
  c=finder[name];p=c["sky_path"]["points"]
  below=sum(1 for x in p if x["altitude_deg"]<0)
  above=sum(1 for x in p if x["altitude_deg"]>=0)
  bright=sum(1 for x in p if x["altitude_deg"]>=0 and x.get("apparent_magnitude") is not None and x["apparent_magnitude"]<=6)
  print(f"{c['name']}: {below} samples below horizon; {above} above; {bright} above-horizon samples at V≤6.")
if __name__=="__main__":main()
