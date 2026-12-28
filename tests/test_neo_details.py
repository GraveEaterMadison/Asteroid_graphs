from datetime import datetime, timezone
import json
from scripts.build_neo_details import build_details
class Response:
    def __init__(self,payload): self.payload=payload
    def raise_for_status(self): pass
    def json(self): return self.payload
class Session:
    def __init__(self): self.calls=[]
    def get(self,url,*,params,timeout,headers):
        self.calls.append(params.copy())
        return Response({"object":{"fullname":params["des"]},"orbit":{"solution_date":"2026-12-28"},
          "phys_par":[{"name":"diameter","value":"0.3","units":"km"}],
          "ca_data":[{"cd":"2027-Jan-01","dist":"0.01"}],"discovery":{"date":"2000-01-01"},"orbit-defs":{"e":"eccentricity"}})
def write_index(path):
    path.write_text(json.dumps({"objects":[{"id":"1","pdes":"A"},{"id":"2","pdes":"B"},{"id":"3","pdes":"C"}]}),encoding="utf-8")
def test_details_are_fetched_serially_in_resumable_batches(tmp_path):
    index=tmp_path/"index.json";output=tmp_path/"details.json";cache=tmp_path/"cache";write_index(index)
    session=Session();now=datetime(2026,12,28,tzinfo=timezone.utc)
    first=build_details(index,cache,output,batch_size=2,now=now,session=session)
    assert first=={"loaded":2,"remaining":1,"fetched":2,"attempted":2}
    assert [call["des"] for call in session.calls]==["A","B"]
    assert set(json.loads(output.read_text()))=={"1","2"}
    second=build_details(index,cache,output,batch_size=2,now=now,session=session)
    assert second["loaded"]==3 and second["remaining"]==0 and second["fetched"]==1
    assert [call["des"] for call in session.calls]==["A","B","C"]
    assert json.loads(output.read_text())["3"]["discovery"]["date"]=="2000-01-01"
def test_existing_details_are_seeded_into_cache(tmp_path):
    index=tmp_path/"index.json";output=tmp_path/"details.json";cache=tmp_path/"cache";write_index(index)
    output.write_text(json.dumps({"1":{"object":{"fullname":"A"}}}),encoding="utf-8");session=Session()
    result=build_details(index,cache,output,batch_size=1,now=datetime(2026,12,28,tzinfo=timezone.utc),session=session)
    assert result["loaded"]==2 and session.calls[0]["des"]=="B" and (cache/"1.json").exists()
