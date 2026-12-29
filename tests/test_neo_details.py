from datetime import datetime, timedelta, timezone
import json
import requests
import pytest
from scripts.build_neo_details import build_details

class Response:
    def __init__(self, payload=None, status=200):
        self.payload = payload or {
            "object": {"fullname": "test"},
            "orbit": {"solution_date": "2026-12-28"},
            "phys_par": [{"name": "diameter", "value": "0.3", "units": "km"}],
            "ca_data": [{"cd": "2027-Jan-01", "dist": "0.01"}],
            "discovery": {"date": "2000-01-01"},
            "orbit-defs": {"e": "eccentricity"},
        }
        self.status_code = status
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")
    def json(self):
        return self.payload

class Session:
    def __init__(self, responses=None, clock=None, before_request=None):
        self.calls = []
        self.responses = list(responses or [])
        self.clock = clock or (lambda: 0)
        self.before_request = before_request
    def get(self, url, *, params, timeout, headers):
        if self.before_request:
            self.before_request()
        self.calls.append({"params": params.copy(), "at": self.clock(), "headers": headers})
        return self.responses.pop(0) if self.responses else Response()

def write_index(path, count=5):
    path.write_text(json.dumps({"objects": [
        {"id": str(i), "pdes": f"AST-{i}"} for i in range(count)
    ]}), encoding="utf-8")

def test_details_are_chunked_and_fetched_serially_in_resumable_batches(tmp_path):
    index=tmp_path/"index.json";output=tmp_path/"chunks";cache=tmp_path/"cache"
    write_index(index, 5)
    cache.mkdir()
    (cache/"0.json").write_text(json.dumps({"ca_data":[{"cd":"CACHED"}]}),encoding="utf-8")
    now=datetime(2026,12,28,tzinfo=timezone.utc)
    elapsed=[0.0]
    def clock(): return elapsed[0]
    def sleep(seconds): elapsed[0]+=seconds
    session=Session(clock=clock,before_request=lambda: (
        (_ for _ in ()).throw(AssertionError("existing details must be chunked before the first JPL request"))
        if not (output/"0000.json").exists() else None
    ))
    first=build_details(index,cache,output,batch_size=3,chunk_size=2,now=now,session=session,clock=clock,sleeper=sleep)
    assert first["loaded"]==4 and first["remaining"]==1 and first["fetched"]==3
    assert first["chunks"]==2
    assert [c["params"]["des"] for c in session.calls]==["AST-1","AST-2","AST-3"]
    assert [c["at"] for c in session.calls]==[0.0,1.0,2.0]
    assert all(c["headers"]["User-Agent"].startswith("Asteroid-graphs/") for c in session.calls)
    assert json.loads((output/"0000.json").read_text()).keys()=={"0","1"}
    assert json.loads((output/"0001.json").read_text()).keys()=={"2","3"}
    second=build_details(index,cache,output,batch_size=3,chunk_size=2,now=now,session=session,clock=clock,sleeper=sleep)
    assert second["loaded"]==5 and second["remaining"]==0 and second["fetched"]==1
    assert json.loads((output/"0002.json").read_text()).keys()=={"4"}

@pytest.mark.parametrize("status", [429, 503])
def test_rate_limit_stops_batch_and_sets_global_backoff(tmp_path, status):
    index=tmp_path/"index.json";output=tmp_path/"chunks";cache=tmp_path/"cache"
    write_index(index, 5)
    now=datetime(2026,12,28,tzinfo=timezone.utc)
    elapsed=[0.0]
    def clock(): return elapsed[0]
    def sleep(seconds): elapsed[0]+=seconds
    session=Session([Response(),Response(status=status),Response()],clock)
    result=build_details(index,cache,output,batch_size=5,now=now,session=session,clock=clock,sleeper=sleep)
    assert result["fetched"]==1 and result["attempted"]==2 and result["paused"] is True
    assert len(session.calls)==2, "no request may follow a 429 or 503 in the same batch"
    assert [c["at"] for c in session.calls]==[0.0,1.0]
    pause=json.loads((cache/"_rate_limit.json").read_text())
    assert pause["status"]==status
    assert datetime.fromisoformat(pause["retry_after"])==now+timedelta(hours=6)
    next_session=Session(clock=clock)
    paused=build_details(index,cache,output,batch_size=5,now=now+timedelta(hours=1),
                         session=next_session,clock=clock,sleeper=sleep)
    assert paused["paused"] is True and paused["attempted"]==0
    assert next_session.calls==[]

def test_expired_rate_limit_backoff_allows_requests_again(tmp_path):
    index=tmp_path/"index.json";output=tmp_path/"chunks";cache=tmp_path/"cache"
    write_index(index, 1)
    cache.mkdir()
    (cache/"_rate_limit.json").write_text(json.dumps({
        "retry_after": (datetime(2026,12,28,tzinfo=timezone.utc)-timedelta(seconds=1)).isoformat(),
        "status": 503,
    }))
    session=Session()
    result=build_details(index,cache,output,batch_size=1,
                         now=datetime(2026,12,28,tzinfo=timezone.utc),session=session)
    assert result["fetched"]==1 and result["paused"] is False
    assert len(session.calls)==1
