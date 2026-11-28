import asyncio
import json
import pytest
from prism.stream_fusion import PoseLog

def test_incremental_complete_lines(tmp_path):
    p=tmp_path/"poses.jsonl"
    r=PoseLog(p)
    p.write_text(json.dumps({"timestamp_ns":1})+"\n"+'{"timestamp_ns":')
    r.poll()
    assert len(r.rows)==1
    with p.open("a") as f:f.write("2}\n")
    assert len(asyncio.run(r.through(2)))==2
    p.write_text("")
    with pytest.raises(RuntimeError):r.poll()

def test_stale_log(tmp_path):
    r=PoseLog(tmp_path/"absent")
    with pytest.raises(ValueError,match="stale"):
        asyncio.run(r.through(10,timeout_s=.03))
