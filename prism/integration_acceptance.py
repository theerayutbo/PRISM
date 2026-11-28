"""Assert that a real mock-MCP transport run did useful work, not merely exited."""
import argparse
import json
from pathlib import Path
import numpy as np

def check(directory):
    p=Path(directory)
    state=json.loads((p/"scan-state.json").read_text())
    background=json.loads((p/"background.json").read_text())
    observations=[json.loads(line) for line in (p/"observations.jsonl").read_text().splitlines() if line.strip()]
    raw=list((p/"raw").glob("*.npz"))
    poses=list((p/"poses").glob("*.jsonl"))
    if len(raw)<4 or len(poses)!=2 or not background or not observations or state["accepted"]<1:
        raise AssertionError("MCP pipeline produced insufficient usable data")
    if state["mode"]!="mock" or state["status"]=="NUMERICAL_PASS" or state["physical_accuracy_validated"]:
        raise AssertionError("identical mock air/sample must not certify physical data or turn green")
    freqs={r["frequency_hz"] for r in observations}
    expected={r["frequency_hz"] for r in state["frequencies"]}
    if freqs!=expected:
        raise AssertionError("missing fused frequency")
    for row in observations:
        if row["mode"]!="mock" or not row["provenance"]["synthetic_only"] or np.linalg.norm(row["observation"])>1e-12:
            raise AssertionError("unexpected mock background-subtracted response")
    return {"raw_files":len(raw),"pose_logs":len(poses),"fused_rows":len(observations),"accepted":state["accepted"]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory")
    print(json.dumps(check(p.parse_args().directory),indent=2))

if __name__=="__main__":
    main()
