# Concurrent MCP integration pilot

## Run locally (mock only)
Install PRISM with `python -m pip install -e '.[test,instrument]'` and install
RedPitayaCore-MCP and Spatial-Tracking-MCP in their respective local environments.
Use updated main branches. No camera, board or RF is used by this pilot.

```sh
python -m prism.continuous_mock --config examples/continuous.mock.json --output-dir captures/continuous-001 --core-python /absolute/path/to/core/.venv/bin/python --spatial-python /absolute/path/to/spatial/.venv/bin/python
python -m prism.scan_dashboard --mock-replay captures/continuous-001/observations.jsonl --frequencies 100000 1000000
```

Open http://127.0.0.1:8765. The existing synthetic signal generator produces
identical air and specimen responses. A zero corrected signal should NOT pass
the noise/stability gates. For a synthetic positive example use the standalone
dashboard demo. These two demos answer different questions.

## Pipeline
Two separate MCP processes share a local synthetic clock identifier. The
orchestrator collects an empty-fixture scan and specimen scan, each with a
concurrent, bounded pose capture. Pose logs are flushed as frames arrive.
The Core mock tool rp_scan_windows writes NPZ at each short nominal window,
round-robin across requested frequencies. Fusion currently runs after both
phases complete, not as a live UI stream. It rejects unbracketed windows,
tracking gaps, motion, failed signal quality and mismatched air references.
Background matching is nearest eligible position and orientation, exact
instrument settings and bounded age. No extrapolation or background fit.
Spatial bin size and deterministic fit/holdout partition are mock parameters;
independence is not proven by spatial binning. All outputs are explicitly mock.

Raw NPZ, pose logs, background map, observations.jsonl, rejected.json and
scan-state.json are kept in a new local directory. Synthetic timestamps are
nominal host windows, not actual ADC sample time. Camera read midpoint is
not measured exposure time. No actual clock alignment has been certified.

## Live release gates
- Verify single finite SCPI burst on scope, correct ADC readback/phase and
  safe load, stop behavior, energy limits and input protection.
- Characterize actual ADC sample time relative to local clock, camera
  exposure delay and jitter, plus motion errors. A host trigger/poll bracket
  alone is not hardware timing proof.
- Characterize spatial background and drift, current reference, RX phase,
  actual coil fields and dipole model at each qualified frequency.
- Add independent cancellation and finite hardware energy/time limits before
  enabling supervised continuous acquisition; never rely on the UI or LLM as
  an emergency stop. Validate false green and false rejection against standards.
- Connect live incremental data producer to dashboard and add operator stop
  request, adaptive scheduling, and independent final holdout.
  
No live continuous hardware mode, physical green certification, real-time
throughput benchmark or automatic hardware shutdown is implemented here.
