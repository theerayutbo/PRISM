"""Bounded autonomous numerical scan using a replaceable mock source.

No board/camera I/O. The producer, not browser polling, owns the stop decision.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .scan_monitor import ScanMonitor
from .adaptive_frequency import FrequencyScheduler
from .physics_validator import quality


class SyntheticSource:
    def __init__(self, frequencies, *, seed=41, fault="none"):
        self.frequencies=tuple(frequencies)
        self.counts={f:0 for f in frequencies}
        self.rng=np.random.default_rng(seed)
        self.fault=fault
        self.closed=False

    def acquire(self, f):
        if self.closed:
            raise RuntimeError("source is closed")
        i=self.counts[f]
        self.counts[f]+=1
        r=.025+.012*np.sin(i*.73)
        theta=i*2.39996323
        p=np.array([r*np.cos(theta),r*np.sin(theta),.035+.004*np.cos(i*.31)])
        d=-p
        h=(3*d*d[2]/np.dot(d,d)-np.array([0,0,1]))/np.linalg.norm(d)**3*1e-5
        x,y,z=h
        a=np.array([x*x,y*y,z*z,2*x*y,2*x*z,2*y*z])
        truth=np.array([2,3,4,.1,.2,.3])*1e-6*(1+.2j)*(1+.1*np.log10(f/min(self.frequencies)))
        sigma=1e-9
        if self.fault=="rank":
            a=np.array([1.,0,0,0,0,0])
        obs=a@truth+sigma*(self.rng.normal()+1j*self.rng.normal())
        return {"schema_version":"1.0","mode":"mock","observation_id":f"{f}:{i}",
                "frequency_hz":f,"spatial_group":str(i),"role":"holdout" if i%4==0 else "fit",
                "design_row":a.tolist(),"observation":[float(obs.real),float(obs.imag)],
                "component_sigma":sigma,"position_table_m":p.tolist(),
                **{k:True for k in ("signal_ok","pose_ok","timing_ok","background_ok","calibration_ok","field_model_ok")},
                "provenance":{"synthetic_only":True,"source":"analytic_dipole_mock"}}

    def close(self):
        self.closed=True


def tensor_report(monitor, decision):
    spectra=[]
    for f in monitor.frequencies_hz:
        fit=monitor.data[f]["fit"]
        if not fit:
            continue
        q=quality(np.stack([r["a"] for r in fit]),np.array([r["y"] for r in fit]),
                  np.array([r["sigma"] for r in fit]),max_condition=monitor.max_condition,
                  max_normalized_rms=monitor.max_residual)
        m=q["tensor"]
        if m is None:
            continue
        eig=np.linalg.eigvals(m)
        spectra.append({"frequency_hz":f,"units":"m^3","frame_id":"table","phasor":"exp(+jwt)",
                        "real":m.real.tolist(),"imag":m.imag.tolist(),
                        "eigenvalues_unordered":[[float(v.real),float(v.imag)] for v in eig],
                        "component_std_noise_only":q["component_std_noise_only"].tolist(),
                        "quality":monitor.diagnostics[f]})
    return {"mode":monitor.mode,"decision":decision,"physical_accuracy_validated":False,
            "hardware_stop_commanded":False,"spectrum":spectra}


def _atomic_json(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def run_session(source, monitor, scheduler, directory, *, stop_requested=lambda:False,
                max_seconds=120, interval_s=0.0):
    """Mock producer loop. Every attempt counts; no further acquisition after stop.

    The deadline is checked between calls, not a hardware watchdog. A future
    hardware source must have independent deadlines, fail-safe and cancellation.
    """
    if monitor.mode!="mock":
        raise ValueError("only mock producer is enabled")
    root=Path(directory)
    root.mkdir(parents=True,exist_ok=False)
    if not np.isfinite(max_seconds) or not 0<max_seconds<=300 or not 0<=interval_s<=1:
        raise ValueError("invalid mock session budget")
    started=time.monotonic()
    decision={"action":"STOP_ERROR","reason":"session_not_completed"}
    try:
        with (root/"observations.jsonl").open("x",encoding="utf8") as log:
            while True:
                if stop_requested():
                    decision={"action":"STOP_OPERATOR","reason":"operator_requested"}
                    break
                if time.monotonic()-started>=max_seconds:
                    decision={"action":"STOP_BUDGET","reason":"wall_clock_budget"}
                    break
                decision=scheduler.recommend(monitor.snapshot())
                if decision["action"]!="MEASURE":
                    break
                f=decision["frequency_hz"]
                scheduler.record_attempt(f)
                row=source.acquire(f)
                if row.get("frequency_hz")!=f:
                    raise ValueError("source returned wrong frequency")
                log.write(json.dumps(row,allow_nan=False)+"\n")
                log.flush()
                monitor.ingest(row)
                _atomic_json(root/"state.json",dict(monitor.snapshot(),next_action=scheduler.recommend(monitor.snapshot()),
                    attempts=scheduler.attempts,terminal=False))
                if interval_s:
                    time.sleep(interval_s)
    except BaseException:
        decision={"action":"STOP_ERROR","reason":"acquisition_or_processing_error"}
        raise
    finally:
        source.close()
        _atomic_json(root/"state.json",dict(monitor.snapshot(),next_action=decision,
                     attempts=scheduler.attempts,terminal=True,source_closed=True))
        _atomic_json(root/"tensor-report.json",tensor_report(monitor,decision))
    return decision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--frequencies",nargs="+",type=int,default=[100000,1000000,13560000])
    p.add_argument("--interval",type=float,default=.1)
    p.add_argument("--max-attempts",type=int,default=120)
    p.add_argument("--fault",choices=["none","rank"],default="none")
    p.add_argument("--raw-mock",action="store_true",help="Exercise the raw ADC and pose/background fusion path")
    args=p.parse_args()
    root=Path(args.output_dir)
    if args.raw_mock:
        if args.fault!="none":
            p.error("--raw-mock does not support --fault")
        from .raw_mock_source import RawMockSource
        source=RawMockSource(args.frequencies,root)
    else:
        source=SyntheticSource(args.frequencies,fault=args.fault)
    result=run_session(source,
        ScanMonitor(args.frequencies),FrequencyScheduler(args.frequencies,args.max_attempts),
        root,stop_requested=lambda:(root/"STOP").exists(),interval_s=args.interval)
    print(result)


if __name__=="__main__":
    main()
