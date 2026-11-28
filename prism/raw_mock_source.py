"""Synthetic raw ADC -> pose/background -> calibrated observations.

Software integration test only. Forward and inverse use the same ideal
coil model; no independent physical accuracy or hardware evidence.
"""
import json
from pathlib import Path

import numpy as np

from .continuous_fusion import build_background, fuse_capture
from .physics import MU0
from .spatial_mpt import _field_row


class RawMockSource:
    def __init__(self, frequencies, directory, *, seed=74):
        self.frequencies=tuple(frequencies)
        self.counts={f:0 for f in frequencies}
        self.directory=Path(directory)
        self.closed=False
        self.rng=np.random.default_rng(seed)
        identity=np.eye(4).tolist()
        self.config={"mode":"mock","timing":{"max_frame_gap_ns":20_000_000,
            "max_translation_m":.0001,"max_angle_deg":.1,"max_reprojection_px":1.5},
            "signal_quality":{"input1_limit_v":.5,"input2_limit_v":.5},
            "background_limits":{"max_distance_m":.0001,"max_angle_deg":.1,"max_age_ns":100_000_000},
            "spatial_bin_m":.0005,
            "geometry":{"T_probe_tx":identity,"T_probe_rx":identity,
                "tx_loop":{"radius_m":.01},"rx_loop":{"radius_m":.012},
                "specimen_center_table_m":[0,0,0]},
            "synthetic_calibration":{}}
        for f in frequencies:
            self.config["synthetic_calibration"][str(f)]={
                "provenance":"raw synthetic integration only",
                "reference_v_per_a":[1,0],"rx_correction":[1,0],"complex_factor":[1,0],
                "component_noise_ohm":float(2*np.pi*f*MU0*1e-9)}
        self.index=0

    def _write(self,path,f,pose,ratio,start):
        n=4096
        dec=max(d for d in (2**i for i in range(17)) if d<=max(1,125e6/(16*f)))
        fs=125e6/dec
        end=start+int(np.ceil(n/fs*1e9))
        meta={"schema_version":"1.0","capture_id":path.stem,"sweep_id":path.stem,
              "clock_id":"raw-mock-clock","mode":"mock","units":"VOLTS",
              "gain1":"LV","gain2":"LV","samples_per_channel":n,
              "frequency_hz":f,"sample_rate_hz":fs,"decimation":dec,
              "requested_amplitude_vpk":.01,"averaging":True,
              "burst_cycles":int(np.ceil(8192*f/fs))+16,
              "timestamp_source":"synthetic_host_window_not_adc",
              "synthetic_start_ns":start,"synthetic_end_ns":end,
              "completed_host_ns":end+1000}
        t=np.arange(n)/fs
        tone=.02*np.exp(2j*np.pi*f*t)
        np.savez_compressed(path,in1=np.real(ratio*tone),in2=np.real(tone),
                            metadata=json.dumps(meta))
        poses=[]
        for ts in (start-1000,end+1000):
            poses.append({"schema_version":"1.0","mode":"mock","backend":"mock",
                "calibration_id":"mock","layout_id":"mock","clock_id":"raw-mock-clock",
                "frame_id":"table","child_frame_id":"probe","session_id":path.stem,
                "timestamp_ns":ts,"read_start_ns":ts-1,"read_end_ns":ts+1,
                "quality":{"reprojection_rms_px":0.0},"T_table_probe":pose.tolist()})
        path.with_suffix(".jsonl").write_text("".join(json.dumps(p)+"\n" for p in poses))
        return poses

    def acquire(self,f):
        if self.closed:
            raise RuntimeError("source closed")
        i=self.counts[f]
        self.counts[f]+=1
        self.index+=1
        root=self.directory/"raw"
        root.mkdir(parents=True,exist_ok=True)
        p=np.eye(4)
        theta=i*2.39996323
        radius=.025+.012*np.sin(i*.73)
        p[:3,3]=[radius*np.cos(theta),radius*np.sin(theta),.035+.004*np.cos(i*.31)]
        a=_field_row(p,self.config["geometry"])
        truth=np.array([2,3,4,.1,.2,.3])*1e-6*(1+.2j)*(1+.1*np.log10(f/min(self.frequencies)))
        y=a@truth+1e-9*(self.rng.normal()+1j*self.rng.normal())
        # Encode the known transfer impedance as a voltage ratio using the
        # explicitly synthetic unit current/reference calibration.
        signal=-2j*np.pi*f*MU0*y
        air=.08+.02j+.02*p[0,3]
        start=self.index*100_000_000
        ap=root/f"{f}-{i}-air.npz"
        sp=root/f"{f}-{i}-sample.npz"
        poses_air=self._write(ap,f,p,air,start)
        poses_sample=self._write(sp,f,p,air+signal,start+20_000_000)
        entries,rejected=build_background([ap],poses_air,self.config)
        if rejected or len(entries)!=1:
            raise RuntimeError(f"synthetic air rejected: {rejected}")
        return fuse_capture(sp,poses_sample,entries,self.config)

    def close(self):
        self.closed=True
