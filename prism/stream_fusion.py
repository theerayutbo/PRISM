"""Incremental pose-log fusion for a bounded MCP commissioning session.

Reads complete JSONL records while the camera producer is running. Mock only
for online scheduling. Recorded live timing analysis is a separate API.
"""
import asyncio
import json
from pathlib import Path
import time

from .acquisition import load_capture
from .continuous_fusion import fuse_capture


class PoseLog:
    def __init__(self,path,*,max_bytes=10_000_000,max_records=2000):
        self.path=Path(path)
        self.offset=0
        self.rows=[]
        self.identity=None
        self.max_bytes=max_bytes
        self.max_records=max_records

    def poll(self):
        if not self.path.exists():return
        with self.path.open("rb") as f:
            stat=self.path.stat()
            identity=(stat.st_dev,stat.st_ino)
            if self.identity is None:self.identity=identity
            if self.identity!=identity or not self.offset<=stat.st_size<=self.max_bytes:
                raise RuntimeError("pose log replaced, truncated or oversized")
            f.seek(self.offset)
            while True:
                line=f.readline(65537)
                if len(line)>65536:
                    raise RuntimeError("pose record too large")
                if not line.endswith(b"\n"):break
                row=json.loads(line)
                if not isinstance(row,dict) or type(row.get("timestamp_ns")) is not int:
                    raise RuntimeError("invalid pose record")
                if self.rows and row["timestamp_ns"]<=self.rows[-1]["timestamp_ns"]:
                    raise RuntimeError("pose timestamps out of order")
                self.rows.append(row)
                self.offset=f.tell()
                if len(self.rows)>self.max_records:
                    raise RuntimeError("pose record budget exceeded")

    async def through(self,end_ns,*,timeout_s=2):
        deadline=time.monotonic()+timeout_s
        while True:
            self.poll()
            if self.rows and self.rows[-1]["timestamp_ns"]>=end_ns:
                return list(self.rows)
            if time.monotonic()>=deadline:
                raise ValueError("pose stream stale or unbracketed")
            await asyncio.sleep(.02)


class OnlineMockFusion:
    def __init__(self,pose_log,background,config):
        if config.get("mode")!="mock":
            raise PermissionError("live online fusion not commissioned")
        self.pose_log=pose_log
        self.background=background
        self.config=config

    async def __call__(self,path):
        meta=load_capture(path).metadata
        if meta.get("mode")!="mock":
            raise PermissionError("live window not enabled")
        poses=await self.pose_log.through(meta["synthetic_end_ns"])
        return fuse_capture(path,poses,self.background,self.config)


class OnlineLiveFusion:
    """Staged recorded-live fusion adapter for future hardware commissioning.

    This class can process existing data but never enables acquisition.
    Air map, timing and calibration evidence must be externally qualified.
    """
    def __init__(self,pose_log,background,config,timing):
        if config.get("mode")!="recorded_live":
            raise ValueError("recorded-live configuration required")
        self.pose_log=pose_log
        self.background=background
        self.config=config
        self.timing=timing

    async def __call__(self,path):
        from .live_timing import possible_window
        from .live_replay import fuse_recorded
        meta=load_capture(path).metadata
        _,end=possible_window(meta,self.timing)
        # Pose time + calibrated offset maps into capture clock.
        poses=await self.pose_log.through(end-self.timing["camera_offset_ns"])
        return fuse_recorded(path,poses,self.background,self.config,self.timing)
