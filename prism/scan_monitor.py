"""Incremental, frequency-resolved AI-AMPT quality monitor.

Consumes already calibrated observations y=A@m (not raw ADC or RPC timestamps).
This module never controls hardware. All accepted observations are retained.
The green gate is numerical sufficiency, NOT probability of correctness.
"""
from dataclasses import dataclass, field
import numpy as np

from .physics_validator import quality, recommend_pose, compare_reference


@dataclass
class ScanMonitor:
    frequencies_hz: list[int]
    mode: str = "mock"
    min_fit: int = 18
    min_holdout: int = 6
    max_condition: float = 1000.0
    max_residual: float = 2.0
    max_relative_noise: float = 0.10
    max_relative_change: float = 0.05
    stable_checks: int = 3
    references: list = field(default_factory=list)
    require_reference: bool = False

    def __post_init__(self):
        if self.mode not in {"mock", "replay"}:
            raise ValueError("live hardware is not qualified; use mock or replay")
        if not self.frequencies_hz or len(set(self.frequencies_hz)) != len(self.frequencies_hz) or any(
            type(f) is not int or not 100 <= f <= 20_000_000 for f in self.frequencies_hz
        ):
            raise ValueError("unique positive qualified frequencies required")
        if self.min_fit < 7 or self.min_holdout < 1 or self.stable_checks < 1:
            raise ValueError("invalid sample or stability requirements")
        if not all(np.isfinite(x) and x>0 for x in (
            self.max_condition,self.max_residual,self.max_relative_noise,self.max_relative_change
        )) or self.max_condition < 1:
            raise ValueError("invalid thresholds")
        self.data = {f: {"fit": [], "holdout": []} for f in self.frequencies_hz}
        self.seen = set()
        self.previous = {}
        self.last_fit_count = {}
        self.streak = {f: 0 for f in self.frequencies_hz}
        self.diagnostics = {}
        self.points = []
        self.rejected = 0
        self.rejection_reasons = {}
        self.candidates = []

    def reject(self, reason):
        self.rejected += 1
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason,0)+1

    def ingest(self, row):
        """One eligible frequency/window. Holdout split is assigned upstream.

        Upstream must independently validate signal/pose/timing/calibration/
        background and field domain, and assign disjoint spatial groups.
        """
        if row.get("schema_version") != "1.0" or row.get("mode") != self.mode:
            self.reject("schema_or_mode")
            return False
        ident = row.get("observation_id")
        f = row.get("frequency_hz")
        group = row.get("spatial_group")
        role = row.get("role")
        if (not isinstance(ident,str) or not ident or ident in self.seen or type(f) is not int or f not in self.data
                or not isinstance(group,str) or not group or role not in {"fit","holdout"}):
            self.reject("identity_or_frequency")
            return False
        self.seen.add(ident)
        gates=("signal_ok","pose_ok","timing_ok","background_ok","calibration_ok","field_model_ok")
        if any(row.get(k) is not True for k in gates):
            self.reject("upstream_quality")
            return False
        try:
            a=np.asarray(row["design_row"],float)
            xy=np.asarray(row["position_table_m"],float)
            ypair=np.asarray(row["observation"],float)
            sigma=float(row["component_sigma"])
            if (a.shape!=(6,) or xy.shape!=(3,) or ypair.shape!=(2,)
                    or not np.isfinite(a).all() or not np.isfinite(xy).all()
                    or not np.isfinite(ypair).all() or not np.isfinite(sigma) or sigma<=0
                    or np.linalg.norm(a)==0):
                raise ValueError("invalid observation")
        except (KeyError,TypeError,ValueError,OverflowError):
            self.reject("invalid_observation")
            return False
        other="holdout" if role=="fit" else "fit"
        if any(r["group"]==group for r in self.data[f][other]):
            self.reject("holdout_group_overlap")
            return False
        # Only one independent observation per group/frequency/role is counted.
        if any(r["group"]==group for r in self.data[f][role]):
            self.reject("duplicate_spatial_group")
            return False
        self.data[f][role].append({"a":a,"y":complex(*ypair),"sigma":sigma,"group":group})
        self.points.append({"position_m":xy.tolist(),"frequency_hz":f,"role":role})
        self._evaluate(f)
        return True

    def _evaluate(self,f):
        fit=self.data[f]["fit"]
        hold=self.data[f]["holdout"]
        d={"frequency_hz":f,"fit_count":len(fit),"holdout_count":len(hold),
           "rank":0,"condition":None,"fit_rms":None,"holdout_rms":None,
           "relative_noise":None,"relative_change":None,"stable_checks":0,
           "status":"COLLECTING","reference":None}
        if not fit:
            self.diagnostics[f]=d
            return
        a=np.stack([r["a"] for r in fit])
        y=np.array([r["y"] for r in fit])
        s=np.array([r["sigma"] for r in fit])
        q=quality(a,y,s,max_condition=self.max_condition,max_normalized_rms=self.max_residual)
        d.update(rank=q["rank"],condition=q["condition"],fit_rms=q["normalized_residual_rms"])
        m=q["tensor"]
        if m is None:
            self.streak[f]=0
            d["status"]="MORE_DIRECTIONS"
        else:
            v=m[[0,1,2,0,0,1],[0,1,2,1,2,2]]
            norm=max(float(np.linalg.norm(v)),1e-30)
            d["relative_noise"]=float(np.linalg.norm(q["component_std_noise_only"])/norm)
            if hold:
                b=np.stack([r["a"] for r in hold])
                h=np.array([r["y"] for r in hold])
                hs=np.array([r["sigma"] for r in hold])
                d["holdout_rms"]=float(np.linalg.norm((b@v-h)/hs)/np.sqrt(2*len(hold)))
            if self.references:
                d["reference"]=compare_reference(m,self.references,frequency_hz=f,frame_id="table")
            prior=self.previous.get(f)
            new_fit=len(fit)!=self.last_fit_count.get(f)
            if prior is not None:
                d["relative_change"]=float(np.linalg.norm(v-prior)/norm) if new_fit else self.diagnostics.get(f,{}).get("relative_change")
            enough=(len(fit)>=self.min_fit and len(hold)>=self.min_holdout)
            good=(enough and q["status"]=="INVERSION_CONSISTENT"
                  and d["holdout_rms"] is not None and d["holdout_rms"]<=self.max_residual
                  and d["relative_noise"]<=self.max_relative_noise
                  and d["relative_change"] is not None and d["relative_change"]<=self.max_relative_change)
            if good and d["reference"] and d["reference"]["status"]=="INVESTIGATE_MODEL_OR_MEASUREMENT":
                good=False
                d["status"]="INVESTIGATE_REFERENCE"
            elif good and self.require_reference and (not d["reference"] or d["reference"]["status"]!="REFERENCE_CONSISTENT"):
                good=False
                d["status"]="REFERENCE_REQUIRED"
            elif good:
                d["status"]="STABILIZING"
            elif not enough:
                d["status"]="COLLECTING"
            elif q["status"]!="INVERSION_CONSISTENT" or d["holdout_rms"] is None or d["holdout_rms"]>self.max_residual:
                d["status"]="CHECK_MEASUREMENT"
            else:
                d["status"]="MORE_INFORMATION"
            if not good:
                self.streak[f]=0
            elif new_fit:
                self.streak[f]+=1
            if good and self.streak[f]>=self.stable_checks:
                d["status"]="NUMERICAL_PASS"
            if new_fit:
                self.previous[f]=v.copy()
                self.last_fit_count[f]=len(fit)
            d["stable_checks"]=self.streak[f]
        self.diagnostics[f]=d

    def guidance(self,candidates):
        """Rank safe, externally supplied candidate rows at weakest frequency."""
        if not candidates:
            return None
        def priority(f):
            d=self.diagnostics.get(f,{})
            return (d.get("status")=="NUMERICAL_PASS",d.get("rank",0),d.get("fit_count",0))
        f=min(self.frequencies_hz,key=priority)
        fit=self.data[f]["fit"]
        a=np.array([r["a"] for r in fit]).reshape(-1,6)
        s=np.array([r["sigma"] for r in fit])
        usable=[r for r in candidates if r["frequency_hz"]==f]
        if not usable:
            return None
        b=np.asarray([r["design_row"] for r in usable])
        cs=np.asarray([r["component_sigma"] for r in usable])
        scores=recommend_pose(a,s,b,cs)
        i=scores[0]["candidate_index"]
        return {"frequency_hz":f,"position_m":usable[i]["position_table_m"],
                "predicted_rank":scores[0]["rank"],"advisory_only":True}

    def snapshot(self):
        d=[self.diagnostics.get(f,{"frequency_hz":f,"status":"COLLECTING",
             "rank":0,"fit_count":0,"holdout_count":0,"condition":None}) for f in self.frequencies_hz]
        passed=sum(x["status"]=="NUMERICAL_PASS" for x in d)
        return {"mode":self.mode,"status":"NUMERICAL_PASS" if passed==len(d) else "KEEP_SCANNING",
                "frequency_pass_count":passed,"frequency_count":len(d),
                "accepted":len(self.points),"rejected":self.rejected,
                "rejection_reasons":self.rejection_reasons.copy(),
                "frequencies":d,"points":self.points[-2000:],
                "physical_accuracy_validated":False,"hardware_stop_commanded":False}
