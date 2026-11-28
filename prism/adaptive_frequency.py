"""Advisory frequency scheduler, not an RF control path."""
from dataclasses import dataclass, field


@dataclass
class FrequencyScheduler:
    """Prioritize deficient frequency gates with bounded attempts and fairness.

    Each request counts even when data are rejected. Measurement anomalies
    require operator review rather than endless repeat excitation.
    """
    frequencies_hz: list[int]
    max_attempts_per_frequency: int = 120
    attempts: dict = field(init=False)

    def __post_init__(self):
        if not self.frequencies_hz or len(set(self.frequencies_hz))!=len(self.frequencies_hz):
            raise ValueError("unique frequencies required")
        if any(type(f) is not int or not 100<=f<=20_000_000 for f in self.frequencies_hz):
            raise ValueError("invalid frequency")
        if type(self.max_attempts_per_frequency) is not int or self.max_attempts_per_frequency<1:
            raise ValueError("invalid attempt budget")
        self.attempts={f:0 for f in self.frequencies_hz}

    def recommend(self,snapshot):
        rows={r["frequency_hz"]:r for r in snapshot["frequencies"]}
        if set(rows)!=set(self.frequencies_hz):
            raise ValueError("frequency identity mismatch")
        blocked={"CHECK_MEASUREMENT","INVESTIGATE_REFERENCE","REFERENCE_REQUIRED"}
        if any(r["status"] in blocked for r in rows.values()):
            return {"action":"REVIEW","reason":"measurement_or_reference_anomaly"}
        remaining=[f for f in self.frequencies_hz if rows[f]["status"]!="NUMERICAL_PASS"]
        if not remaining:
            return {"action":"STOP_NUMERICAL_PASS","reason":"all_frequency_gates_passed"}
        eligible=[f for f in remaining if self.attempts[f]<self.max_attempts_per_frequency]
        if not eligible:
            return {"action":"STOP_BUDGET","reason":"attempt_budget_exhausted"}
        # Fairness prevents a failed band from monopolizing all acquisition.
        least=min(self.attempts[f] for f in eligible)
        eligible=[f for f in eligible if self.attempts[f]<=least+2]
        f=min(eligible,key=lambda f:(rows[f]["rank"],
            rows[f]["fit_count"]+rows[f]["holdout_count"],self.attempts[f],f))
        return {"action":"MEASURE","frequency_hz":f,"reason":rows[f]["status"],
                "attempts":self.attempts[f],"advisory_only":True}

    def record_attempt(self,frequency_hz):
        if frequency_hz not in self.attempts:
            raise ValueError("unknown frequency")
        if self.attempts[frequency_hz]>=self.max_attempts_per_frequency:
            raise ValueError("frequency attempt budget exceeded")
        self.attempts[frequency_hz]+=1
