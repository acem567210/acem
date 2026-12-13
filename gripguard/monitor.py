"""Concept-only monitoring logic. Not a safety controller or hardware driver."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Sample:
    time_s: float
    force_n: tuple
    travel_mm: tuple
    slip_mm: float = 0.0
    pressure_ok: bool = True
    valid: bool = True


class GripMonitor:
    def __init__(self):
        self.state = "IDLE"
        self.reason = ""
        self.last_time = None
        self.start_time = None
        self.contact_since = None
        self.slip_since = None

    @property
    def transport_allowed(self):
        return self.state == "HOLDING"

    @property
    def command(self):
        if self.state == "CLOSING":
            return "CLOSE_WITH_FORCE_LIMIT"
        return "KEEP_GRIP_STOP_ROBOT" if self.state == "FAULT" else "HOLD"

    def start(self, time_s):
        if self.state != "IDLE" or not isfinite(time_s):
            return False
        self.state, self.start_time = "CLOSING", time_s
        return True

    def fault(self, reason):
        self.state, self.reason = "FAULT", reason
        return self.state

    def reset(self, safe_at_rest=False):
        if not safe_at_rest:
            return False
        self.__init__()
        return True

    def update(self, s):
        if self.state == "FAULT":
            return self.state
        if len(s.force_n) != 4 or len(s.travel_mm) != 4:
            return self.fault("CHANNEL_COUNT")
        values = (s.time_s, s.slip_mm) + tuple(s.force_n) + tuple(s.travel_mm)
        if not s.valid or not all(isfinite(v) for v in values):
            return self.fault("INVALID_SENSOR")
        if self.start_time is not None and s.time_s < self.start_time:
            return self.fault("TIMING_OR_STALE_DATA")
        if self.last_time is not None:
            if s.time_s <= self.last_time or s.time_s - self.last_time > 0.100001:
                return self.fault("TIMING_OR_STALE_DATA")
        self.last_time = s.time_s
        if not s.pressure_ok:
            return self.fault("LOW_PRESSURE")
        if any(f < 0 or f >= 100 for f in s.force_n):
            return self.fault("FORCE_RANGE")
        if any(p < -0.2 or p > 10.2 for p in s.travel_mm):
            return self.fault("STROKE_LIMIT")
        if max(s.force_n) > 35:
            return self.fault("OVER_FORCE")
        if self.state == "IDLE":
            return self.state
        if max(s.travel_mm) - min(s.travel_mm) > 0.5:
            return self.fault("TRAVEL_MISMATCH")
        mean = sum(s.force_n) / 4
        balanced = mean > 0 and (max(s.force_n) - min(s.force_n)) / mean <= 0.4
        contact = min(s.force_n) >= 25 and balanced
        if self.state == "CLOSING":
            if s.time_s - self.start_time > 4:
                return self.fault("CLOSE_TIMEOUT")
            self.contact_since = (s.time_s if self.contact_since is None else self.contact_since) if contact else None
            if self.contact_since is not None and s.time_s - self.contact_since >= 0.059999:
                self.state = "HOLDING"
        if self.state == "HOLDING":
            if not contact:
                return self.fault("CONTACT_LOSS_OR_IMBALANCE")
            self.slip_since = (s.time_s if self.slip_since is None else self.slip_since) if abs(s.slip_mm) >= 0.4 else None
            if self.slip_since is not None and s.time_s - self.slip_since >= 0.039999:
                return self.fault("SLIP_DETECTED")
        return self.state
