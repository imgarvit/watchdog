import time
import hashlib
from typing import Dict, List, Optional, Tuple


def l2(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


class CallLimiter:
    def __init__(self):
        self.cooldown_until: Dict[str, int] = {}
        self.last_hash: Dict[str, str] = {}

    def can_call(self, key: str, evidence_hash: str, now_ms: int, cooldown_ms: int) -> bool:
        if now_ms < self.cooldown_until.get(key, 0):
            return False
        if self.last_hash.get(key) == evidence_hash:
            return False
        return True

    def mark_called(self, key: str, evidence_hash: str, now_ms: int, cooldown_ms: int):
        self.cooldown_until[key] = now_ms + cooldown_ms
        self.last_hash[key] = evidence_hash


class ProximityWindow:
    def __init__(self, window_ms: int):
        self.window_ms = window_ms
        self.samples: List[Tuple[int, Tuple[int, int], Tuple[int, int]]] = []

    def push(self, now_ms: int, a: Optional[Tuple[int, int]], b: Optional[Tuple[int, int]]):
        if a is None or b is None:
            return
        self.samples.append((now_ms, a, b))
        cutoff = now_ms - self.window_ms
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.pop(0)

    def dwell(self, r_px: int, dwell_ms: int, now_ms: int) -> bool:
        cutoff = now_ms - dwell_ms
        contact = [t for (t, a, b) in self.samples if l2(a, b) <= r_px and t >= cutoff]
        if not contact:
            return False
        return (max(contact) - min(contact)) >= dwell_ms * 0.8  # tolerate small gaps

    def evidence_hash(self) -> str:
        if not self.samples:
            return ""
        m = hashlib.sha256()
        for (t, a, b) in self.samples[-10:]:  # last few samples are enough
            m.update(str((t, a, b)).encode())
        return m.hexdigest()


class TriggerEngine:
    """Computes when to call VLM based on proximity dwell; dedupes with cooldown and evidence hash."""

    def __init__(self, window_ms: int = 3000, dwell_ms: int = 1500, r_px: int = 120, cooldown_ms: int = 10000):
        self.window = ProximityWindow(window_ms)
        self.dwell_ms = dwell_ms
        self.r_px = r_px
        self.cooldown_ms = cooldown_ms
        self.calls = CallLimiter()

    def update(self, now_ms: int, actor_center: Optional[Tuple[int, int]], object_center: Optional[Tuple[int, int]]):
        self.window.push(now_ms, actor_center, object_center)

    def should_call_vlm(self, actor_id: str, object_id: str, now_ms: int) -> Optional[Dict[str, str]]:
        if not self.window.dwell(self.r_px, self.dwell_ms, now_ms):
            return None
        evh = self.window.evidence_hash()
        key = f"{actor_id}:{object_id}:proximity"
        if not self.calls.can_call(key, evh, now_ms, self.cooldown_ms):
            return None
        self.calls.mark_called(key, evh, now_ms, self.cooldown_ms)
        return {"key": key, "evidence_hash": evh}

    def reset(self):
        """Reset internal state (window samples and call limiter) to allow re-testing triggers."""
        self.window.samples = []
        self.calls.cooldown_until = {}
        self.calls.last_hash = {}


