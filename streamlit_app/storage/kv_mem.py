import time
from typing import Any, Optional


class KVMem:
    def __init__(self):
        self.kv = {}
        self.exp = {}

    def put(self, key: str, val: Any, ttl_ms: Optional[int] = None):
        self.kv[key] = val
        if ttl_ms:
            self.exp[key] = int(time.time() * 1000) + ttl_ms
        elif key in self.exp:
            del self.exp[key]

    def get(self, key: str):
        now = int(time.time() * 1000)
        if key in self.exp and now > self.exp[key]:
            self.kv.pop(key, None)
            self.exp.pop(key, None)
            return None
        return self.kv.get(key)

    def incr_counter(self, key: str, ttl_ms: Optional[int] = None, by: int = 1) -> int:
        val = self.get(key) or 0
        val += by
        self.put(key, val, ttl_ms)
        return val

    # cooldown helpers
    def cooldown_allowed(self, rid: str, scope: str, now_ms: int) -> bool:
        key = f"cooldown/{rid}/{scope}"
        next_ok = self.get(key)
        return (next_ok is None) or (now_ms >= next_ok)

    def set_cooldown(self, rid: str, scope: str, next_ok_ms: int):
        key = f"cooldown/{rid}/{scope}"
        self.put(key, next_ok_ms)

    def clear_cooldowns(self):
        """Remove any stored cooldown keys (used by test/reset flows)."""
        # iterate over a static list to avoid runtime dict change issues
        for k in list(self.kv.keys()):
            if k.startswith("cooldown/"):
                self.kv.pop(k, None)
                if k in self.exp:
                    self.exp.pop(k, None)
