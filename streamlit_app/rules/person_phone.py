import os
from typing import Optional


class PersonPhoneRule:
    def __init__(self, kv, ring, cfg):
        self.kv = kv
        self.ring = ring
        self.cfg = cfg

    def maybe_trigger(self, room: str, now_ms: int, _unused: Optional[tuple] = None):
        if not self.kv.cooldown_allowed("person_phone_use", room, now_ms):
            return None
        out_dir = os.path.join("media", "clips")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"person_phone_{now_ms}")
        clip = self.ring.clip_last_ms(self.cfg.get("window_ms", 3000), out_path, fps=self.cfg.get("fps", 15))
        if clip:
            next_ok = now_ms + self.cfg.get("cooldown_ms", 300000)
            self.kv.set_cooldown("person_phone_use", room, next_ok)
            return {"rule_id": "person_phone_use", "room": room, "evidence_clip_path": clip, "ts": now_ms, "score": 0.9}
        return None


