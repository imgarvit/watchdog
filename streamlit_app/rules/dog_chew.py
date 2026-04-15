import os
import math
from typing import Optional, Tuple


def near(p1: Tuple[int, int], p2: Tuple[int, int], px: int) -> bool:
    if p1 is None or p2 is None:
        return False
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1]) <= px


class DogChewRule:
    def __init__(self, kv, ring, cfg):
        self.kv = kv
        self.ring = ring
        self.cfg = cfg
        self.last_dog_center = None
        # Track sustained contact (dog near sock) per room for "eating" confirmation
        self._contact_since_ms_by_room = {}

    def update_dog_center(self, center: Optional[Tuple[int, int]]):
        self.last_dog_center = center

    def maybe_trigger(self, room: str, now_ms: int, sock_center: Optional[Tuple[int, int]]):
        """Trigger when dog is near the sock for a sustained dwell period ("eating").

        - proximity_px: max pixel distance between dog center and sock center to consider contact
        - dwell_ms: required continuous contact duration before triggering
        - window_ms: evidence window length for the clip
        - cooldown_ms: time to suppress re-triggers after one fires
        """
        if not self.kv.cooldown_allowed("dog_chew", room, now_ms):
            return None

        in_contact = near(self.last_dog_center, sock_center, self.cfg.get("proximity_px", 120))
        dwell_ms = self.cfg.get("dwell_ms", 1500)

        if in_contact:
            start = self._contact_since_ms_by_room.get(room)
            if start is None:
                # Start contact dwell
                self._contact_since_ms_by_room[room] = now_ms
                return None
            # Check sustained contact duration
            if now_ms - start < dwell_ms:
                return None

            # Reached dwell threshold → trigger once, then reset contact tracker
            self._contact_since_ms_by_room[room] = None
            out_dir = os.path.join("media", "clips")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"dog_chew_{now_ms}.mp4")
            clip = self.ring.clip_last_ms(self.cfg.get("window_ms", 3000), out_path, fps=self.cfg.get("fps", 15))
            if clip:
                next_ok = now_ms + self.cfg.get("cooldown_ms", 300000)
                self.kv.set_cooldown("dog_chew", room, next_ok)
                return {"rule_id": "dog_chew", "room": room, "evidence_clip_path": clip, "ts": now_ms, "score": 0.9}
            return None
        else:
            # Lost contact → reset dwell tracker for this room
            if room in self._contact_since_ms_by_room:
                self._contact_since_ms_by_room[room] = None
            return None
