import os
import cv2
import time
from collections import deque
from typing import Optional, Tuple


class FrameRing:
    def __init__(self, max_frames: int = 150):
        self.buf = deque(maxlen=max_frames)

    def push(self, frame):
        self.buf.append((int(time.time() * 1000), frame.copy()))

    def _ensure_even_size(self, w: int, h: int) -> Tuple[int, int]:
        # Some codecs require even dimensions
        return (w - (w % 2), h - (h % 2))

    def clip_last_ms(self, ms: int, out_path: str, fps: int = 15) -> Optional[str]:
        now = int(time.time() * 1000)
        frames = [f for (t, f) in self.buf if now - t <= ms]
        if not frames:
            return None

        # Ensure all frames have the same size and even dimensions
        h0, w0 = frames[0].shape[:2]
        w_even, h_even = self._ensure_even_size(w0, h0)
        if w_even != w0 or h_even != h0:
            frames = [cv2.resize(f, (w_even, h_even)) for f in frames]
        size = (w_even, h_even)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        # Try a few codec/extension pairs for best portability
        codec_exts = [("mp4v", ".mp4"), ("avc1", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")]
        base, _ = os.path.splitext(out_path)

        for fourcc_name, ext in codec_exts:
            target_path = base + ext
            fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
            vw = cv2.VideoWriter(target_path, fourcc, fps, size)
            if not vw.isOpened():
                vw.release()
                continue
            for f in frames:
                vw.write(f)
            vw.release()
            try:
                if os.path.getsize(target_path) > 0:
                    return target_path
            except Exception:
                pass

        return None

    def sample_last_ms(self, ms: int, step_ms: int = 500, limit: int = 7):
        """Return up to `limit` frames sampled every `step_ms` from the last `ms` window.

        Oldest to newest order to preserve temporal context.
        """
        now = int(time.time() * 1000)
        window = [(t, f) for (t, f) in self.buf if now - t <= ms]
        window.sort(key=lambda x: x[0])
        if not window:
            return []
        out = []
        next_t = window[0][0]
        for (t, f) in window:
            if t >= next_t:
                out.append(f)
                if len(out) >= limit:
                    break
                next_t = t + step_ms
        return out
