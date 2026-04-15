import time
import json
import ulid


def now_ms():
    return int(time.time() * 1000)


def new_msg_id():
    # ulid-py API
    return str(ulid.new())


def build_envelope(subject: str, body: dict, source: dict = None):
    return {
        "msg_id": new_msg_id(),
        "subject": subject,
        "ts": now_ms(),
        "source": source or {"sensor": "cam0", "pipeline": "streamlit_demo"},
        "retry": 0,
        "body": body,
    }


def to_json(env: dict) -> bytes:
    return json.dumps(env).encode("utf-8")
