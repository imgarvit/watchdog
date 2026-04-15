Rule V1 Demo — Streamlit + iPhone Camera

Minimal local demo to showcase Rule V1: “Dog Chewing Sock” using your iPhone as a webcam (Continuity Camera) on macOS.

Quick start

1. Create a virtualenv and install deps:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

2. (Optional) Start NATS JetStream locally (Homebrew):

```bash
brew install nats-server || true
nats-server -js -sd /tmp/nats &
# one-time stream
nats stream add EVENTS --subjects "events.*" --storage file --retention limits --max-bytes 1GB --max-age 168h || true
```

3. Run the Streamlit app:

```bash
streamlit run streamlit_app/app.py
```

Then choose your camera device in the browser (e.g. "iPhone Camera").

What’s included

- `streamlit_app/app.py` — Streamlit UI + live camera, annotations and trigger list.
- `streamlit_app/rules/dog_chew.py` — sliding-window + cooldown + trigger logic.
- `streamlit_app/storage/*` — frame ring writer and tiny in-memory KV store.
- `streamlit_app/utils/*` — envelope builder and simple HSV mask helpers.
- `streamlit_app/bus/jetstream.py` — optional JetStream publisher.
- `config.yaml` — demo configuration.
- `requirements.txt` — pinned deps used by the demo.

Notes

- This is a demo scaffold. Replace the placeholder dog detector and color-proxy with real detectors (YOLO) later.
- Clips are written to `media/clips/` relative to the repo.

Optional YOLO demo

- The UI includes an "Enable YOLO detector" checkbox and a textbox to provide a model path (ONNX or compatible DNN model). If you enable YOLO and provide a model, the app will use it to locate a dog/person and drive the rule instead of the manual toggle.
- For ONNX models consider installing `onnxruntime` and a compatible YOLO export. The `requirements.txt` lists optional packages commented for guidance.

