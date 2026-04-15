import os
import asyncio
import yaml
import time
import streamlit as st

import numpy as np
import threading
import queue

from storage.kv_mem import KVMem
from storage.media import FrameRing
from utils.envelope import build_envelope, to_json, now_ms
from rules.person_phone import PersonPhoneRule
from bus.jetstream import JSPub
from vision.yolo import YOLODetector
from vision.yolo_ultra import UltralyticsYOLO
from pipeline.trigger_engine import TriggerEngine
from agents.vlm_agent import VLMAgent


# macOS OpenCV camera auth: avoid AVFoundation prompt from a non-main thread
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

st.set_page_config(page_title="Rule V1 Demo", layout="wide")

# Load config
ROOT = os.path.dirname(os.path.dirname(__file__))
CFG_PATH = os.path.join(ROOT, "config.yaml")
if not os.path.exists(CFG_PATH):
    CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
CFG = yaml.safe_load(open(CFG_PATH))

# Globals (demo)
kv = KVMem()
ring = FrameRing(max_frames=CFG.get("video", {}).get("fps", 15) * 6)
# Only use person_phone rule
rule_cfg = CFG.get("rule_person_phone", {})
rule = PersonPhoneRule(kv, ring, rule_cfg)
js_pub = JSPub(CFG.get("jetstream", {}).get("url", "nats://127.0.0.1:4222"), CFG.get("jetstream", {}).get("enabled", False))
if CFG.get("jetstream", {}).get("enabled", False):
    try:
        asyncio.get_event_loop().run_until_complete(js_pub.start())
    except Exception:
        pass

st.sidebar.header("Controls")
room = st.sidebar.text_input("Room label", value="Living")

# YOLO options
use_yolo = st.sidebar.checkbox("Enable YOLO detector", value=True)
show_dets = st.sidebar.checkbox("Show detections (YOLO)", value=True)
yolo_backend = st.sidebar.selectbox("YOLO backend", ["ultralytics", "opencv_dnn"], index=0)
yolo_model_path = st.sidebar.text_input("YOLO model path (optional)", value="")
yolo_conf = st.sidebar.slider("YOLO confidence", 0.0, 1.0, 0.3, 0.01)

# Camera options
facing_mode = st.sidebar.selectbox("Camera facing mode", options=["user", "environment"], index=0)
res_label = st.sidebar.selectbox("Resolution", options=["640x480", "1280x720", "1920x1080"], index=0)
res_map = {"640x480": (640, 480), "1280x720": (1280, 720), "1920x1080": (1920, 1080)}
res_w, res_h = res_map[res_label]
cam_index = st.sidebar.number_input("Camera index (OpenCV)", min_value=0, max_value=10, value=0, step=1)

# Initialize detector (auto-download ultralytics model when selected)
detector = None
if use_yolo:
    try:
        if yolo_backend == "ultralytics":
            detector = UltralyticsYOLO(model_path=yolo_model_path or None, conf=yolo_conf)
        else:
            detector = YOLODetector(yolo_model_path or None, input_size=(640, 640), conf_thres=yolo_conf)
    except Exception:
        detector = None

# Use default asyncio exception handling

engine = TriggerEngine(
    window_ms=CFG.get("rule_dog_chew", {}).get("window_ms", 3000),
    dwell_ms=CFG.get("rule_dog_chew", {}).get("dwell_ms", 1500),
    r_px=CFG.get("rule_dog_chew", {}).get("proximity_px", 120),
    cooldown_ms=CFG.get("rule_dog_chew", {}).get("cooldown_ms", 300000),
)
vlm = VLMAgent()

# Background worker queues for VLM inference so UI thread is not blocked
_vlm_job_q = queue.Queue()
_vlm_result_q = queue.Queue()

# Simple processed-results counter for debugging UI-update timing
_vlm_processed_count = 0


def _vlm_worker(job_q: queue.Queue, result_q: queue.Queue):
    """Background worker that performs VLM inference and posts results back to main thread via result_q."""
    while True:
        job = job_q.get()
        try:
            frames = job.get("frames")
            context = job.get("context")
            question = job.get("question")
            now = job.get("now")
            maybe = job.get("maybe")
            res = vlm.infer(frames=frames, context=context, question=question)
            result_q.put({"result": res, "now": now, "maybe": maybe})
        except Exception as e:
            result_q.put({"error": e, "now": job.get("now"), "maybe": job.get("maybe")})
        finally:
            job_q.task_done()


# Start background worker thread
try:
    t = threading.Thread(target=_vlm_worker, args=(_vlm_job_q, _vlm_result_q), daemon=True)
    t.start()
except Exception:
    pass

def process_frame(img):
    h, w = img.shape[:2]
    ring.push(img)
    # --- FPS overlay bookkeeping ---
    if not hasattr(st.session_state, "_proc_fps_ts"):
        st.session_state._proc_fps_ts = time.time()
        st.session_state._proc_fps_n = 0
        st.session_state._proc_fps = 0.0
    st.session_state._proc_fps_n += 1
    now_t = time.time()
    if now_t - st.session_state._proc_fps_ts >= 1.0:
        st.session_state._proc_fps = st.session_state._proc_fps_n / (now_t - st.session_state._proc_fps_ts)
        st.session_state._proc_fps_ts = now_t
        st.session_state._proc_fps_n = 0
    
    # YOLO detection for person-phone rule
    if detector is not None:
        try:
            dets = detector.detect(img)
            # Store all detections for sidebar/debug
            st.session_state["last_dets"] = dets
            if dets and show_dets:
                # Draw all detection boxes
                import cv2
                for d in dets:
                    x1, y1, x2, y2 = d["box"]
                    lab = d.get("label", "obj")
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(img, f"{lab}", (int(x1), int(max(0, y1-5))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
        except Exception:
            st.session_state["last_dets"] = []
    
    now = now_ms()
    
    # Person-phone detection: use YOLO detections to gate VLM
    dets = st.session_state.get("last_dets", []) or []
    person_center = None
    phone_center = None
    for d in dets:
        lab = str(d.get("label", ""))
        x1, y1, x2, y2 = d.get("box", (0, 0, 0, 0))
        c = ((x1 + x2) // 2, (y1 + y2) // 2)
        if lab in ("person", "0") and person_center is None:
            person_center = c
        if lab in ("cell phone", "67") and phone_center is None:
            phone_center = c
    
    engine.update(now, person_center, phone_center)
    maybe = engine.should_call_vlm(actor_id="person", object_id="cell_phone", now_ms=now)
    
    if maybe is not None:
        # Sample evidence frames from ring: every 0.5s, up to 7 frames
        frames_for_vlm = ring.sample_last_ms(ms=rule_cfg.get("window_ms", 3000), step_ms=500, limit=7)
        q = "Is the person using (holding to ear/looking at) a cell phone?"
        # Enqueue VLM job for background processing
        try:
            _vlm_job_q.put_nowait({"frames": frames_for_vlm, "context": {"room": room}, "question": q, "now": now, "maybe": maybe})
        except Exception:
            # fallback to synchronous call if queueing fails
            try:
                result = vlm.infer(frames=frames_for_vlm, context={"room": room}, question=q)
                # Use the same handling as background results
                _vlm_result_q.put({"result": result, "now": now, "maybe": maybe})
            except Exception:
                trig = None
                
        # We don't set trig here; result will be processed asynchronously and will append to session triggers when ready
        trig = None
    else:
        trig = None
    if trig:
        st.session_state.setdefault("triggers", []).append(trig)
        env = build_envelope("events.rules.triggered", trig, {"sensor": "cam0", "pipeline": "streamlit_demo"})
        try:
            asyncio.get_event_loop().create_task(js_pub.publish(env["subject"], to_json(env)))
        except Exception:
            pass
    return img


def handle_vlm_result(res_obj):
    """Handle a result posted by the background VLM worker.

    res_obj: dict with keys 'result' (VLMAgent result) and 'now' and 'maybe'
    """
    result = res_obj.get("result")
    now = res_obj.get("now")
    maybe = res_obj.get("maybe") or {}
    if not result:
        return
    global _vlm_processed_count
    _vlm_processed_count += 1
    print(f"[VLM] handled result #{_vlm_processed_count} at {now}")
    # Log VLM call in session and to console
    st.session_state["vlm_last"] = {
        "ts": now,
        "decision": result.decision,
        "confidence": float(result.confidence),
        "reasoning": getattr(result, "reasoning", ""),
        "key": maybe.get("key"),
    }
    print("[VLM] call", st.session_state["vlm_last"])  # server log
    # Trigger only if confidence is high and decision is yes
    if result.decision in ["yes", "detected"] and float(result.confidence) > 0.8:
        log = {
            "when": now,
            "decision": result.decision,
            "confidence": float(result.confidence),
            "reasoning": getattr(result, "reasoning", ""),
        }
        print("[VLM] trigger condition identified", log)
        trig = rule.maybe_trigger(room, now, None)
        if trig is not None:
            trig.setdefault("vlm", {}).update({
                "decision": result.decision,
                "confidence": float(result.confidence),
                "reasoning": getattr(result, "reasoning", ""),
            })
            st.session_state.setdefault("triggers", []).append(trig)
            # publish asynchronously
            env = build_envelope("events.rules.triggered", trig, {"sensor": "cam0", "pipeline": "streamlit_demo"})
            try:
                asyncio.get_event_loop().create_task(js_pub.publish(env["subject"], to_json(env)))
            except Exception:
                pass
        else:
            # diagnostic
            rule_key = "person_phone_use"
            try:
                cd_allowed = kv.cooldown_allowed(rule_key, room, now)
            except Exception:
                cd_allowed = None
            try:
                frames_in_ring = len(getattr(ring, "buf", []))
            except Exception:
                frames_in_ring = None
            attempt = {
                "ts": now,
                "rule_key": rule_key,
                "vlm_decision": result.decision,
                "vlm_confidence": float(result.confidence),
                "cooldown_allowed": cd_allowed,
                "frames_in_ring": frames_in_ring,
            }
            st.session_state.setdefault("trigger_attempts", []).append(attempt)
            print("[VLM] trigger NOT created - diagnostic", attempt)


col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Camera")
    use_cv = st.sidebar.checkbox("Use OpenCV preview (recommended)", value=True)
    # Start with permissive constraints but hint preferred facing mode & resolution
    if use_cv:
        import cv2
        if "cv_run" not in st.session_state:
            st.session_state.cv_run = False
        c1, c2 = st.columns(2)
        if c1.button("Start OpenCV preview"):
            st.session_state.cv_run = True
        if c2.button("Stop OpenCV preview"):
            st.session_state.cv_run = False
        frame_area = st.empty()
        if st.session_state.cv_run:
            cap = cv2.VideoCapture(int(cam_index))
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, res_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res_h)
                cap.set(cv2.CAP_PROP_FPS, CFG.get("video", {}).get("fps", 15))
            except Exception:
                pass
            start_t = time.time()
            while st.session_state.cv_run:
                ok, frame = cap.read()
                if not ok:
                    st.warning("Failed to read from camera.")
                    break
                frame = process_frame(frame)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_area.image(frame_rgb, channels="RGB")
                
                # Poll for background VLM results and handle them
                try:
                    while True:
                        res_obj = _vlm_result_q.get_nowait()
                        try:
                            handle_vlm_result(res_obj)
                        finally:
                            _vlm_result_q.task_done()
                except Exception:
                    pass
                
                time.sleep(1.0 / max(1, CFG.get("video", {}).get("fps", 15)))
            try:
                cap.release()
            except Exception:
                pass
    else:
        st.info("OpenCV preview is enabled by default. WebRTC preview has been removed for this demo.")

    # Debug panel for OpenCV FPS
    with st.sidebar.expander("Preview debug", expanded=False):
        if "_proc_fps" in st.session_state:
            dbg_fps = st.session_state._proc_fps
            st.write({"approx_fps": round(dbg_fps, 1), "resolution": f"{res_w}x{res_h}"})
    # Detections panel
    with st.sidebar.expander("Detections", expanded=False):
        dets = st.session_state.get("last_dets", [])
        if dets:
            st.write([{"label": d.get("label"), "conf": round(float(d.get("conf", 0.0)), 3)} for d in dets[:20]])
        else:
            st.write("No detections yet.")
    # VLM debug panel
    with st.sidebar.expander("VLM debug", expanded=False):
        vlm_last = st.session_state.get("vlm_last")
        if vlm_last:
            st.write(vlm_last)
        else:
            st.write("No VLM calls yet.")

# Triggers in sidebar
with st.sidebar.expander("Triggers", expanded=True):
    if st.button("Reset triggers & cooldowns"):
        st.session_state.pop("triggers", None)
        st.session_state.pop("vlm_last", None)
        st.session_state.pop("trigger_attempts", None)
        try:
            kv.clear_cooldowns()
            engine.reset()
        except Exception:
            pass
    
    items = st.session_state.get("triggers", [])
    st.write(f"Total triggers: {len(items)}")
    
    for t in reversed(items[-5:]):  # Show last 5 triggers
        rule_id = t.get("rule_id", "unknown")
        room_lbl = t.get("room", "")
        ts = t.get("ts", "")
        vlm_info = t.get("vlm", {})
        decision = vlm_info.get("decision", "")
        conf = vlm_info.get("confidence", 0)
        st.write(f"**{rule_id}** ({room_lbl}) - {decision} ({conf:.2f})")
    
    # Show diagnostic attempts
    attempts = st.session_state.get("trigger_attempts", [])
    if attempts:
        st.write(f"Failed attempts: {len(attempts)}")
        for a in reversed(attempts[-3:]):  # Show last 3 attempts
            st.write(f"❌ {a.get('rule_key', '')} - {a.get('vlm_decision', '')} ({a.get('vlm_confidence', 0):.2f})")

with col2:
    st.subheader("Video Display")
    # Show video clips from recent triggers
    items = st.session_state.get("triggers", [])
    for t in reversed(items[-3:]):  # Show last 3 videos
        clip_path = t.get("evidence_clip_path", "")
        if os.path.exists(clip_path):
            st.video(clip_path)

# Note: triggers UI is rendered via `render_triggers(area)` above so the live placeholder is used.

st.caption("Tip: hold a red object near the center to simulate a 'sock'; toggle 'Manual dog near center' to emulate the dog's head position. Adjust HSV in config.yaml to your prop.")
