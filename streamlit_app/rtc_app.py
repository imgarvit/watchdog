import os
import time
import yaml
import asyncio
import threading
import queue
import numpy as np
import streamlit as st
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from threading import Thread
import cv2
from PIL import Image
import io
import base64
from typing import Dict, List, Optional, Tuple
import websockets
from websockets.server import serve
import json
import signal
import atexit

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

# Load config
ROOT = os.path.dirname(os.path.dirname(__file__))
CFG_PATH = os.path.join(ROOT, "config.yaml")
if not os.path.exists(CFG_PATH):
    CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
CFG = yaml.safe_load(open(CFG_PATH))

# Initialize global state
kv = KVMem()
ring = FrameRing(max_frames=CFG.get("video", {}).get("fps", 15) * 6)
rule_cfg = CFG.get("rule_person_phone", {})
rule = PersonPhoneRule(kv, ring, rule_cfg)
js_pub = JSPub(CFG.get("jetstream", {}).get("url", "nats://127.0.0.1:4222"), CFG.get("jetstream", {}).get("enabled", False))
engine = TriggerEngine(
    window_ms=CFG.get("rule_dog_chew", {}).get("window_ms", 3000),
    dwell_ms=CFG.get("rule_dog_chew", {}).get("dwell_ms", 1500),
    r_px=CFG.get("rule_dog_chew", {}).get("proximity_px", 120),
    cooldown_ms=CFG.get("rule_dog_chew", {}).get("cooldown_ms", 300000),
)
vlm = VLMAgent()

# Shared state between FastAPI and Streamlit
class SharedState:
    def __init__(self):
        self.frame = None
        self.last_detections = []
        self.triggers = []
        self.trigger_attempts = []
        self.vlm_last = None
        self.connected_ws_clients = set()
        self.running = True
        self.room = "Living"
        self.cam_index = 0
        self.res_w = 640
        self.res_h = 480
        self.show_dets = True
        self.use_yolo = True
        self.yolo_conf = 0.3
        self.yolo_model_path = ""
        self.yolo_backend = "ultralytics"
        
shared_state = SharedState()

# VLM processing queue
_vlm_job_q = queue.Queue()
_vlm_result_q = queue.Queue()
_vlm_processed_count = 0

def _vlm_worker(job_q: queue.Queue, result_q: queue.Queue):
    """Background worker for VLM inference"""
    while shared_state.running:
        try:
            job = job_q.get(timeout=1.0)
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
        except queue.Empty:
            continue

# Start VLM worker thread
vlm_thread = threading.Thread(target=_vlm_worker, args=(_vlm_job_q, _vlm_result_q), daemon=True)
vlm_thread.start()

# Initialize detector
detector = None

def init_detector():
    global detector
    if shared_state.use_yolo:
        try:
            if shared_state.yolo_backend == "ultralytics":
                detector = UltralyticsYOLO(model_path=shared_state.yolo_model_path or None, conf=shared_state.yolo_conf)
            else:
                detector = YOLODetector(shared_state.yolo_model_path or None, input_size=(640, 640), conf_thres=shared_state.yolo_conf)
        except Exception:
            detector = None
    else:
        detector = None

def process_frame(img):
    """Process a frame: run YOLO detection, update engine, check VLM trigger conditions"""
    if img is None:
        return None
    
    h, w = img.shape[:2]
    ring.push(img)
    
    # Run YOLO detection
    detections = []
    if detector is not None:
        try:
            detections = detector.detect(img)
            shared_state.last_detections = detections
            if detections and shared_state.show_dets:
                # Draw all detection boxes
                for d in detections:
                    x1, y1, x2, y2 = d["box"]
                    lab = d.get("label", "obj")
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(img, f"{lab}", (int(x1), int(max(0, y1-5))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
        except Exception:
            shared_state.last_detections = []
    
    current_time = now_ms()
    
    # Extract person and phone centers for the engine
    person_center = None
    phone_center = None
    for d in detections:
        lab = str(d.get("label", ""))
        x1, y1, x2, y2 = d.get("box", (0, 0, 0, 0))
        c = ((x1 + x2) // 2, (y1 + y2) // 2)
        if lab in ("person", "0") and person_center is None:
            person_center = c
        if lab in ("cell phone", "67") and phone_center is None:
            phone_center = c
    
    # Update proximity engine with new detection positions
    engine.update(current_time, person_center, phone_center)
    maybe = engine.should_call_vlm(actor_id="person", object_id="cell_phone", now_ms=current_time)
    
    # If engine suggests VLM should be called
    if maybe is not None:
        # Sample evidence frames from ring buffer for VLM
        frames_for_vlm = ring.sample_last_ms(ms=rule_cfg.get("window_ms", 3000), step_ms=500, limit=7)
        q = "Is the person using (holding to ear/looking at) a cell phone?"
        
        # Enqueue VLM job with a limited queue size to prevent buildup
        try:
            # Only queue if there aren't too many pending jobs
            if _vlm_job_q.qsize() < 3:
                _vlm_job_q.put_nowait({
                    "frames": frames_for_vlm,
                    "context": {"room": shared_state.room},
                    "question": q,
                    "now": current_time,
                    "maybe": maybe
                })
                # Notify clients of pending VLM check
                notify_clients({
                    "type": "vlm_queued",
                    "timestamp": current_time
                })
        except Exception:
            pass
    
    return img

def handle_vlm_result(res_obj):
    """Handle VLM inference results"""
    result = res_obj.get("result")
    current_time = res_obj.get("now")
    maybe = res_obj.get("maybe") or {}
    
    if not result:
        return
    
    global _vlm_processed_count
    _vlm_processed_count += 1
    
    # Store last VLM result in shared state
    shared_state.vlm_last = {
        "ts": current_time,
        "decision": result.decision,
        "confidence": float(result.confidence),
        "reasoning": getattr(result, "reasoning", ""),
        "key": maybe.get("key"),
    }
    
    # Check if detection meets trigger threshold
    if result.decision in ["yes", "detected"] and float(result.confidence) > 0.8:
        log = {
            "when": current_time,
            "decision": result.decision,
            "confidence": float(result.confidence),
            "reasoning": getattr(result, "reasoning", ""),
        }
        
        trig = rule.maybe_trigger(shared_state.room, current_time, None)
        if trig is not None:
            trig.setdefault("vlm", {}).update({
                "decision": result.decision,
                "confidence": float(result.confidence),
                "reasoning": getattr(result, "reasoning", ""),
            })
            shared_state.triggers.append(trig)
            
            # Publish event if JetStream is enabled
            env = build_envelope("events.rules.triggered", trig, {"sensor": "cam0", "pipeline": "streamlit_rtc_demo"})
            try:
                # Handle the coroutine properly
                if asyncio.get_event_loop().is_running():
                    asyncio.run_coroutine_threadsafe(
                        js_pub.publish(env["subject"], to_json(env)),
                        asyncio.get_event_loop()
                    )
            except Exception:
                pass
                
            # Notify all connected websocket clients
            notify_clients({
                "type": "trigger",
                "timestamp": current_time,
                "trigger": trig
            })
        else:
            # Diagnostic for failed trigger
            rule_key = "person_phone_use"
            try:
                cd_allowed = kv.cooldown_allowed(rule_key, shared_state.room, current_time)
            except Exception:
                cd_allowed = None
            try:
                frames_in_ring = len(getattr(ring, "buf", []))
            except Exception:
                frames_in_ring = None
                
            attempt = {
                "ts": current_time,
                "rule_key": rule_key,
                "vlm_decision": result.decision,
                "vlm_confidence": float(result.confidence),
                "cooldown_allowed": cd_allowed,
                "frames_in_ring": frames_in_ring,
            }
            shared_state.trigger_attempts.append(attempt)
            
            # Notify clients of failed trigger attempt
            notify_clients({
                "type": "trigger_attempt",
                "timestamp": current_time,
                "attempt": attempt
            })

# FastAPI app for video streaming and WebSocket communication
app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Function to generate MJPEG stream
def gen_frames():
    cap = cv2.VideoCapture(shared_state.cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, shared_state.res_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, shared_state.res_h)
    cap.set(cv2.CAP_PROP_FPS, CFG.get("video", {}).get("fps", 15))
    
    try:
        while shared_state.running:
            success, frame = cap.read()
            if not success:
                break
                
            # Process the frame (detection, engine update, etc.)
            processed_frame = process_frame(frame)
            if processed_frame is None:
                continue
                
            # Store the latest frame for the Streamlit app
            shared_state.frame = processed_frame.copy()
            
            # Check for VLM results
            try:
                while not _vlm_result_q.empty():
                    res_obj = _vlm_result_q.get_nowait()
                    try:
                        handle_vlm_result(res_obj)
                    finally:
                        _vlm_result_q.task_done()
            except Exception:
                pass
            
            # Convert to JPEG for MJPEG streaming
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret:
                continue
                
            # Yield the frame in MJPEG format
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            # Maintain target frame rate
            time.sleep(1.0 / max(1, CFG.get("video", {}).get("fps", 15)))
    finally:
        cap.release()

@app.get("/video")
async def video_feed():
    """Endpoint for MJPEG streaming"""
    return StreamingResponse(
        gen_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

# WebSocket notification system
async def websocket_handler(websocket):
    """Handle WebSocket connections for real-time updates"""
    client_id = id(websocket)
    shared_state.connected_ws_clients.add(websocket)
    try:
        # Send initial state to the client
        await websocket.send(json.dumps({
            "type": "initial_state",
            "triggers": shared_state.triggers,
            "vlm_last": shared_state.vlm_last
        }))
        
        # Keep the connection alive and handle any incoming messages
        async for message in websocket:
            # Process any client messages if needed
            pass
            
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        if websocket in shared_state.connected_ws_clients:
            shared_state.connected_ws_clients.remove(websocket)

async def start_websocket_server():
    """Start the WebSocket server"""
    async with serve(websocket_handler, "localhost", 8765):
        await asyncio.Future()  # Run forever

def notify_clients(message):
    """Send notification to all connected WebSocket clients"""
    if not shared_state.connected_ws_clients:
        return
        
    data = json.dumps(message)
    
    # We can't directly use asyncio in a synchronous function,
    # so we'll create a one-off task for each notification
    for websocket in list(shared_state.connected_ws_clients):
        try:
            asyncio.run_coroutine_threadsafe(
                websocket.send(data),
                asyncio.get_event_loop()
            )
        except Exception:
            # Remove failed clients
            if websocket in shared_state.connected_ws_clients:
                shared_state.connected_ws_clients.remove(websocket)

def start_fastapi():
    """Start the FastAPI server"""
    # Create event loop for this thread
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    # If JetStream is enabled, initialize it
    if CFG.get("jetstream", {}).get("enabled", False):
        try:
            loop.run_until_complete(js_pub.start())
        except Exception:
            pass
    
    # Start the WebSocket server
    ws_task = loop.create_task(start_websocket_server())
    
    # Start uvicorn server for FastAPI
    config = uvicorn.Config(app, host="0.0.0.0", port=8000, loop=loop)
    server = uvicorn.Server(config)
    
    try:
        loop.run_until_complete(server.serve())
    finally:
        ws_task.cancel()
        loop.close()

# Start FastAPI in a separate thread
fastapi_thread = Thread(target=start_fastapi, daemon=True)
fastapi_thread.start()

# Streamlit app
st.set_page_config(page_title="Rule V1 Demo - WebRTC", layout="wide")

st.sidebar.header("Controls")
shared_state.room = st.sidebar.text_input("Room label", value="Living")

# YOLO options
shared_state.use_yolo = st.sidebar.checkbox("Enable YOLO detector", value=True)
shared_state.show_dets = st.sidebar.checkbox("Show detections (YOLO)", value=True)
shared_state.yolo_backend = st.sidebar.selectbox("YOLO backend", ["ultralytics", "opencv_dnn"], index=0)
shared_state.yolo_model_path = st.sidebar.text_input("YOLO model path (optional)", value="")
shared_state.yolo_conf = st.sidebar.slider("YOLO confidence", 0.0, 1.0, 0.3, 0.01)

# Camera options
res_label = st.sidebar.selectbox("Resolution", options=["640x480", "1280x720", "1920x1080"], index=0)
res_map = {"640x480": (640, 480), "1280x720": (1280, 720), "1920x1080": (1920, 1080)}
shared_state.res_w, shared_state.res_h = res_map[res_label]
shared_state.cam_index = st.sidebar.number_input("Camera index (OpenCV)", min_value=0, max_value=10, value=0, step=1)

# Initialize the detector when options change
if st.sidebar.button("Apply Settings"):
    init_detector()

# Initialize detector on first run
if detector is None:
    init_detector()

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Camera")
    st.write("Video stream is now handled by a separate FastAPI sidecar service.")
    
    # Display the MJPEG stream from the FastAPI server
    st.markdown(f"""
    <div style="width: 100%;">
        <img src="http://localhost:8000/video" style="width: 100%;" />
    </div>
    """, unsafe_allow_html=True)
    
    # Debug info
    with st.sidebar.expander("Detections", expanded=False):
        dets = shared_state.last_detections
        if dets:
            st.write([{"label": d.get("label"), "conf": round(float(d.get("conf", 0.0)), 3)} for d in dets[:20]])
        else:
            st.write("No detections yet.")
            
    with st.sidebar.expander("VLM debug", expanded=False):
        vlm_last = shared_state.vlm_last
        if vlm_last:
            st.write(vlm_last)
        else:
            st.write("No VLM calls yet.")

# Triggers in sidebar
with st.sidebar.expander("Triggers", expanded=True):
    if st.button("Reset triggers & cooldowns"):
        shared_state.triggers = []
        shared_state.vlm_last = None
        shared_state.trigger_attempts = []
        try:
            kv.clear_cooldowns()
            engine.reset()
        except Exception:
            pass
    
    items = shared_state.triggers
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
    attempts = shared_state.trigger_attempts
    if attempts:
        st.write(f"Failed attempts: {len(attempts)}")
        for a in reversed(attempts[-3:]):  # Show last 3 attempts
            st.write(f"L {a.get('rule_key', '')} - {a.get('vlm_decision', '')} ({a.get('vlm_confidence', 0):.2f})")

with col2:
    st.subheader("Video Display")
    # Show video clips from recent triggers
    items = shared_state.triggers
    for t in reversed(items[-3:]):  # Show last 3 videos
        clip_path = t.get("evidence_clip_path", "")
        if clip_path and os.path.exists(clip_path):
            st.video(clip_path)

# Cleanup function for proper shutdown
def handle_shutdown():
    shared_state.running = False
    # Give threads time to clean up
    time.sleep(0.5)

# Register shutdown handler
atexit.register(handle_shutdown)

# Add auto-refresh to update the Streamlit UI
st.markdown("""
<script>
    // Refresh page every 5 seconds to update UI state
    setTimeout(function() {
        window.location.reload();
    }, 5000);
</script>
""", unsafe_allow_html=True)

# Import atexit for cleanup
import atexit