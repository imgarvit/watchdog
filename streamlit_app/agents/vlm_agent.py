import base64
import io
from typing import Dict, List, Optional

from PIL import Image


class VLMResult:
    def __init__(self, decision: str = "unknown", confidence: str = "low", label: str = "", reasoning: str = ""):
        self.decision = decision  # yes|no|unknown
        self.confidence = confidence  # high|medium|low
        self.label = label
        self.reasoning = reasoning


class VLMAgent:
    """Interface for a VLM agent. This stub returns unknown.

    Swap the `infer` method to call a real VLM (local or API) with crops + context.
    """

    def __init__(self, model: str = "gpt-4o", api_key_env: str = "OPENAI_API_KEY"):
        self.model = model
        self.api_key_env = api_key_env
        self._client = None
        try:
            import os
            from pathlib import Path
            from dotenv import load_dotenv  # type: ignore

            # Try to load a .env file located two levels up from this file
            env_path = Path(__file__).resolve().parents[2] / ".env"
            if env_path.exists():
                load_dotenv(dotenv_path=str(env_path))
            else:
                try:
                    load_dotenv()
                except Exception:
                    pass

            # Store raw API key; we'll use requests to call the REST API.
            self._api_key = os.environ.get(api_key_env, "")
            if self._api_key:
                print(f"[VLM] OPENAI_API_KEY loaded: {self._api_key[:6]}******")
            else:
                print(f"[VLM] OPENAI_API_KEY not found in env; looked at: {env_path}")
        except Exception as e:
            print(f"[VLM] error initializing VLM client: {e}")
            self._api_key = ""

    def jsonify(self, v):
        import re 
        import json 
        object_extract_regex = re.compile(r"(?s)\{.*\}")
        object_regex = re.compile(r",\s*}")
        array_regex = re.compile(r",\s*]")

        v = object_extract_regex.findall(v)[0]
        v = object_regex.sub("}", v)
        v = array_regex.sub("]", v)
        return json.loads(v)

    def infer(
        self,
        frames: List,  # list of numpy images
        context: Dict,  # e.g., track ids, distance series
        question: str = "Is the dog eating the sock?",
    ) -> VLMResult:
        # If API key is not configured, fall back to unknown
        if not getattr(self, "_api_key", ""):
            print("[VLM] no client configured (missing OPENAI_API_KEY?)")
            return VLMResult("unknown", "low", label="dog_eating_sock", reasoning="no_api_key")

        # Prepare images as base64 PNGs (limit to a few frames to keep request small)
        b64_images: List[str] = []
        for img in frames[:6]:
            try:
                pil = Image.fromarray(img[..., ::-1]) if hasattr(img, "shape") else Image.open(io.BytesIO(img))
                buf = io.BytesIO()
                pil.save(buf, format="PNG")
                b64_images.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
            except Exception:
                continue

        content: List[Dict] = []
        sys_prompt = (
            "You are a concise safety/action classifier. "
            "Given one or more images and a short question, choose exactly one of: yes, no, or unknown, and provide a confidence label among {high, medium, low}. "
            "Return ONLY valid JSON (no surrounding commentary) with the keys: decision, confidence, reasoning. "
            "IMPORTANT: For machine triggers, the `decision` field MUST be exactly one of the enum strings: \"detected\", \"not_detected\", or \"unknown\". "
            "The `confidence` field MUST be a floating point number between 0.0 and 1.0 (higher is more confident). "
            "The reasoning field MUST describe what you see in the images that supports your decision. "
            "For each image include a short observation in the reasoning (reference images as image_0, image_1, ...), listing detected objects (for example: phone, person, hand), approximate location in the frame (left/center/right/top/bottom), and whether objects are interacting (e.g., holding, near face). "
            "Keep reasoning concise but specific to the visible pixels and avoid guessing unseen context."
        )

        user_prompt = (
            question
            + "\nReturn JSON: {decision: \"detected\"|\"not_detected\"|\"unknown\", confidence: 0.0-1.0, reasoning: string}."
            + "\nMake the reasoning a short, factual description that lists per-image observations (image_0: ..., image_1: ...)."
            + "\nIf you are uncertain, answer 'unknown' and explain which image(s) are ambiguous in the reasoning."
        )

        # Build a Responses API payload: an input array with text + image items
        try:
            import requests
            import json
            import re

            # Compose input: include system prompt then the user prompt + images
            input_items = []
            # system instruction as its own input entry
            input_items.append({"role": "system", "content": [{"type": "input_text", "text": sys_prompt}]})

            user_content: List[Dict] = []
            user_content.append({"type": "input_text", "text": user_prompt})
            for b64 in b64_images:
                user_content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})

            input_items.append({"role": "user", "content": user_content})

            payload = {
                "model": self.model,
                "input": input_items,
                "max_output_tokens": 200,
            }

            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }

            resp = requests.post("https://api.openai.com/v1/responses", headers=headers, data=json.dumps(payload), timeout=60)
            try:
                resp.raise_for_status()
            except Exception as http_e:
                # print response body for debugging then re-raise
                text_body = resp.text
                try:
                    pretty = json.dumps(resp.json(), indent=2)
                except Exception:
                    pretty = text_body
                print(f"[VLM] HTTP {resp.status_code} error from OpenAI Responses API:")
                print(pretty)
                print("[VLM] request payload:\n", json.dumps(payload))
                raise

            j = resp.json()
            print("response received from VLM: ", j)

            # Extract textual output (Responses API may use output_text or output list)
            text = ""
            text = j.get("output", [{"content": {"text": None}}])[0]["content"][0]["text"]

            # Log extracted text before parsing
            print("[VLM] extracted text (first 2000 chars):\n", (text or "(empty)")[:2000])

            # Fallback: try older choices/message shapes
            if not text:
                if isinstance(j.get("choices"), list) and len(j.get("choices")) > 0:
                    ch = j["choices"][0]
                    if isinstance(ch.get("message"), dict):
                        text = ch["message"].get("content", "") or ""
                    else:
                        text = ch.get("text", "") or ""

            # Log final text fallback result
            print("[VLM] final text used for parsing (first 2000 chars):\n", (text or "(empty)")[:2000])

            # Parse JSON-ish response
            dec = "unknown"
            conf_label = "low"
            reasoning = ""
            try:
                data = self.jsonify(text)
                dec = str(data.get("decision", dec)).lower()
                conf_label = str(data.get("confidence", conf_label)).lower()
                reasoning = str(data.get("reasoning", reasoning))
            except Exception as e:
                print("got the following error :", e)
                tl = text.lower()
                if "yes" in tl:
                    dec = "yes"
                elif "no" in tl:
                    dec = "no"
                if "high" in tl:
                    conf_label = "high"
                elif "medium" in tl:
                    conf_label = "medium"
                elif "low" in tl:
                    conf_label = "low"
                m = re.search(r"reason(ing)?[:\-\s]+(.+)$", text, re.IGNORECASE)
                if m:
                    reasoning = m.group(2)[:400]

            # Normalize decision into enum expected by triggers: detected|not_detected|unknown
            dec_norm = (dec or "").strip().lower()
            if dec_norm in ("detected", "not_detected", "unknown"):
                dec = dec_norm
            else:
                # heuristics to map free-form text to enum
                if any(k in dec_norm for k in ("detect", "holding", "phone", "present", "yes", "on a call", "holding phone", "phone to ear")):
                    dec = "detected"
                elif any(k in dec_norm for k in ("no", "not", "absent", "none", "not detected")):
                    dec = "not_detected"
                else:
                    dec = "unknown"

            # Normalize confidence to numeric string 0.0-1.0 if possible
            conf_norm = str(conf_label).strip().lower()
            try:
                # if it's already numeric
                conf_val = float(conf_norm)
                # clamp
                conf_val = max(0.0, min(1.0, conf_val))
            except Exception:
                # map descriptive labels to numbers
                if conf_norm in ("high",):
                    conf_val = 0.95
                elif conf_norm in ("medium", "med"):
                    conf_val = 0.6
                elif conf_norm in ("low",):
                    conf_val = 0.25
                else:
                    # default low confidence
                    conf_val = 0.5

            # Return confidence as a stringified number for backward compat
            conf_label = f"{conf_val:.2f}"
            print("here are the VLM results :", conf_label, dec, )
            return VLMResult(decision=dec, confidence=conf_label, label="person_phone", reasoning=reasoning)
        except Exception as e:
            # If this is an HTTP error from requests, try to print the full
            # response body to help debugging (e.g., why the API returned 400).
            try:
                import requests as _requests
                if isinstance(e, _requests.exceptions.HTTPError) and hasattr(e, 'response') and e.response is not None:
                    resp = e.response
                    resp_text = getattr(resp, 'text', '')
                    try:
                        parsed = json.loads(resp_text)
                        pretty = json.dumps(parsed, indent=2)
                    except Exception:
                        pretty = resp_text
                    short = (pretty[:1000] + '...') if len(pretty) > 1000 else pretty
                    return VLMResult("unknown", "low", label="dog_eating_sock", reasoning=f"http_error {resp.status_code}: {short}")
            except Exception:
                pass
            print("[VLM] error:", repr(e))
            return VLMResult("unknown", "low", label="dog_eating_sock", reasoning=f"api_error: {e}")