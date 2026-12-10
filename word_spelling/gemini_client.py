"""Gemini client for both the image reading and the PDDL writing.

Uses gemini-robotics-er2/vlm.py's GeminiVLM (the google-genai SDK) when it can be imported.
google-genai needs Python >= 3.9, so on older machines (e.g. the ROS / frankapy PC on 3.8) this
falls back to GeminiREST: the same generate_json() call made directly against the REST API with
only the standard library. Both read the key from GEMINI_API_KEY (or GOOGLE_API_KEY).
"""
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gemini-robotics-er2"))

API = "https://generativelanguage.googleapis.com/{version}/models/{model}:generateContent"


def make_client(model_cfg: dict):
    args = (model_cfg["model_id"], model_cfg["api_version"],
            model_cfg["requests_per_minute"], model_cfg["rate_limit_retries"])
    try:
        import google.genai  # noqa: F401
    except ImportError:
        print("  (google-genai not installed; calling the Gemini REST API directly)", file=sys.stderr)
        return GeminiREST(*args)
    import vlm
    return vlm.GeminiVLM(*args)


# ================================================================ schema

def gemini_schema(model) -> dict:
    """Pydantic model (v1 or v2) -> Gemini responseSchema (OpenAPI subset, no $ref, no titles)."""
    raw = model.model_json_schema() if hasattr(model, "model_json_schema") else model.schema()
    defs = {**raw.get("$defs", {}), **raw.get("definitions", {})}

    def conv(s):
        if "$ref" in s:
            return conv(defs[s["$ref"].split("/")[-1]])
        if "allOf" in s and len(s["allOf"]) == 1:
            return conv(s["allOf"][0])
        out = {}
        t = s.get("type")
        if t:
            out["type"] = t.upper()
        if "enum" in s:
            out["enum"] = [str(v) for v in s["enum"]]
        if "description" in s:
            out["description"] = s["description"]
        if t == "object":
            out["properties"] = {k: conv(v) for k, v in s.get("properties", {}).items()}
            if s.get("required"):
                out["required"] = list(s["required"])
        if t == "array":
            out["items"] = conv(s.get("items", {}))
        return out

    return conv(raw)


# ================================================================ client

class GeminiREST:
    """Same interface as vlm.GeminiVLM.generate_json, without the SDK."""

    def __init__(self, model_id, api_version="v1beta", requests_per_minute=0, rate_limit_retries=5,
                 timeout=120):
        self.key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.url = API.format(version=api_version, model=model_id)
        self.min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self.rate_limit_retries = rate_limit_retries
        self.timeout = timeout
        self._last_call = None

    def _wait_for_slot(self):
        if self._last_call is not None and self.min_interval:
            wait = self._last_call + self.min_interval - time.monotonic()
            if wait > 0:
                print(f"  (waiting {wait:.0f}s to stay under the rate limit)", file=sys.stderr)
                time.sleep(wait)
        self._last_call = time.monotonic()

    def request_body(self, system, images, text, schema) -> dict:
        parts = [{"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(b).decode("ascii")}}
                 for b in images]
        parts.append({"text": text})
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json",
                                 "responseSchema": gemini_schema(schema)},
        }

    def generate_json(self, system, images, text, schema) -> dict:
        data = json.dumps(self.request_body(system, images, text, schema)).encode("utf-8")
        for retry in range(self.rate_limit_retries + 1):
            self._wait_for_slot()
            req = urllib.request.Request(self.url, data=data, method="POST", headers={
                "Content-Type": "application/json", "x-goog-api-key": self.key})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")
                if e.code != 429 or retry == self.rate_limit_retries:
                    raise RuntimeError(f"Gemini API error {e.code}: {body[:500]}") from None
                if "PerDay" in body:
                    raise RuntimeError("Daily free-tier quota used up for this model; "
                                       "try again tomorrow or enable billing.") from None
                m = re.search(r"retry in ([\d.]+)s", body) or re.search(r'"retryDelay":\s*"([\d.]+)s"', body)
                delay = (float(m.group(1)) if m else 30.0) + 1.0
                print(f"  (rate limited; retrying in {delay:.0f}s)", file=sys.stderr)
                time.sleep(delay)
                continue
            try:
                parts = resp["candidates"][0]["content"]["parts"]
                return json.loads("".join(p.get("text", "") for p in parts))
            except (KeyError, IndexError):
                # same kind of error vlm.ask_until_agree / goal_gen already retry on
                raise ValueError(f"no answer in the response: {json.dumps(resp)[:300]}")
        raise RuntimeError("rate limited too many times")
