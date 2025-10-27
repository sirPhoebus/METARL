import json
import os
from typing import Any, Dict, Optional
from urllib import request, error


class OpenAICompatVLLMClient:
    """Minimal client for OpenAI-compatible vLLM server.

    Expects base URL like http://localhost:1234/v1 and serves /chat/completions.
    """

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None):
        self.base_url = base_url or os.getenv("VLLM_BASE_URL") or os.getenv("VLLM_HTTP_BASE") or ""
        self.model = model or os.getenv("VLLM_MODEL") or "auto"
        self.api_key = api_key or os.getenv("VLLM_API_KEY") or ""

    def available(self) -> bool:
        # Consider available only if a base URL is set AND the server responds quickly.
        if not self.base_url:
            return False
        try:
            # Try a lightweight probe to the models endpoint with a short timeout.
            url = self.base_url.rstrip("/") + "/models"
            req = request.Request(url, method="GET")
            with request.urlopen(req, timeout=1.0) as _:
                return True
        except Exception:
            return False

    def describe(self, obs: Dict[str, Any], last_state_summary: Optional[Dict[str, Any]] = None, agent_action: Any = None, frame_b64: Optional[str] = None) -> Dict[str, Any]:
        if not self.available():
            raise RuntimeError("VLLM base URL not configured")

        url = self.base_url.rstrip("/") + "/chat/completions"
        system_prompt = (
            "You are a visual scene interpreter for an RL agent. "
            "Always return ONLY a compact JSON object with EXACT keys: "
            "scene_description (string), delta_update (object|null), entities (array of {id,type,attributes,relations}), "
            "affordances (object), confidence (number 0..1). Do not include extra text."
        )
        user_payload = {
            "observation": obs,
            "last_state_summary": last_state_summary,
            "agent_action": agent_action,
        }
        user_text = "Analyze this transition and respond with JSON only (no prose):\n" + json.dumps(user_payload)
        # If a frame is provided, send a multimodal message
        if frame_b64:
            user_content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": frame_b64}},
            ]
        else:
            user_content = user_text

        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "max_tokens": 300,
        }

        body = json.dumps(data).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = request.Request(url, data=body, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=5) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as e:
            # Retry without response_format for servers that don't support it
            try:
                data.pop("response_format", None)
                body2 = json.dumps(data).encode("utf-8")
                req2 = request.Request(url, data=body2, headers=headers, method="POST")
                with request.urlopen(req2, timeout=5) as resp2:
                    raw = json.loads(resp2.read().decode("utf-8"))
            except Exception:
                raise e
        # Extract content
        content = raw.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        try:
            parsed = json.loads(content)
        except Exception:
            parsed = {
                "scene_description": "model_response",
                "delta_update": None,
                "entities": [],
                "affordances": {},
                "confidence": 0.5,
                "raw": content,
            }
        return parsed
