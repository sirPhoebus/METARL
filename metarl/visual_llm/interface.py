from typing import Dict, Any, Optional

from .http_client import OpenAICompatVLLMClient


class VisualLLM:
    """Strict Visual LLM interface using an OpenAI-compatible HTTP server.

    Requires a valid base URL (e.g., http://localhost:1234/v1). No local fallbacks.
    """

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None):
        self.client = OpenAICompatVLLMClient(base_url=base_url, model=model, api_key=api_key)
        self.enabled = self.client.available()

    def describe(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("VisualLLM not configured")
        obs = payload.get("frame_t") or payload.get("obs")
        last = payload.get("last_state_summary")
        act = payload.get("agent_action")
        frame_b64 = None
        # If payload carries explicit frame or obs includes an attached frame
        if isinstance(payload.get("frame_t"), str):
            frame_b64 = payload.get("frame_t")
        elif isinstance(obs, dict) and isinstance(obs.get("frame"), str):
            frame_b64 = obs.get("frame")
        return self.client.describe(obs=obs, last_state_summary=last, agent_action=act, frame_b64=frame_b64)
