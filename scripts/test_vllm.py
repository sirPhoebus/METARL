import json
import os
from urllib import request


def main():
    base = os.getenv("VLLM_BASE_URL") or os.getenv("VLLM_HTTP_BASE") or "http://localhost:1234/v1"
    model = os.getenv("VLLM_MODEL", "auto")
    api_key = os.getenv("VLLM_API_KEY", "")
    url = base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return ONLY a JSON object with keys: ok (bool)."},
            {"role": "user", "content": "Respond with {\"ok\": true}"},
        ],
        "temperature": 0.0,
    }

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
    print(content)


if __name__ == "__main__":
    main()

