"""Minimal client for a local Ollama server. Never contacts a remote host."""
import json

import requests

MODEL = "gemma3:4b"
URL = "http://127.0.0.1:11434"


class LLMError(RuntimeError):
    pass


def chat_json(system, user, schema):
    try:
        resp = requests.post(f"{URL}/api/chat", timeout=180, json={
            "model": MODEL, "stream": False, "format": schema, "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 900}})
        resp.raise_for_status()
        return json.loads(resp.json()["message"]["content"])
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise LLMError(f"Local model call failed: {exc}") from exc


def available():
    try:
        tags = requests.get(f"{URL}/api/tags", timeout=3).json()
        return any(m["name"] == MODEL for m in tags.get("models", []))
    except (requests.RequestException, ValueError):
        return False
