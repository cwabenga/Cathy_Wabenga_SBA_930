"""Minimal Groq API adapter. No browsing or external tools are enabled."""
import os
import time
import requests

API_URL = "https://api.groq.com/openai/v1/chat/completions"


def model_ids():
    a = os.getenv("MODEL_A", "openai/gpt-oss-20b").strip()
    b = os.getenv("MODEL_B", "openai/gpt-oss-120b").strip()
    if not a or not b or a == b:
        raise ValueError("Choose two distinct, nonempty model IDs")
    return a, b


def call_model(model: str, messages: list[dict], max_tokens: int = 1500) -> dict:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GROQ_API_KEY in your local .env file")
    started = time.monotonic()
    try:
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "messages": messages, "temperature": 0.2,
                  "max_completion_tokens": max_tokens},
            timeout=90,
        )
    except requests.RequestException as exc:
        raise RuntimeError("Groq connection failed; check network and retry") from exc
    if not response.ok:
        # Never log headers, secrets or the untrusted provider error body.
        raise RuntimeError(f"Groq returned HTTP {response.status_code}; check account, model or limits")
    try:
        payload = response.json()
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty model response")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("No usable model answer; inspect token budget or provider settings") from exc
    return {"requested_model": model, "returned_model": payload.get("model", model),
            "response": content, "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage", {}), "latency_seconds": round(time.monotonic() - started, 3)}
