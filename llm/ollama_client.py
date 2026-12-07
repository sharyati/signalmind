"""Minimal Ollama HTTP client (local only). Never pulls models; only talks to an already-running local service."""
from __future__ import annotations

import re

import requests


class LLMUnavailable(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, host: str = "http://localhost:11434", timeout: float = 180.0):
        self.host, self.timeout = host.rstrip("/"), timeout

    def is_running(self) -> bool:
        try:
            return requests.get(f"{self.host}/api/tags", timeout=2).status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[dict]:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            return [{"name": m["name"], "size_gb": round(m.get("size", 0) / 1e9, 2)} for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError) as exc:
            raise LLMUnavailable(f"Cannot reach Ollama at {self.host}: {exc}") from exc

    def chat(self, model: str, system: str, prompt: str, temperature: float = 0.2, num_ctx: int = 4096,
             num_predict: int = 700, json_mode: bool = False) -> str:
        body = {"model": model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict}}
        if json_mode:
            body["format"] = "json"
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
            text = r.json()["message"]["content"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise LLMUnavailable(f"Ollama request failed: {exc}") from exc
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # strip reasoning blocks (e.g. qwen3)
