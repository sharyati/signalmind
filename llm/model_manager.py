"""Local-LLM status, hardware-aware model suggestions, and a single guarded generate() entry point."""
from __future__ import annotations

import os
import shutil
import subprocess

from llm.ollama_client import LLMUnavailable, OllamaClient

# Sizes are approximate Ollama download sizes at default 4-bit quantisation; always confirm on ollama.com/library.
TIERS = [
    (0, 9, "Low memory (<= 8 GB RAM)", [("llama3.2:3b", "~2.0 GB"), ("qwen3:1.7b", "~1.4 GB"), ("gemma3:1b", "~0.8 GB")]),
    (9, 20, "Normal (16 GB RAM)", [("qwen3:4b", "~2.6 GB"), ("gemma3:4b", "~3.3 GB"), ("llama3.1:8b", "~4.7 GB")]),
    (20, 10_000, "Higher performance (24 GB+ RAM)", [("qwen3:8b", "~5.2 GB"), ("gemma3:12b", "~8.1 GB"), ("qwen3:14b", "~9 GB")]),
]


def system_ram_gb() -> float | None:
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:
        pass
    try:  # macOS
        return round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / 1024 ** 3, 1)
    except Exception:
        pass
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except Exception:
        return None


def recommend(ram_gb: float | None) -> dict:
    if ram_gb is None:
        return {"tier": "Unknown RAM - start with the smallest option", "models": TIERS[0][3]}
    for lo, hi, name, models in TIERS:
        if lo <= ram_gb < hi:
            return {"tier": name, "models": models}
    return {"tier": TIERS[-1][2], "models": TIERS[-1][3]}


def ollama_binary() -> str | None:
    return shutil.which("ollama") or ("/Applications/Ollama.app" if os.path.exists("/Applications/Ollama.app") else None)


class ModelManager:
    def __init__(self, settings):
        self.settings = settings
        self.client = OllamaClient(settings.llm_host)

    def status(self) -> dict:
        installed = ollama_binary() is not None
        running = self.client.is_running()
        models = []
        if running:
            try:
                models = self.client.list_models()
            except LLMUnavailable:
                running = False
        names = [m["name"] for m in models]
        sel = self.settings.llm_model
        ready = bool(self.settings.llm_enabled and running and sel and sel in names)
        if not self.settings.llm_enabled:
            msg = "LLM disabled in settings - extractive fallback in use."
        elif not installed and not running:
            msg = "Ollama is not installed - extractive fallback in use."
        elif not running:
            msg = "Ollama is installed but its service is not running (open the Ollama app or run `ollama serve`)."
        elif not names:
            msg = "Ollama is running but no model is downloaded yet (e.g. `ollama pull llama3.2:3b`)."
        elif not sel:
            msg = "Ollama is running - choose an installed model in Settings."
        elif sel not in names:
            msg = f"Selected model '{sel}' is not installed."
        else:
            msg = f"Ready: {sel}"
        return {"installed": installed, "running": running, "models": models, "selected": sel, "ready": ready, "message": msg}

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> tuple[str, dict] | None:
        """Returns (text, meta) or None when no LLM is usable. Never raises for an unavailable/failed LLM."""
        if not self.status()["ready"]:
            return None
        s = self.settings
        try:
            import time
            t = time.perf_counter()
            text = self.client.chat(s.llm_model, system, prompt, s.temperature, s.num_ctx, s.max_output_tokens, json_mode)
            return text, {"model": s.llm_model, "seconds": round(time.perf_counter() - t, 2)}
        except LLMUnavailable:
            return None
