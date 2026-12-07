"""Phase-1 hardware/software inspection (read-only; installs and downloads nothing).
Usage: python scripts/inspect_environment.py [--json]"""
from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.model_manager import ollama_binary, recommend, system_ram_gb  # noqa: E402
from llm.ollama_client import LLMUnavailable, OllamaClient  # noqa: E402


def run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def main() -> dict:
    ram = system_ram_gb()
    disk = shutil.disk_usage(Path.home())
    client = OllamaClient()
    running = client.is_running()
    try:
        models = client.list_models() if running else []
    except LLMUnavailable:
        models = []
    pys = {}
    for name in ("python3", "python3.10", "python3.11", "python3.12", "python3.13"):
        p = shutil.which(name)
        if p:
            pys[name] = {"path": p, "version": run([p, "--version"])}
    packages = {m: importlib.util.find_spec(m) is not None for m in
                ("numpy", "pandas", "sklearn", "networkx", "streamlit", "plotly", "chromadb", "sentence_transformers", "spacy", "fitz", "bs4", "pytest")}
    arch = platform.machine()
    info = {
        "macos": platform.mac_ver()[0] or platform.platform(), "chip": run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "architecture": arch, "apple_silicon": arch == "arm64", "ram_gb": ram, "free_disk_gb": round(disk.free / 1024 ** 3, 1),
        "python_running": sys.version.split()[0], "pythons_found": pys, "ollama_installed": ollama_binary() is not None, "ollama_running": running,
        "ollama_models": models, "vscode": bool(shutil.which("code") or Path("/Applications/Visual Studio Code.app").exists()),
        "git": bool(shutil.which("git")), "packages_installed": packages, "recommendation": recommend(ram),
        "storage_estimate_gb": {"python packages (torch dominates)": "2-3", "spaCy model + embedding model": "0.2", "local LLM (1-5 GB depending on tier)": "1-5", "total": "5-10"},
    }
    v = sys.version_info
    info["python_note"] = ("OK for all dependencies." if (v.major, v.minor) in ((3, 10), (3, 11), (3, 12)) else
                           "Python 3.11 or 3.12 is recommended: spaCy/PyTorch/ChromaDB wheels for newer versions can lag.")
    return info


if __name__ == "__main__":
    out = main()
    if "--json" in sys.argv:
        print(json.dumps(out, indent=2, default=str))
    else:
        for k, v in out.items():
            print(f"{k:24s} {v}")
