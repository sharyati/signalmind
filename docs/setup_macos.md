# macOS (Apple Silicon) setup and model guide

## 1. Inspect your Mac (read-only)
```bash
cd SignalMind
python3 scripts/inspect_environment.py      # RAM, macOS, Python, disk, Ollama, VS Code, packages, model tier
```
Use **Python 3.11 or 3.12** (`brew install python@3.12` if yours is newer/older). Plan for ≈ 5-10 GB free disk.

## 2. Environment and dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt            # arm64 wheels exist for all of these
python -m spacy download en_core_web_sm    # optional but recommended (better NER)
python -c "import platform; print(platform.machine())"   # expect: arm64
```
If `chromadb` fails to install, SignalMind automatically falls back to a NumPy vector store. If `sentence-transformers` fails or you are offline, it falls back to LSA embeddings. Both fallbacks are labelled in the UI and reports.

## 3. First run
```bash
python scripts/run_pipeline.py             # builds everything from the synthetic demo corpus (~10 s)
streamlit run app.py                       # opens http://localhost:8501
python -m pytest -q                        # optional: run the tests
```
Stop with **Ctrl+C** in the terminal. Restart with the same `streamlit run app.py`. Offline use works after the one-time downloads.

## 4. Ollama: four different things
1. **Installing Ollama** - the app/service (`brew install --cask ollama` or ollama.com). Costs nothing, uses no RAM until a model runs.
2. **Downloading a model** - `ollama pull <name>`; this is the only large download and SignalMind never does it for you.
3. **Running a model** - happens when a request arrives; the model loads into RAM and unloads after idle time. Do not run two large models at once.
4. **Connecting SignalMind** - open *Settings → Local LLM* and pick an installed model. Status messages tell you which step is missing.

Memory tiers (sizes approximate - confirm on ollama.com/library and read the licence before pulling):

| Mac RAM | Configuration | Example models |
|---|---|---|
| 8 GB | **Low-memory:** small model, `num_ctx` 2048-4096, close other heavy apps | `llama3.2:3b` (~2 GB), `qwen3:1.7b`, `gemma3:1b` |
| 16 GB | **Normal** | `qwen3:4b`, `gemma3:4b`, `llama3.1:8b` (~4.7 GB) |
| 24 GB+ | **Higher performance (optional)** | `qwen3:8b`, `gemma3:12b` |

Reasoning models (e.g. qwen3) emit `<think>` blocks; SignalMind strips them. **No LLM? Everything still works:** vector/keyword search, graph exploration, extractive answers, template hypotheses.

## 5. Troubleshooting
| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` | activate the venv (`source .venv/bin/activate`) and `pip install -r requirements.txt` |
| Slow/failed `torch` install | check Python is 3.11/3.12 and `platform.machine()` is `arm64` (not an Intel/Rosetta shell) |
| spaCy model missing | `python -m spacy download en_core_web_sm` (optional) |
| "Ollama is installed but its service is not running" | open the Ollama app or run `ollama serve` |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| Stale results after changing settings | Settings → *Reprocess everything*, or `python scripts/run_pipeline.py --force` |
| Reset everything | delete the `data/` contents except `sample_corpus/` and re-run the pipeline |
