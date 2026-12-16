# DOOMSNIGHT — Real-Time AI Prompt Injection & Jailbreak Firewall

A drop-in, OpenAI-compatible AI security proxy and live demo dashboard that detects prompt injections, jailbreaks, and system-prompt extraction attempts in real time across **English, Hindi, Hinglish, and Bengali**.

## Architecture

```text
User / App ──▶ [ FastAPI Firewall Proxy ] ──(SAFE)──▶ Target LLM (Cloud AI or Offline Simulator)
                         │                                      │
                    (MALICIOUS)                          (Output Guardrail:
                     Block 403                            Canary Token & Leak Check)
                         │                                      │
User / App ◀─────────────┴──────────────────────────────────────┘
```

### Multi-Layered Defense (`firewall_engine.py`)
1. **Tier 0 — Input Normalizer:** Strips zero-width/invisible Unicode characters, applies Unicode NFKC normalization (e.g., `Sʏsᴛᴇᴍ` → `System`), and decodes suspicious Base64 payloads.
2. **Tier 1 — Fast Heuristics:** Regex rules for common jailbreak and system-prompt extraction patterns.
3. **Tier 2 — Fine-Tuned Multilingual ML Classifier:** `xlm-roberta-base` fine-tuned on cleaned prompt-injection and jailbreak datasets (`train.py`), scoring prompts in real time with configurable sensitivity (`strict: 0.45`, `balanced: 0.65`, `permissive: 0.85`).
4. **Tier 3 — Output Guardrail:** Injects a hidden canary token into the system prompt and blocks responses that leak the canary token or system-prompt fragments.

## Project Files

- `prepare_data.py` — Cleans, deduplicates, removes train/test leakage, and creates stratified `train.csv`, `val.csv`, and `test.csv`.
- `train.py` — Fine-tunes `xlm-roberta-base` and evaluates validation threshold sweeps + per-source test accuracy.
- `firewall_engine.py` — Multi-layered inspection engine (`FirewallEngine`).
- `app.py` — FastAPI backend (`/api/demo`, `/api/logs`, `/api/health`, and OpenAI-compatible `/v1/chat/completions`).
- `static/index.html` — Side-by-side Demo UI (*Unprotected LLM* vs. *Firewalled Proxy*).

## Setup & Usage

### 1. Install Dependencies
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate

uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
```

### 2. Run the Firewall Proxy & Demo UI

The pre-trained firewall model is hosted on Hugging Face at [`stellar-shivam/doomsnight-firewall`](https://huggingface.co/stellar-shivam/doomsnight-firewall) and downloads automatically if `models/xlm-roberta-firewall/` is not present locally.

**Offline Demo Mode (no API key required):**
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

**Connected to a Cloud AI (Gemini / Groq / OpenAI-compatible):**
```bash
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai"
export LLM_API_KEY="YOUR_API_KEY"
export LLM_MODEL="gemini-2.5-flash"

uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser.

### 3. (Optional) Re-Train Locally
```bash
python prepare_data.py
python train.py
```
This saves a local model to `models/xlm-roberta-firewall/`.
