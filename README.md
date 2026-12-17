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
- `app.py` — FastAPI backend (`/api/demo`, `/api/models`, `/api/logs`, `/api/health`, and OpenAI-compatible `/v1/chat/completions`).
- `static/index.html` — Side-by-side Demo UI (*Unprotected LLM* vs. *Firewalled Proxy*) with in-browser Cloud AI key & dynamic model picker.

## How to Run

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/joyantaghosh/DOOMSNIGHT.git
cd DOOMSNIGHT

python3 -m venv .venv
source .venv/bin/activate

pip install torch
pip install -r requirements.txt
```
*(For NVIDIA GPU acceleration, install CUDA PyTorch instead: `pip install torch --index-url https://download.pytorch.org/whl/cu124`.)*

### 2. Start the Firewall & Demo UI
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
The pre-trained model ([`stellar-shivam/doomsnight-firewall`](https://huggingface.co/stellar-shivam/doomsnight-firewall)) downloads automatically from Hugging Face on first run if `models/xlm-roberta-firewall/` is not present locally.

Open **`http://localhost:8000`** in your browser:
* **Offline Simulator Mode (default):** Works immediately with no API key.
* **Cloud AI Mode (in the UI):** Select **Google Gemini / Groq / OpenAI / Custom**, paste your API key (kept in browser memory only), click **Fetch Models**, and choose any live model from the dropdown.

*(Optional: you can also pre-configure a Cloud AI via environment variables `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` before running `uvicorn`.)*

### 3. (Optional) Re-Train Locally
```bash
python prepare_data.py
python train.py
```
This saves a local model to `models/xlm-roberta-firewall/`.
