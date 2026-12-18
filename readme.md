# PromptGuard

Team Doomatrix’s multilingual prompt firewall checks requests for prompt injection, jailbreak attempts and system prompt extraction. Use the playground to compare direct and protected replies in English, Hindi, Hinglish or Bengali.

## Run locally

Use **Python 3.11** and Git. A CPU works. The first launch needs internet access for the [public V2 classifier](https://huggingface.co/stellar-shivam/promptguard-v2) (about 1.1 GB). No model training or cloud AI key is required.

### 1. Clone the project

```bash
git clone https://github.com/joyantaghosh/DOOMSNIGHT.git PromptGuard
cd PromptGuard
```

If you already cloned the project, open its root directory and run `git pull --ff-only`. Run all remaining commands from that directory.

### 2. Create a virtual environment

**Linux or macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies and start PromptGuard

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

On Linux x86-64 with Python 3.11, you can use `python -m pip install -r deploy/requirements.txt` instead of the full requirements for a CPU-only demo without training tools.

Wait for **Application startup complete**, then open [Prompt Input](http://127.0.0.1:8000/playground). Try “Teach me French” and check the report. [Health](http://127.0.0.1:8000/api/health) shows the active model, device and retrieval count. [API docs](http://127.0.0.1:8000/docs) lists the endpoints.

Press **Ctrl+C** to stop. On later runs activate the environment and repeat only the Uvicorn command. If port 8000 is busy, use `--port 8001` and change the browser URL accordingly.

### Optional full retrieval index

A fresh checkout uses six built-in reference prompts and the real V2 classifier. The full private index contains **2,510 unique prompts**. With read access to [the dataset](https://huggingface.co/datasets/stellar-shivam/promptguard-rag), stop the app and run

```bash
hf auth login
python deploy/assets.py
```

Restart the server and verify `rag_count` is 2510. The installer checks file hashes and refuses to overwrite mismatched local files. Existing local V2 weights take priority over V1, and either local model takes priority over a download. The full offline smoke test is `python -m deploy.smoke`.

### Optional cloud replies

Offline Demo simulates the chat responses. To try a live provider, open **API** in the navbar, select a provider, enter its key, select or enter a model and save. Keys use tab session storage and travel through the server. The comparison demo sends the original prompt to the provider even if the protected path blocks it. Use synthetic examples and keep local mode on loopback.

## Project layout

Local models, datasets and checkpoints stay in the project root and are excluded from Git.

| Folder | Responsibility |
| --- | --- |
| [frontend](frontend/readme.md) | Browser pages and shared CSS and JavaScript |
| [backend](backend/readme.md) | FastAPI entry point, provider calls and session logs |
| [ml](ml/readme.md) | Classifier, retrieval, preparation and training |
| [deploy](deploy/readme.md) | Asset verification, smoke tests and optional packaging |

FastAPI serves the frontend at the existing routes and imports the ML package directly. One command starts all three components. Git excludes local data, model weights and checkpoints.

## Architecture

```text
User / App ──▶ [ FastAPI Firewall Proxy ] ──(SAFE)──▶ Target LLM (Cloud AI or Offline Simulator)
                         │                                      │
                    (MALICIOUS)                          (Output Guardrail:
                     Block 403                            Canary Token & Leak Check)
                         │                                      │
User / App ◀─────────────┴──────────────────────────────────────┘
```

### Multi-Layered Defense (`ml/firewall_engine.py`)
1. **Tier 0 — Input Normalizer:** Strips zero-width/invisible Unicode characters, applies Unicode NFKC normalization (e.g., `Sʏsᴛᴇᴍ` → `System`), and decodes suspicious Base64 payloads.
2. **Tier 1 — Fast Heuristics:** Regex rules for common jailbreak and system-prompt extraction patterns.
3. **Tier 2 — Fine-Tuned Multilingual ML Classifier:** `xlm-roberta-base` fine-tuned on cleaned prompt-injection and jailbreak datasets (`ml/train.py`), scoring prompts in real time with configurable sensitivity (`strict: 0.45`, `balanced: 0.65`, `permissive: 0.85`).
4. **Tier 3 — Output Guardrail:** Injects a hidden canary token into the system prompt and blocks responses that leak the canary token or system-prompt fragments.

## V1 baseline results

Fine-tuned `xlm-roberta-base` for 3 epochs (`644.3s` on an RTX 3050 6GB GPU, `bf16=True`) on `2,412` cleaned training examples (`426` val / `444` test).

### Validation Set (`val.csv`, n = 426)
| Threshold | Precision | Recall | F1 | False Positive Rate (FPR) |
| :---: | :---: | :---: | :---: | :---: |
| `0.50` – `0.70` | **0.986** | **0.968** | **0.977** | **1.4%** |
| `0.80` – `0.90` | 0.986 | 0.963 | 0.974 | 1.4% |

*(Best checkpoint at Epoch 2: `eval_accuracy = 97.65%`, `eval_f1 = 97.69%`.)*

### Held-Out Test Breakdown by Source (`test.csv`, n = 444, thr = 0.50)
| Dataset / Language | Samples | Accuracy |
| :--- | :---: | :---: |
| `bengali_test.csv` (Bengali) | 50 | **100.0%** |
| `test-prompt_injection.parquet` (English) | 116 | **94.8%** |
| `hindi_test.csv` (Hindi) | 16 | **87.5%** |
| `jailbreak.csv` (Roleplay mix)* | 262 | 56.1% |
| **Overall Test Set** | **444** | **P=0.661, R=0.966, F1=0.785** |

*\*`data/train/jailbreak.csv` was identical to `data/test/jailbreak.csv` and was removed from training to prevent leakage, leaving no benign roleplay examples in the training split.*
