PromptGuard | Team Doomatrix

Run all commands from the project root. Use Python 3.11 and Git.

First setup on Linux or macOS
  python3.11 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt

On Windows PowerShell create the environment with py -3.11 -m venv .venv
and activate it with .\.venv\Scripts\Activate.ps1 before installing packages.

Start the application with the environment active
  python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/playground and enter a prompt. Press Ctrl+C to stop.
The first run downloads public V2 weights (about 1.1 GB) if no local model
exists. No cloud AI key is required. See README.md for private data access.

frontend/   Browser interface, styling and scripts
backend/    FastAPI server, routes and provider integration
ml/         Classification, retrieval, training and data preparation

Each folder has its own readme.txt. Local models, datasets and checkpoints
remain at the repository root and are excluded from Git.
