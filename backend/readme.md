# PromptGuard backend

FastAPI serves the browser pages and JSON endpoints. The server imports
ml.firewall_engine for inference and loads the model once on startup.

From the repository root with the virtual environment active, run

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive endpoint schemas.

- `GET /api/health` reports model, device and retrieval count.
- `POST /api/inspect` returns an inspection report.
- `POST /api/demo` compares protected and direct replies. Cloud mode sends
the original input to the provider for the direct comparison.
- `POST /v1/chat/completions` is the guarded proxy.
- `GET /api/logs` returns recent entries for the current browser session.

Use one worker to avoid duplicate model loads. Logs reset on restart.
Keep local mode bound to loopback because it accepts custom provider URLs.
Run python -m deploy.smoke with the complete V2 and RAG assets installed
to test the public-mode restrictions locally without contacting a provider.
