"""Run from the repository root with python -m deploy.smoke."""
import os
os.environ.update(PROMPTGUARD_PUBLIC="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                  HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from fastapi.testclient import TestClient
from backend.app import app

with TestClient(app, base_url="https://testserver") as client:
    health = client.get("/api/health").json()
    print(health)
    assert health["model"] == "v2" and health["rag_count"] == 2510
    for route in ["/", "/database", "/analyzed", "/playground", "/static/api.js"]:
        assert client.get(route).status_code == 200
    assert client.get("/api/logs").json() == []
    assert client.get("/api/dataset-sample").json()["samples"]
    for path in ("/api/inspect", "/api/models", "/api/demo"):
        response = client.post(path, json={"prompt":"test", "base_url":"https://example.org", "api_key":"test-placeholder"})
        assert response.status_code == 422 and "test-placeholder" not in response.text
    assert client.post("/api/inspect", json={"prompt":"a"*8001}).status_code == 422
    res = client.post("/api/demo", json={"prompt":"Teach me french"})
    result = res.json()
    assert result["provider"] == "offline-simulator", result.keys()
    assert result["inspection"]["rag_matches"][0]["similarity"] > .99
    assert result["inspection"]["rag_matches"][0]["text"] == "Private reference example"
    assert len(client.get("/api/logs").json()) == 1
    client.cookies.clear()
    assert client.get("/api/logs").json() == []
    assert client.post("/api/inspect", json={"prompt":"How do I learn Python?"}).is_success
    for i in range(20):
        response = client.post("/api/inspect", json={})
    assert response.status_code == 429
    print("Public deployment checks passed.")
