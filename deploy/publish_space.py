"""Publish only the demo source to an existing Docker Space."""
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

repo = "stellar-shivam/promptguard"
paths = [
    "Dockerfile", ".dockerignore", "backend/app.py", "backend/__init__.py",
    "ml/__init__.py", "ml/paths.py", "ml/firewall_engine.py", "ml/rag_store.py",
    "deploy/requirements.txt", "deploy/assets.py", "deploy/assets.json", "deploy/smoke.py",
    "frontend/index.html", "frontend/playground.html", "frontend/analyzed.html", "frontend/database.html",
    "frontend/styles.css", "frontend/api.js", "frontend/lava.js", "frontend/gradient.js",
]


def publish():
    api = HfApi()
    space = api.space_info(repo)
    if space.sdk != "docker":
        raise RuntimeError("Expected a Docker Space")
    files = {name: Path(name) for name in paths}
    files["README.md"] = Path("deploy/space.md")
    commit = api.create_commit(
        repo_id=repo, repo_type="space", parent_commit=space.sha,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                    for name, path in files.items()],
        commit_message="Deploy PromptGuard V2 with private retrieval index",
    )
    print(commit.commit_url)


if __name__ == "__main__":
    publish()
