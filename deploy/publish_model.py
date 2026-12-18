"""Retry the public V2 release from the project root. Does not upload any CSVs."""
from pathlib import Path

from huggingface_hub import HfApi, CommitOperationAdd
from deploy.assets import MANIFEST, checksum


def publish():
    api = HfApi()
    repo = MANIFEST["repo"]
    files = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        path = Path("models/xlm-roberta-firewall-v2") / name
        if checksum(path) != MANIFEST["files"][name]:
            raise ValueError(f"Unexpected artifact: {name}")
        files[name] = path
    files["README.md"] = Path("deploy/model-card.md")
    info = api.model_info(repo)
    commit = api.create_commit(
        repo_id=repo, parent_commit=info.sha,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                    for name, path in files.items()],
        commit_message="Release PromptGuard V2 classifier",
    )
    print(commit.commit_url)


if __name__ == "__main__":
    publish()
