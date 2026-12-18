"""Materialize the exact inference bundle during a Render build."""
import hashlib
import json
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads(Path(__file__).with_name("assets.json").read_text())


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install():
    for name, digest in MANIFEST["files"].items():
        destination = ROOT / (name if name.startswith("data/") else "models/xlm-roberta-firewall-v2/" + name)
        if destination.exists() and checksum(destination) == digest:
            continue
        if destination.exists() and not os.getenv("RENDER"):
            raise RuntimeError(f"Refusing to replace local file {destination}")
        dataset = name.startswith("data/")
        source = Path(hf_hub_download(
            repo_id=MANIFEST["dataset" if dataset else "repo"],
            repo_type="dataset" if dataset else "model",
            revision=MANIFEST["dataset_revision" if dataset else "revision"],
            filename=name, token=os.environ.get("HF_TOKEN", True) if dataset else False,
        ))
        if checksum(source) != digest:
            raise RuntimeError(f"Checksum mismatch for {name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    print("Verified V2 weights, tokenizer and both RAG sources.")


if __name__ == "__main__":
    install()
