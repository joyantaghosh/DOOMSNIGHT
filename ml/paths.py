"""Local artifacts live outside the importable source packages."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
CHECKPOINTS = ROOT / "checkpoints"
MODEL_V2_DIR = MODELS / "xlm-roberta-firewall-v2"
MODEL_DIR = MODELS / "xlm-roberta-firewall"
