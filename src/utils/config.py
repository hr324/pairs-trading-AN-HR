import yaml
from pathlib import Path

def load_config(path: str | Path = "configs/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)
