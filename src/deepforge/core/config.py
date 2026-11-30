"""Config loader. Owner: Adarsh Kumar."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import yaml

@dataclass
class Config:
    model: str = "resnet50"
    num_classes: int = 10
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.05
    seed: int = 42
    device: str = "auto"
    checkpoint_dir: str = "checkpoints"
    data_root: str = "data"
    extra: dict = field(default_factory=dict)

def load_config(path: str) -> Config:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    known = {k: data[k] for k in Config.__dataclass_fields__ if k in data}
    cfg = Config(**known)
    cfg.extra = {k: v for k, v in data.items() if k not in Config.__dataclass_fields__}
    return cfg
