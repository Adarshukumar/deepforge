"""Experiment tracker (local JSON). Owner: Adarsh Kumar."""
import json, time
from pathlib import Path
class ExperimentTracker:
    def __init__(self, log_dir="runs"): self.dir = Path(log_dir); self.dir.mkdir(parents=True, exist_ok=True); self.run = self.dir/f"run_{int(time.time())}"; self.run.mkdir(); self.metrics = {}
    def log(self, key, value): self.metrics[key] = value; (self.run/"metrics.json").write_text(json.dumps(self.metrics, indent=2))
    def log_params(self, params): (self.run/"params.json").write_text(json.dumps(params, indent=2, default=str))
