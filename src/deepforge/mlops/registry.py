"""Model registry. Owner: Adarsh Kumar."""
import shutil
from pathlib import Path
class ModelRegistry:
    def __init__(self, registry_dir="registry"): self.dir = Path(registry_dir); self.dir.mkdir(parents=True, exist_ok=True)
    def register(self, checkpoint, name, version="v1"): dest = self.dir/name/version; dest.mkdir(parents=True, exist_ok=True); shutil.copy(checkpoint, dest/Path(checkpoint).name); return str(dest)
    def list_models(self): return [str(p) for p in self.dir.rglob("*.pth")]
