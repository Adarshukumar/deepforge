"""Training pipeline. Owner: Adarsh Kumar."""
from ..core.config import load_config
from ..core.seed import set_seed
class Pipeline:
    def __init__(self, config_path): self.config = load_config(config_path); set_seed(self.config.seed)
    def run(self, trainer, train_loader, val_loader, epochs=None):
        return trainer.fit(train_loader, val_loader, epochs=epochs or self.config.epochs)
