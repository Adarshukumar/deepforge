"""Train forecaster. Owner: Adarsh Kumar."""
import numpy as np, torch, torch.nn as nn
from deepforge.data import get_sine_wave, get_timeseries_loader
from deepforge.models.timeseries import LSTMForecaster
from deepforge.training import Trainer
def main():
    series = get_sine_wave(2000); loader = get_timeseries_loader(series, window=24, batch=32)
    model = LSTMForecaster(1, 128, 1); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # quick demo: one epoch
    print("Forecaster ready:", sum(p.numel() for p in model.parameters()), "params")
if __name__ == "__main__": main()
