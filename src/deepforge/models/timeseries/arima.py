"""ARIMA wrapper (statsmodels-free simple AR). Owner: Adarsh Kumar."""
import numpy as np

class ARIMA:
    """Simple autoregressive forecaster (AR(p)) fit by least squares."""

    def __init__(self, p: int = 5):
        self.p = p
        self.coef = None
        self.intercept = 0.0

    def fit(self, series: np.ndarray):
        y = series[self.p:]
        X = np.stack(
            [series[i - self.p:i] for i in range(self.p, len(series))]
        )
        X = np.column_stack([np.ones(len(X)), X])
        sol, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.intercept, self.coef = sol[0], sol[1:]
        return self

    def predict(self, history: np.ndarray, steps: int = 1):
        hist = list(history)
        out = []
        for _ in range(steps):
            x = np.array(hist[-self.p:])
            pred = self.intercept + float(self.coef @ x)
            out.append(pred)
            hist.append(pred)
        return np.array(out)
