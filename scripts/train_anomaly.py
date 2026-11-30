"""Train anomaly detector. Owner: Adarsh Kumar."""
import numpy as np
from deepforge.models.anomaly import IsolationForest
X = np.random.randn(1000, 10); m = IsolationForest().fit(X); print("Anomaly detector trained.")
