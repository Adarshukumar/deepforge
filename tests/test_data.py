"""Data tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from deepforge.data import get_sine_wave, get_synthetic_tabular, StandardScaler
def test_sine(): assert len(get_sine_wave(100))==100
def test_tabular(): X,y = get_synthetic_tabular(200); assert X.shape[0]==200
def test_scaler(): assert StandardScaler().fit_transform(np.array([[1.,2.],[3.,4.]])).shape==(2,2)
