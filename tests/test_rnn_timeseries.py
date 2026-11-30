"""RNN + TS tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch, numpy as np
from deepforge.models.rnn import LSTMClassifier, GRUClassifier, BiLSTM
from deepforge.models.timeseries import LSTMForecaster, ARIMA
def test_lstm(): assert LSTMClassifier(10,128,2,10).eval()(torch.randn(2,20,10)).shape==(2,10)
def test_gru(): assert GRUClassifier(10,128,2,10).eval()(torch.randn(2,20,10)).shape==(2,10)
def test_bilstm(): assert BiLSTM(10,128,10).eval()(torch.randn(2,20,10)).shape==(2,10)
def test_forecaster(): assert LSTMForecaster(1,128,1).eval()(torch.randn(2,24,1)).shape==(2,1)
def test_arima():
    m = ARIMA(p=3).fit(np.sin(np.linspace(0,10,100))); assert len(m.predict(np.sin(np.linspace(0,10,100)), 3))==3
