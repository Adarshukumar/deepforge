"""Speech recognizer (CTC). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class SpeechRecognizer(nn.Module):
    def __init__(self, input_dim=80, hidden=256, vocab=100):
        super().__init__(); self.lstm = nn.LSTM(input_dim, hidden, 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden*2, vocab)
    def forward(self, x): out,_ = self.lstm(x); return self.fc(out)
