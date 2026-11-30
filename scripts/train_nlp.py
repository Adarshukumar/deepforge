"""Train NLP model. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from deepforge.data import get_imdb
from deepforge.models.nlp import SentimentLSTM
from deepforge.training import Trainer
def main():
    train_loader, test_loader = get_imdb(batch=32)
    model = SentimentLSTM(vocab=20000, num_classes=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    best = Trainer(model, opt, nn.CrossEntropyLoss()).fit(train_loader, test_loader, epochs=5)
    print(f"Best: {best:.4f}")
if __name__ == "__main__": main()
