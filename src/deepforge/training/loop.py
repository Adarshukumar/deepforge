"""Training loop helpers. Owner: Adarsh Kumar."""
import torch
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train(); total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device); optimizer.zero_grad()
        loss = criterion(model(x), y); loss.backward(); optimizer.step(); total += loss.item()*len(x)
    return total/len(loader.dataset)
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval(); total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device); logits = model(x)
        total += criterion(logits, y).item()*len(x); correct += (logits.argmax(1)==y).sum().item(); n += len(x)
    return total/n, correct/n
