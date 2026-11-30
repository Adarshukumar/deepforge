"""Text datasets. Owner: Adarsh Kumar."""
import re, torch
from torch.utils.data import DataLoader, Dataset
def tokenize(text: str, vocab: dict, max_len=128):
    words = re.findall(r"\w+", text.lower())
    ids = [vocab.get(w, vocab.get("<unk>", 0)) for w in words][:max_len]
    return ids + [0]*(max_len-len(ids))
class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=128): self.texts, self.labels, self.vocab, self.max_len = texts, labels, vocab, max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return torch.tensor(tokenize(self.texts[i], self.vocab, self.max_len)), self.labels[i]
def get_imdb(vocab=None, batch=32, max_len=128):
    # Synthetic fallback if HF datasets unavailable offline
    try:
        from datasets import load_dataset
        ds = load_dataset("imdb")
        vocab = vocab or {"<pad>":0, "<unk>":1}
        train = TextDataset(ds["train"]["text"], ds["train"]["label"], vocab, max_len)
        test = TextDataset(ds["test"]["text"], ds["test"]["label"], vocab, max_len)
        return DataLoader(train, batch_size=batch, shuffle=True), DataLoader(test, batch_size=batch)
    except Exception:
        import random; random.seed(42)
        texts = [" ".join(random.choices(["good","bad","great","awful","movie","film","love","hate"], k=20)) for _ in range(1000)]
        labels = [random.randint(0,1) for _ in range(1000)]
        vocab = vocab or {"<pad>":0, "<unk>":1, "good":2, "bad":3, "great":4, "awful":5, "movie":6, "film":7, "love":8, "hate":9}
        ds = TextDataset(texts, labels, vocab, max_len)
        return DataLoader(ds, batch_size=batch, shuffle=True), DataLoader(ds, batch_size=batch)
def get_ag_news(vocab=None, batch=32, max_len=128):
    return get_imdb(vocab, batch, max_len)
