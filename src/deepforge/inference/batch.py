"""Batch inference. Owner: Adarsh Kumar."""
import torch
class BatchPredictor:
    def __init__(self, predictor, batch_size=32): self.predictor, self.batch_size = predictor, batch_size
    @torch.no_grad()
    def predict(self, images):
        results = []
        for i in range(0, len(images), self.batch_size):
            batch = torch.stack([self.predictor.transform(im) for im in images[i:i+self.batch_size]]).to(self.predictor.device)
            probs = torch.softmax(self.predictor.model(batch), 1)
            results.extend([{"label": self.predictor.class_names[int(p.argmax())] if self.predictor.class_names else str(int(p.argmax())), "confidence": float(p.max())} for p in probs])
        return results
