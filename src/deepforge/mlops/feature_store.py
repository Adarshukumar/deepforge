"""Feature store (in-memory). Owner: Adarsh Kumar."""
class FeatureStore:
    def __init__(self): self.store = {}
    def put(self, name, features): self.store[name] = features
    def get(self, name): return self.store.get(name)
    def list(self): return list(self.store.keys())
