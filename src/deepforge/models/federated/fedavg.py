"""FedAvg aggregator. Owner: Adarsh Kumar."""
import torch
class FedAvg:
    @staticmethod
    def aggregate(models, weights=None):
        weights = weights or [1/len(models)]*len(models)
        avg = {k: sum(w * m.state_dict()[k].float() for w, m in zip(weights, models)) for k in models[0].state_dict()}
        models[0].load_state_dict(avg); return models[0]
