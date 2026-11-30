"""Hyperparameter search (random). Owner: Adarsh Kumar."""
import random, itertools
def random_search(param_grid, n_trials=10, seed=42):
    random.seed(seed); keys = list(param_grid.keys()); combos = list(itertools.product(*[param_grid[k] for k in keys]))
    random.shuffle(combos); return [dict(zip(keys, c)) for c in combos[:n_trials]]
