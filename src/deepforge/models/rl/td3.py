"""TD3 agent (simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class TD3Agent:
    def __init__(self, state_dim, action_dim, hidden=256, device="cpu"):
        self.device = device
        self.actor = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, action_dim), nn.Tanh()).to(device)
        self.critic1 = nn.Sequential(nn.Linear(state_dim+action_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)).to(device)
        self.critic2 = nn.Sequential(nn.Linear(state_dim+action_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)).to(device)
    def act(self, state):
        with torch.no_grad(): return self.actor(torch.tensor(state, dtype=torch.float32).to(self.device)).cpu().numpy()
