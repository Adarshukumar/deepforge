"""SAC agent (simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class SACAgent:
    def __init__(self, state_dim, action_dim, hidden=256, device="cpu"):
        self.device = device
        self.actor = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, action_dim), nn.Tanh()).to(device)
        self.critic = nn.Sequential(nn.Linear(state_dim+action_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)).to(device)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=3e-4); self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
    def act(self, state):
        with torch.no_grad(): return self.actor(torch.tensor(state, dtype=torch.float32).to(self.device)).cpu().numpy()
