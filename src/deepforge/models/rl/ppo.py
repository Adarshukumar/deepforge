"""PPO agent (simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, action_dim))
        self.critic = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x): return self.actor(x), self.critic(x)
class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, clip=0.2, device="cpu"):
        self.device = device; self.net = ActorCritic(state_dim, action_dim).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr); self.clip = clip
    def act(self, state):
        with torch.no_grad():
            logits,_ = self.net(torch.tensor(state, dtype=torch.float32).to(self.device))
            probs = torch.softmax(logits, -1); return int(torch.multinomial(probs, 1)), probs
    def update(self, states, actions, old_probs, rewards, values, advantages):
        logits, vals = self.net(states); probs = torch.softmax(logits, -1)
        new_probs = probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        ratio = new_probs / old_probs; surr = torch.min(ratio*advantages, torch.clamp(ratio, 1-self.clip, 1+self.clip)*advantages)
        loss = -surr.mean() + 0.5*nn.functional.mse_loss(vals.squeeze(1), rewards)
        self.opt.zero_grad(); loss.backward(); self.opt.step(); return float(loss)
