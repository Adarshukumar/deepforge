"""A2C agent. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from .ppo import ActorCritic
class A2CAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, device="cpu"):
        self.device, self.gamma = device, gamma; self.net = ActorCritic(state_dim, action_dim).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
    def act(self, state):
        with torch.no_grad():
            logits, val = self.net(torch.tensor(state, dtype=torch.float32).to(self.device))
            probs = torch.softmax(logits, -1); return int(torch.multinomial(probs,1)), probs, val
    def update(self, states, actions, rewards, next_values, dones):
        logits, vals = self.net(states); probs = torch.softmax(logits, -1)
        logp = torch.log(probs.gather(1, actions.unsqueeze(1)).squeeze(1)+1e-8)
        adv = rewards + self.gamma*next_values*(1-dones) - vals.squeeze(1)
        loss = -(logp*adv.detach()).mean() + 0.5*nn.functional.mse_loss(vals.squeeze(1), rewards)
        self.opt.zero_grad(); loss.backward(); self.opt.step(); return float(loss)
