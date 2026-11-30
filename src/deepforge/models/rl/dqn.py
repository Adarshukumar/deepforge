"""DQN agent. Owner: Adarsh Kumar."""
import random, torch, torch.nn as nn
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__(); self.net = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, action_dim))
    def forward(self, x): return self.net(x)
class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, eps=1.0, eps_decay=0.995, eps_min=0.01, device="cpu"):
        self.device = device; self.q = QNetwork(state_dim, action_dim).to(device); self.target = QNetwork(state_dim, action_dim).to(device)
        self.target.load_state_dict(self.q.state_dict()); self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.eps, self.eps_decay, self.eps_min = gamma, eps, eps_decay, eps_min
        self.memory = []
    def act(self, state):
        if random.random() < self.eps: return random.randrange(self.q.net[-1].out_features)
        with torch.no_grad(): return int(self.q(torch.tensor(state, dtype=torch.float32).to(self.device)).argmax())
    def remember(self, s, a, r, ns, done): self.memory.append((s,a,r,ns,done))
    def learn(self, batch=64):
        if len(self.memory) < batch: return
        s,a,r,ns,d = zip(*random.sample(self.memory, batch))
        s = torch.tensor(s, dtype=torch.float32).to(self.device); a = torch.tensor(a).to(self.device)
        r = torch.tensor(r, dtype=torch.float32).to(self.device); ns = torch.tensor(ns, dtype=torch.float32).to(self.device); d = torch.tensor(d, dtype=torch.float32).to(self.device)
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1); tgt = r + self.gamma * self.target(ns).max(1).values * (1-d)
        loss = nn.functional.mse_loss(q, tgt); self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.eps = max(self.eps_min, self.eps*self.eps_decay)
