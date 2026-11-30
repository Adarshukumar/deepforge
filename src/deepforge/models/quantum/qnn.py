"""Quantum Neural Network (PennyLane-free toy). Owner: Adarsh Kumar."""
import torch, torch.nn as nn, math
class QuantumNeuralNetwork(nn.Module):
    """Toy QNN: angle encoding + variational layers (simulated)."""
    def __init__(self, n_qubits=4, n_layers=2, num_classes=2):
        super().__init__(); self.n_qubits, self.n_layers = n_qubits, n_layers
        self.params = nn.Parameter(torch.randn(n_layers, n_qubits, 3)*0.1)
        self.fc = nn.Linear(n_qubits, num_classes)
    def forward(self, x):
        # Simulate: rotate by input angles, apply variational rotations, measure Z expectations
        angles = x[:, :self.n_qubits]
        state = torch.cos(angles), torch.sin(angles)
        for layer in range(self.n_layers):
            state = (state[0]*torch.cos(self.params[layer,:,0]) - state[1]*torch.sin(self.params[layer,:,0]),
                     state[0]*torch.sin(self.params[layer,:,0]) + state[1]*torch.cos(self.params[layer,:,0]))
        expectations = state[0]**2 - state[1]**2
        return self.fc(expectations)
