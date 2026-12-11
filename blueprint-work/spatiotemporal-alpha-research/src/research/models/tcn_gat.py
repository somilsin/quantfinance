"""Causal temporal convolutions with graph-masked cross-asset attention."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CausalResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.left_padding = 2 * dilation
        self.filter = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)

    def forward(self, inputs):
        return inputs + F.gelu(self.filter(F.pad(inputs, (self.left_padding, 0))))


class TcnGat(nn.Module):
    def __init__(self, features, hidden=20):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(features, hidden, kernel_size=1),
            *(CausalResidualBlock(hidden, dilation) for dilation in (1, 2, 4)),
        )
        self.source = nn.Linear(hidden, 1, bias=False)
        self.destination = nn.Linear(hidden, 1, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, sequences, adjacency):
        batch, assets, length, features = sequences.shape
        channels_first = sequences.reshape(-1, length, features).transpose(1, 2)
        current = self.temporal(channels_first)[:, :, -1].reshape(batch, assets, -1)
        logits = F.leaky_relu(self.source(current) + self.destination(current).transpose(1, 2), 0.2)
        attention = logits.masked_fill(~adjacency, -torch.inf).softmax(dim=-1)
        pooled = attention @ self.value(current)
        return self.head(current + pooled).squeeze(-1)


def train_predict(train, outcomes, test, train_graph, test_graph, epochs, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    mean = train.mean(axis=(0, 1, 2))
    scale = np.maximum(train.std(axis=(0, 1, 2)), 1e-12)
    y_scale = max(outcomes.std(), 1e-12)
    x = torch.as_tensor((train - mean) / scale, dtype=torch.float32)
    y = torch.as_tensor(outcomes / y_scale, dtype=torch.float32)
    graph = torch.as_tensor(train_graph, dtype=torch.bool)
    model = TcnGat(train.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(x)).split(16):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x[indices], graph[indices]), y[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        features = torch.as_tensor((test - mean) / scale, dtype=torch.float32)
        adjacency = torch.as_tensor(test_graph, dtype=torch.bool)
        return model(features, adjacency).numpy() * y_scale
