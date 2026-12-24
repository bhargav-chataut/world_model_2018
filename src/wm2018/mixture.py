"""Forecast the next VAE mean via five univariate Gaussians per coordinate."""

import math

import torch
from torch import nn


class MixtureRNN(nn.Module):
    def __init__(self, latent_dim=32, hidden_size=256, mixtures=5):
        super().__init__()
        self.dim = latent_dim
        self.mix = mixtures
        self.rnn = nn.LSTM(latent_dim + 3, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, latent_dim * mixtures * 3)
        self.register_buffer("center", torch.zeros(latent_dim))
        self.register_buffer("scale", torch.ones(latent_dim))
        self.register_buffer("step", torch.ones(latent_dim))

    @torch.no_grad()
    def fit_scaling(self, train):
        # Do not difference across two episode boundaries.
        z = torch.cat([e[:, : self.dim] for e in train])
        dz = torch.cat([e[1:, : self.dim] - e[:-1, : self.dim] for e in train])
        self.center.copy_(z.mean(0))
        self.scale.copy_(z.std(0).clamp_min(0.001))
        self.step.copy_(dz.std(0).clamp_min(0.0001))

    def history(self, z, action, state=None):
        x = torch.cat([(z - self.center) / self.scale, action], dim=-1)
        return self.rnn(x, state)

    def forward(self, z, action, state=None):
        # First axes are [episode, time]. The final axes are [coordinate, mixture].
        h, state = self.history(z, action, state)
        raw = self.head(h).reshape(*h.shape[:-1], self.dim, self.mix, 3)
        logits, delta, logs = raw.unbind(-1)
        return (logits, delta, logs.clamp(-5, 3)), state

    def nll(self, params, z, target):
        logits, delta, logs = params
        y = ((target - z) / self.step).unsqueeze(-1)
        standardized = (y - delta) * torch.exp(-logs)
        component = -0.5 * standardized.square() - logs - 0.5 * math.log(2 * math.pi)
        log_density = torch.logsumexp(logits.log_softmax(-1) + component, dim=-1)
        # Jacobian restores density in the original latent coordinates.
        return (self.step.log() - log_density).mean()

    def mean(self, params, z):
        logits, delta, _ = params
        return z + self.step * (logits.softmax(-1) * delta).sum(-1)

    def sample(self, params, z, temperature=1.0):
        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive. Use mean() for a point forecast."
            )
        logits, delta, logs = params
        ids = (
            torch.distributions.Categorical(logits=logits / temperature)
            .sample()
            .unsqueeze(-1)
        )
        loc = delta.gather(-1, ids).squeeze(-1)
        sd = logs.gather(-1, ids).squeeze(-1).exp()
        return z + self.step * (
            loc + sd * math.sqrt(temperature) * torch.randn_like(loc)
        )
