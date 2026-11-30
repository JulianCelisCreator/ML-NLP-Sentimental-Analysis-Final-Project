"""Neural building blocks shared by the agents and the environment (PyTorch)."""

from __future__ import annotations

import torch
from torch import nn


def mlp(sizes: list[int], act=nn.ReLU, dropout: float = 0.0, out_act=None) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
            if dropout:
                layers.append(nn.Dropout(dropout))
    if out_act is not None:
        layers.append(out_act())
    return nn.Sequential(*layers)


class ClientDynamics(nn.Module):
    """W2: P(client talk type | dialogue state, therapist act), fitted on real AnnoMI exchanges.

    It defines how a *realistic* client reacts to each MI act and drives the simulated client's hidden
    motivation in the environment.
    """

    def __init__(self, state_dim: int, n_acts: int, n_talk: int = 3, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.n_acts = n_acts
        self.net = mlp([state_dim + n_acts, hidden, hidden, n_talk], dropout=dropout)

    def forward(self, state: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        onehot = nn.functional.one_hot(act, self.n_acts).float()
        return self.net(torch.cat([state, onehot], -1))


class StateAutoencoder(nn.Module):
    """W4: compresses the raw dialogue state into a small latent shared by the therapist and the client."""

    def __init__(self, state_dim: int, latent: int = 16, hidden: int = 64):
        super().__init__()
        self.encoder = mlp([state_dim, hidden, latent])
        self.decoder = mlp([latent, hidden, state_dim])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), z


class RealismDiscriminator(nn.Module):
    """W5: scores whether a (state, therapist act, client response) triple comes from a real AnnoMI session.

    The client response is described by its PCA embedding and its talk type. Trained like a GAN
    discriminator against the simulated clients; its log D(real) is a realism reward for the client agent.
    """

    def __init__(self, state_dim: int, n_acts: int, resp_dim: int, hidden: int = 128):
        super().__init__()
        self.n_acts = n_acts
        self.net = nn.Sequential(
            nn.Linear(state_dim + n_acts + resp_dim, hidden), nn.LeakyReLU(0.2), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1))

    def forward(self, state, act, resp) -> torch.Tensor:
        onehot = nn.functional.one_hot(act, self.n_acts).float()
        return self.net(torch.cat([state, onehot, resp], -1)).squeeze(-1)
