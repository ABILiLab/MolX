# models/sparse_autoencoder.py
import torch
import torch.nn as nn

class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, l1_lambda=1e-3):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=True)
        self.l1_lambda = l1_lambda

    def forward(self, x):
        # x: [N, D]
        f = torch.relu(self.encoder(x))
        x_hat = self.decoder(f)
        return x_hat, f

    def loss_fn(self, x_hat, x, f):
        recon_loss = torch.mean((x - x_hat) ** 2)
        l1_loss = self.l1_lambda * torch.mean(torch.abs(f))
        return recon_loss + l1_loss, recon_loss, l1_loss
