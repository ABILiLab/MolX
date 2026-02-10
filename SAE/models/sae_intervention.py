# models/sae_intervention.py
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional, Iterable

class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, l1_lambda: float = 1e-3):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=True)
        self.l1_lambda = l1_lambda

    def forward(self, x):
        # x: [N, D]
        f = torch.relu(self.encoder(x))
        x_hat = self.decoder(f)
        return x_hat, f

    @torch.no_grad()
    def encode(self, x):
        return torch.relu(self.encoder(x))

    @torch.no_grad()
    def decode(self, f):
        return self.decoder(f)

    def loss_fn(self, x_hat, x, f):
        rec = torch.mean((x - x_hat)**2)
        l1  = self.l1_lambda * torch.mean(torch.abs(f))
        return rec + l1, rec, l1


@dataclass
class SAEEdit:
    """
    How to change features f before reconstruction.
    - mode: "zero", "scale", or "add"
    - idx: indices of features to modify (Iterable[int] or Tensor)
    - value: scale factor (for 'scale'), or delta to add (for 'add')
    """
    mode: str                   # "zero" | "scale" | "add"
    idx: Iterable[int]
    value: float = 0.0


@torch.no_grad()
def apply_sae_intervention_to_last_layer(
    last_layer_x: torch.Tensor,    # [T, B, D] from Graphormer last encoder layer
    sae: SparseAutoencoder,
    edit: Optional[SAEEdit] = None,
    include_cls: bool = True
) -> torch.Tensor:
    """
    Implements Steps 4–6:
      (4) modify feature codes f,
      (5) reconstruct x_hat',
      (6) add residual e = x - x_hat back.
    Returns edited last-layer activations x' with same shape [T, B, D].
    """
    T, B, D = last_layer_x.shape
    device = last_layer_x.device

    # choose which tokens (nodes) to edit
    start = 0 if include_cls else 1
    x_sel = last_layer_x[start:, :, :].reshape(-1, D)   # [Nsel, D], contiguous nodes

    # encode + reconstruct
    f = sae.encode(x_sel)             # [Nsel, K]
    x_hat = sae.decode(f)             # [Nsel, D]
    e = x_sel - x_hat                 # residual not captured by the dictionary

    # optional feature edit
    if edit is not None and len(list(edit.idx)) > 0:
        idx = torch.as_tensor(list(edit.idx), device=f.device, dtype=torch.long)
        if edit.mode == "zero":
            f[:, idx] = 0.0
        elif edit.mode == "scale":
            f[:, idx] = f[:, idx] * edit.value
        elif edit.mode == "add":
            f[:, idx] = f[:, idx] + edit.value
        else:
            raise ValueError(f"Unknown SAEEdit mode: {edit.mode}")

    # reconstruct from edited features and add back residual (faithful intervention)
    x_hat_prime = sae.decode(f)       # [Nsel, D]
    x_prime_sel = e + x_hat_prime     # [Nsel, D]

    # write back into a copy of last_layer_x
    x_prime = last_layer_x.clone()
    x_prime[start:, :, :] = x_prime_sel.view(T - start, B, D)
    return x_prime
