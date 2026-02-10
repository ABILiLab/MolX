import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.sparse_autoencoder import SparseAutoencoder
import torch

H = torch.load("./checkpoints/acts_step2632.pt")
# H = H[1:, :, :]                   # [355, 32, 768]
H = H.reshape(-1, H.size(-1))     # [355*32, 768]

dataset = torch.utils.data.TensorDataset(H)
loader = torch.utils.data.DataLoader(dataset, batch_size=512, shuffle=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sae = SparseAutoencoder(input_dim=H.shape[1], hidden_dim=4096, l1_lambda=1e-3).to(device)
opt = torch.optim.Adam(sae.parameters(), lr=3e-4)

for epoch in range(2000):
    for (batch,) in loader:
        batch = batch.to(device).float()
        x_hat, f = sae(batch)
        loss, rec, l1 = sae.loss_fn(x_hat, batch, f)

        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"Epoch {epoch}: loss={loss.item():.4f}, rec={rec.item():.4f}, l1={l1.item():.4f}")

torch.save(sae.state_dict(), "./checkpoints/sae_checkpoint_misato.pt")
