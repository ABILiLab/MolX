# analyze_with_sae.py
import os
import sys
import torch
from typing import Any
from omegaconf import OmegaConf
from fairseq import tasks, utils
from fairseq import checkpoint_utils

# === User config ===
graphormer_root = "/home/a1234809/ai_studio/Code/Finetune"
graphormer_ckpt = "./checkpoints/checkpoint_last.pt"
sae_ckpt        = "./checkpoints/sae_checkpoint.pt"
device          = "cuda" if torch.cuda.is_available() else "cpu"
graph_idx       = 42
override_user_data_dir = "../misato_dataset"

# === Ensure user-dir importable ===
sys.path.append(graphormer_root)

# Import file that contains @register_task("misato_prediction_with_flag")
import graphormer.tasks.misato_prediction  # this registers your MISATO tasks
import graphormer.models.graphormer_misato      # registers your MISATO model(s)

from SAE.models.sae_intervention import SparseAutoencoder, SAEEdit

# --- utils ---
def namespace_to_dict(obj: Any):
    if isinstance(obj, dict):
        return {k: namespace_to_dict(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: namespace_to_dict(v) for k, v in vars(obj).items()}
    return obj

def extract_graph_from_batch(sample, local_idx: int):
    new_sample = {}
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            new_sample[k] = v[local_idx:local_idx+1]
        elif isinstance(v, dict):
            new_sample[k] = {kk: vv[local_idx:local_idx+1] for kk, vv in v.items()}
        else:
            new_sample[k] = v
    return new_sample

# --- load checkpoint + cfg ---
state = torch.load(graphormer_ckpt, map_location="cpu")
cfg = OmegaConf.create(namespace_to_dict(state["cfg"]))

if cfg.task._name != "misato_prediction_with_flag":
    print(f"[WARN] Forcing task name to misato_prediction_with_flag (was {cfg.task._name})")
    cfg.task._name = "misato_prediction_with_flag"

if override_user_data_dir:
    cfg.task.user_data_dir = override_user_data_dir

# --- build task + model ---
task = tasks.setup_task(cfg.task)
model = task.build_model(cfg.model)
model.load_state_dict(state["model"], strict=True)
model = model.to(device).eval()

# --- load SAE ---
sae = SparseAutoencoder(input_dim=cfg.model.encoder_embed_dim, hidden_dim=4096)
sae.load_state_dict(torch.load(sae_ckpt, map_location="cpu"))
sae = sae.to(device).eval()

# --- validation iterator ---
task.load_dataset(split="valid")
itr = task.get_batch_iterator(
    dataset=task.dataset("valid"),
    max_tokens=4096,
    max_positions=cfg.task.max_nodes,
    ignore_invalid_inputs=True,
    seed=1,
    num_shards=1,
    shard_id=0,
).next_epoch_itr(shuffle=False)

# --- pick graph idx ---
sample_chosen = None
current_idx = 0
for sample in itr:
    bs = sample["nsamples"]
    if current_idx <= graph_idx < current_idx + bs:
        local = graph_idx - current_idx
        sample_chosen = extract_graph_from_batch(sample, local)
        break
    current_idx += bs
if sample_chosen is None:
    raise ValueError(f"Graph index {graph_idx} not found (saw {current_idx})")

sample_chosen = utils.move_to_cuda(sample_chosen, device)

# --- baseline vs intervention ---
with torch.no_grad():
    y0 = model.encoder(sample_chosen["net_input"]["batched_data"], sae=None)

edit = SAEEdit(mode="zero", idx=[123])
with torch.no_grad():
    y1 = model.encoder(
        sample_chosen["net_input"]["batched_data"],
        sae=sae,
        sae_edit=edit,
        sae_include_cls=True,
    )

print("==== RESULTS ====")
print(f"Graph index {graph_idx}")
print("Baseline:", y0.squeeze().tolist())
print("Intervened:", y1.squeeze().tolist())
print(f"Δ prediction: {(y1 - y0).mean().item():.4f}")

# --- feature analysis ---
inner_states, _ = model.encoder.graph_encoder(sample_chosen["net_input"]["batched_data"])
last_x = inner_states[-1]   # [T, 1, D]
node_x = last_x[1:, 0, :]   # drop CLS

with torch.no_grad():
    f = sae.encode(node_x)
    feature_strength = f.max(dim=0).values

topk_vals, topk_idx = torch.topk(feature_strength, k=10)
print("Top-10 SAE features for this graph:")
for rank, (idx, val) in enumerate(zip(topk_idx.tolist(), topk_vals.tolist()), 1):
    print(f"  {rank}. Feature {idx}, activation {val:.4f}")
