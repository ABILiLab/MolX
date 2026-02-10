from torch.hub import load_state_dict_from_url
import torch.distributed as dist
import os
import torch
from pathlib import Path

PRETRAINED_MODEL_URLS = {
  "pcqm4mv1_graphormer_base":"https://ml2md.blob.core.windows.net/graphormer-ckpts/checkpoint_best_pcqm4mv1.pt",
  "pcqm4mv2_graphormer_base":"https://huggingface.co/clefourrier/graphormer-base-pcqm4mv2/resolve/main/pytorch_model.bin",
  "oc20is2re_graphormer3d_base":"https://szheng.blob.core.windows.net/graphormer/modelzoo/oc20is2re/checkpoint_last_oc20_is2re.pt", # this pretrained model is temporarily unavailable
  "pcqm4mv1_graphormer_base_for_molhiv":"https://ml2md.blob.core.windows.net/graphormer-ckpts/checkpoint_base_preln_pcqm4mv1_for_hiv.pt",
    "multi_graphormer_base": "~/ai_studio/Code/Finetune/save_multi/checkpoint_51_170000.pt",
}

# def load_pretrained_model(pretrained_model_name):
#     if pretrained_model_name not in PRETRAINED_MODEL_URLS:
#         raise ValueError(f"Unknown pretrained model name: {pretrained_model_name}")
#
#     if not dist.is_initialized():
#         state_dict = load_state_dict_from_url(PRETRAINED_MODEL_URLS[pretrained_model_name], progress=True)
#     else:
#         state_dict = load_state_dict_from_url(
#             PRETRAINED_MODEL_URLS[pretrained_model_name],
#             progress=True,
#             file_name=f"{pretrained_model_name}_{dist.get_rank()}"
#         )
#         dist.barrier()
#
#     # This handles both: wrapped checkpoints and raw state_dicts
#     return state_dict.get("model", state_dict)

def load_pretrained_model(pretrained_model_name, classify_task=False):
    if pretrained_model_name not in PRETRAINED_MODEL_URLS:
        raise ValueError(f"Unknown pretrained model name: {pretrained_model_name}")

    spec = PRETRAINED_MODEL_URLS[pretrained_model_name]
    path = os.path.expanduser(spec)

    def _return(sd):
        state_dict = sd.get("model", sd)  # handle wrapped or raw state_dict

        # Remove the incompatible classification/regression head
        if classify_task:
            keys_to_remove = [k for k in state_dict if 'embed_out' in k]
            for k in keys_to_remove:
                print(f"[INFO] Removing key from pretrained checkpoint: {k}")
                del state_dict[k]

        return state_dict

    # URL-like?
    if any(path.startswith(p) for p in ("http://", "https://", "ftp://", "s3://", "gs://", "file://")):
        if not dist.is_initialized():
            sd = load_state_dict_from_url(path, progress=True)
        else:
            sd = load_state_dict_from_url(path, progress=True, file_name=f"{pretrained_model_name}_{dist.get_rank()}")
            dist.barrier()
        return _return(sd)

    # Local file path
    if os.path.isfile(path):
        sd = torch.load(path, map_location="cpu")
        if dist.is_initialized():
            dist.barrier()
        return _return(sd)

    # Last try: convert to file:// and retry as URL
    uri = Path(path).resolve().as_uri()
    if not dist.is_initialized():
        sd = load_state_dict_from_url(uri, progress=True)
    else:
        sd = load_state_dict_from_url(uri, progress=True, file_name=f"{pretrained_model_name}_{dist.get_rank()}")
        dist.barrier()
    return _return(sd)


