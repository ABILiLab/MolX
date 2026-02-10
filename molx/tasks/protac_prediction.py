# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging

import contextlib
from dataclasses import dataclass, field
from omegaconf import II, open_dict, OmegaConf
import importlib

import numpy as np
from fairseq.data import (
    NestedDictionaryDataset,
    NumSamplesDataset,
)
from fairseq.tasks import FairseqDataclass, FairseqTask, register_task

from molx.pretrain import load_pretrained_model
from ..utils.activation_hook import ActivationSaver

from ..data.dataset import (
    BatchedDataDataset,
    TargetDataset,
    KeyDataset,
    GraphormerDataset,
    EpochShuffleDataset,
)
from fairseq import trainer

import torch
from fairseq.optim.amp_optimizer import AMPOptimizer
import math

from ..data import DATASET_REGISTRY
import sys
import os
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
from pathlib import Path

def save_attn_hop(sample, attn, save_path, multi_hop_max_dist=None,
                  take_last_layer=True, head_reduce="mean", symmetrize=False):
    """
    sample: 你的 batch 字典
    attn: model 返回的 attention（可能是 list 或 tensor）
    save_path: 输出 .pt
    """

    # ---- 1) 取最后一层 attention（如果是多层 list）----
    if isinstance(attn, (list, tuple)):
        attn_last = attn[-1] if take_last_layer else attn  # 默认取最后一层
    else:
        attn_last = attn

    # ---- 2) detach + cpu ----
    attn_last = attn_last.detach().cpu()

    # ---- 3) 计算每个图真实原子数 n（用 x[:, :, 0] != 0）----
    x = sample["net_input"]['batched_data']["protac"]["x"]
    # x: [B, N, ...]
    node_mask = (x[:, :, 0] != 0)
    num_nodes = node_mask.sum(dim=1).cpu()  # [B]

    # ---- 4) hop distance 矩阵来自 spatial_pos ----
    spatial_pos = sample["net_input"]['batched_data']["protac"]["spatial_pos"]
    spatial_pos = spatial_pos.detach().cpu()  # [B, N, N]

    # ---- 5) 裁切：attention 去 CLS；hop 直接按 n 裁 ----
    attn_atoms_list = []
    hop_list = []

    B = int(num_nodes.shape[0])
    for b in range(B):
        n = int(num_nodes[b].item())

        # attention 常见是 [B, H, T, T]，T=N+1（含 CLS）
        if attn_last.dim() == 4:
            A = attn_last[b, :, 1:1+n, 1:1+n]   # [H, n, n]
            if head_reduce == "mean":
                A = A.mean(dim=0)               # [n, n]
            elif head_reduce == "max":
                A = A.max(dim=0).values         # [n, n]
            elif head_reduce == "none":
                pass  # 保留 [H, n, n]
            else:
                raise ValueError(f"Unknown head_reduce={head_reduce}")
        elif attn_last.dim() == 3:
            # [B, T, T]
            A = attn_last[b, 1:1+n, 1:1+n]      # [n, n]
        else:
            raise ValueError(f"Unexpected attn_last.dim={attn_last.dim()} shape={tuple(attn_last.shape)}")

        H = spatial_pos[b, :n, :n].to(torch.int16)  # hop: [n, n]

        # 可选：把 attention 对称化（有些实现不严格对称）
        if symmetrize:
            if A.dim() == 2:
                A = 0.5 * (A + A.t())
            elif A.dim() == 3:  # [H, n, n]
                A = 0.5 * (A + A.transpose(-1, -2))

        attn_atoms_list.append(A.to(torch.float16))  # 节省空间
        hop_list.append(H)

    # ---- 6) idx（如果有）----
    idx = sample.get("idx", None)
    if idx is not None:
        idx = idx.detach().cpu()

    pack = {
        "idx": idx,
        "num_nodes": num_nodes,
        "attn_atoms": attn_atoms_list,  # list of [n,n] or [H,n,n]
        "hop": hop_list,                # list of [n,n] int
        "meta": {
            "distance_type": "hop",
            "multi_hop_max_dist": multi_hop_max_dist,
            "take_last_layer": take_last_layer,
            "head_reduce": head_reduce,
            "symmetrize": symmetrize,
            "note": "attn is atoms-atoms only (CLS/pad removed); hop from spatial_pos",
        },
    }

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pack, str(save_path))

# logger = logging.getLogger(__name__)
def setup_logger(log_file=None, log_level=logging.INFO):
    logger = logging.getLogger(__name__)
    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler (optional)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger
logger = setup_logger(log_file="./ckpts/train.log")
logger.info("Logging started!")

@dataclass
class PROTACPredictionConfig(FairseqDataclass):
    dataset_name: str = field(
        default="pcqm4m",
        metadata={"help": "name of the dataset"},
    )

    num_classes: int = field(
        default=-1,
        metadata={"help": "number of classes or regression targets"},
    )

    max_nodes: int = field(
        default=512,
        metadata={"help": "max nodes per graph"},
    )

    dataset_source: str = field(
        default="pyg",
        metadata={"help": "source of graph dataset, can be: pyg, dgl, ogb, smiles"},
    )

    num_atoms: int = field(
        default=512 * 9,
        metadata={"help": "number of atom types in the graph"},
    )

    num_edges: int = field(
        default=512 * 3,
        metadata={"help": "number of edge types in the graph"},
    )

    num_in_degree: int = field(
        default=512,
        metadata={"help": "number of in degree types in the graph"},
    )

    num_out_degree: int = field(
        default=512,
        metadata={"help": "number of out degree types in the graph"},
    )

    num_spatial: int = field(
        default=512,
        metadata={"help": "number of spatial types in the graph"},
    )

    num_edge_dis: int = field(
        default=128,
        metadata={"help": "number of edge dis types in the graph"},
    )

    multi_hop_max_dist: int = field(
        default=5,
        metadata={"help": "max distance of multi-hop edges"},
    )

    spatial_pos_max: int = field(
        default=1024,
        metadata={"help": "max distance of multi-hop edges"},
    )

    edge_type: str = field(
        default="multi_hop",
        metadata={"help": "edge type in the graph"},
    )

    seed: int = II("common.seed")

    pretrained_model_name: str = field(
        default="none",
        metadata={"help": "name of used pretrained model"},
    )

    load_pretrained_model_output_layer: bool = field(
        default=False,
        metadata={"help": "whether to load the output layer of pretrained model"},
    )

    train_epoch_shuffle: bool = field(
        default=False,
        metadata={"help": "whether to shuffle the dataset at each epoch"},
    )

    user_data_dir: str = field(
        default="",
        metadata={"help": "path to the module of user-defined dataset"},
    )

@dataclass
class PROTACPredictionWithFlagConfig(PROTACPredictionConfig):
    flag_m: int = field(
        default=3,
        metadata={
            "help": "number of iterations to optimize the perturbations with flag objectives"
        },
    )

    flag_step_size: float = field(
        default=1e-3,
        metadata={
            "help": "learing rate of iterations to optimize the perturbations with flag objective"
        },
    )

    flag_mag: float = field(
        default=1e-3,
        metadata={"help": "magnitude bound for perturbations in flag objectives"},
    )

@register_task("protac_prediction", dataclass=PROTACPredictionConfig)
class PROTACPredictionTask(FairseqTask):
    """
    Graph prediction (classification or regression) task.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.user_data_dir != "":
            self.__import_user_defined_datasets(cfg.user_data_dir)
            if cfg.dataset_name in DATASET_REGISTRY:
                dataset_dict = DATASET_REGISTRY[cfg.dataset_name]
                self.dm = GraphormerDataset(
                    dataset=dataset_dict["dataset"],
                    dataset_source=dataset_dict["source"],
                    train_idx=dataset_dict["train_idx"],
                    valid_idx=dataset_dict["valid_idx"],
                    test_idx=dataset_dict["test_idx"],
                    seed=cfg.seed)
                self.train_size = len(dataset_dict["train_idx"])
                self.valid_size = len(dataset_dict["valid_idx"])
            else:
                raise ValueError(f"dataset {cfg.dataset_name} is not found in customized dataset module {cfg.user_data_dir}")
        else:
            self.dm = GraphormerDataset(
                dataset_spec=cfg.dataset_name,
                dataset_source=cfg.dataset_source,
                seed=cfg.seed,
            )

    def __import_user_defined_datasets(self, dataset_dir):
        dataset_dir = dataset_dir.strip("/")
        module_parent, module_name = os.path.split(dataset_dir)
        sys.path.insert(0, module_parent)
        importlib.import_module(module_name)
        for file in os.listdir(dataset_dir):
            path = os.path.join(dataset_dir, file)
            if (
                not file.startswith("_")
                and not file.startswith(".")
                and (file.endswith(".py") or os.path.isdir(path))
            ):
                task_name = file[: file.find(".py")] if file.endswith(".py") else file
                importlib.import_module(module_name + "." + task_name)

    @classmethod
    def setup_task(cls, cfg, **kwargs):
        assert cfg.num_classes > 0, "Must set task.num_classes"
        task = cls(cfg)
        task.train_step = task.train_step.__get__(task)  # Force method binding
        return task

    def load_dataset(self, split, combine=False, **kwargs):
        """Load a given dataset split (e.g., train, valid, test)."""

        assert split in ["train", "valid", "test"]

        if split == "train":
            batched_data = self.dm.dataset_train
        elif split == "valid":
            batched_data = self.dm.dataset_val
        elif split == "test":
            batched_data = self.dm.dataset_test


        batched_data = BatchedDataDataset(
            batched_data,
            max_node=self.max_nodes(),
            multi_hop_max_dist=self.cfg.multi_hop_max_dist,
            spatial_pos_max=self.cfg.spatial_pos_max,
        )

        data_sizes = np.array([self.max_nodes()] * len(batched_data))

        target = KeyDataset(batched_data, 'target')

        dataset = NestedDictionaryDataset(
            {
                "nsamples": NumSamplesDataset(),
                "net_input": {"batched_data": batched_data},
                "target": target,
            },
            sizes=data_sizes,
        )

        if split == "train" and self.cfg.train_epoch_shuffle:
            dataset = EpochShuffleDataset(
                dataset, num_samples=len(dataset), seed=self.cfg.seed
            )

        logger.info("Loaded {0} with #samples: {1}".format(split, len(dataset)))

        self.datasets[split] = dataset
        return self.datasets[split]

    def build_model(self, cfg):
        from fairseq import models

        with open_dict(cfg) if OmegaConf.is_config(cfg) else contextlib.ExitStack():
            cfg.max_nodes = self.cfg.max_nodes

        model = models.build_model(cfg, self)
        logger.info(f"Model Architecture:\n{model}")

        self.hook = model.encoder.graph_encoder.register_forward_hook(self.activation_saver)

        return model

    def max_nodes(self):
        return self.cfg.max_nodes

    @property
    def source_dictionary(self):
        return None

    @property
    def target_dictionary(self):
        return None

    @property
    def label_dictionary(self):
        return None


@register_task("protac_prediction_with_flag", dataclass=PROTACPredictionWithFlagConfig)
class PROTACPredictionWithFlagTask(PROTACPredictionTask):
    """
    Graph prediction (classification or regression) task.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.flag_m = cfg.flag_m
        self.flag_step_size = cfg.flag_step_size
        self.flag_mag = cfg.flag_mag

        self._val_logits = []
        self._val_targets = []
        self._val_loss = []
        self._val_sample_cnt = 0

        self._train_loss = []
        self._train_targets = []
        self._train_logits = []
        self._train_sample_cnt = 0
        self.activation_saver = ActivationSaver()
        self.hook = None

    def train_step(self, sample, model, criterion, optimizer, update_num, ignore_grad=False):
        print(f"[DEBUG] train_step update_num={update_num}, sample size={sample['nsamples']}", flush=True)

        current_epoch = update_num // 1031
        logger.info(f"[Epoch {current_epoch}] Completed. Update #{update_num} ")

        model.train()
        model.set_num_updates(update_num)

        net_input = sample["net_input"]['batched_data']

        # Create perturbations for protac, target, and e3 node embeddings
        def init_perturb(batch):
            n_graph, n_node = batch['x'].shape[:2]
            shape = (n_graph, n_node, model.encoder.encoder_embed_dim)
            perturb = torch.FloatTensor(*shape).uniform_(-1, 1).to(batch['x'].device)
            if self.flag_mag > 0:
                perturb = perturb * self.flag_mag / math.sqrt(shape[-1])
            else:
                perturb = perturb * self.flag_step_size
            perturb.requires_grad_()
            return perturb

        perturb = {
            "protac": init_perturb(net_input["protac"]),
            "target_protein": init_perturb(net_input["target_protein"]),
            "e3": init_perturb(net_input["e3"]),
        }

        sample["perturb"] = perturb

        with torch.cuda.amp.autocast(enabled=(isinstance(optimizer, AMPOptimizer))):
            loss, sample_size, logging_output = criterion(model, sample)
            if ignore_grad:
                loss *= 0

        loss /= self.flag_m
        total_loss = 0

        for _ in range(self.flag_m - 1):
            optimizer.backward(loss)
            total_loss += loss.detach()

            for key in ["protac", "target_protein", "e3"]:
                grad = perturb[key].grad.detach()
                adv_step = self.flag_step_size * torch.sign(grad)
                updated = perturb[key].detach() + adv_step

                if self.flag_mag > 0:
                    norm = torch.norm(updated, dim=-1, keepdim=True)
                    mask = (norm > self.flag_mag).float()
                    scale = self.flag_mag / norm
                    updated = updated * (mask * scale + (1 - mask))

                perturb[key].data = updated.data
                perturb[key].grad[:] = 0

            sample["perturb"] = perturb

            with torch.cuda.amp.autocast(enabled=(isinstance(optimizer, AMPOptimizer))):
                loss, sample_size, logging_output = criterion(model, sample)
                if ignore_grad:
                    loss *= 0
            loss /= self.flag_m

        optimizer.backward(loss)
        total_loss += loss.detach()
        logging_output["loss"] = total_loss

        # === accumulate for epoch logging ===
        logits, _ = model(**sample["net_input"])  # shape: [B, num_classes]
        targets = model.get_targets(sample, [logits])  # shape: [B]

        self._train_loss.append(loss.detach().cpu())
        self._train_targets.append(targets.detach().cpu())
        self._train_logits.append(logits.detach().cpu())
        self._train_sample_cnt += logits.size(0)

        if self._train_sample_cnt >= self.train_size:
            self.compute_train_epoch_metrics()

        if update_num % 500 == 0:  # every 1000 updates
            acts = self.activation_saver.activations[-1]
            # torch.save(acts, f"../../SAE/checkpoints/acts_step_{update_num}_protac.pt")
            # print(f'Successfully saved acts_step_{update_num}_protac.pt!')
            self.activation_saver.activations.clear()

        return total_loss, sample_size, logging_output


    def valid_step(self, sample, model, criterion):
        model.eval()
        with torch.no_grad():
            logits, attn = model(**sample["net_input"])  # shape: [B, num_classes]
            # save attns
            print('attn', attn.shape)

            targets = model.get_targets(sample, [logits])  # shape: [B]

            # === activation collection ===
            if len(self.activation_saver.activations) > 0:
                acts = self.activation_saver.activations[-1]  # [T, B, D]
                acts = acts.reshape(-1, acts.size(-1))  # flatten to [N_nodes, D]

                # torch.save(acts, f"../../SAE/checkpoints/acts_step_{self._val_sample_cnt}_protac.pt")
                # print(f'Successfully saved acts_step_{self._val_sample_cnt}_protac.pt!')

            # clear after saving to save memory
            self.activation_saver.activations.clear()

            # loss is still required
            loss, sample_size, logging_output = criterion(model, sample)

        self._val_logits.append(logits.detach().cpu())
        self._val_targets.append(targets.detach().cpu())
        self._val_loss.append(loss.detach().cpu())
        self._val_sample_cnt += logits.size(0)

        if self._val_sample_cnt >= self.valid_size:
            self.compute_val_epoch_metrics()

        save_attn_hop(sample, attn, f"../../examples/property_prediction/exmol_save/atten_bias/attn_hop_batch_{self._val_sample_cnt}.pt",
                      multi_hop_max_dist=20)

        return loss, sample_size, logging_output

    def compute_val_epoch_metrics(self):

        try:
            logits = torch.cat(self._val_logits, dim=0)
            targets = torch.cat(self._val_targets, dim=0)
            losses = torch.stack(self._val_loss, dim=0)
            print('logits shape for validation', logits.shape,)

            mean_loss = losses.mean().item()

            probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
            targets = targets.numpy()
            preds = logits.argmax(dim=-1).numpy()

            auc = roc_auc_score(targets, probs)
            f1 = f1_score(targets, preds)
            acc = accuracy_score(targets, preds)
            precison = precision_score(targets, preds, average="macro")
            recall = recall_score(targets, preds, average="macro")
            cm = confusion_matrix(targets, preds)

            np.savez("../../dataset/valid_results.npz", probs=probs, targets=targets, preds=preds)

            logger.info(f"[ValEpoch] Val_sample_count={self._val_sample_cnt} | Loss={mean_loss:.4f} | Accuracy={acc:.4f} | AUC={auc:.4f} | F1={f1:.4f} | Precision={precison:.4f} | Recall={recall:.4f} | "
                        f"TN={cm[0,0]:.4f}, FP={cm[0,1]: .4f}, FN={cm[1,0]:.4f}, TP={cm[1,1]:.4f}")
        except Exception as e:
            logger.warning(f"[ValEpoch] Metric aggregation failed: {e}")

        # Reset for next epoch
        self._val_logits.clear()
        self._val_targets.clear()
        self._val_loss.clear()
        self._val_sample_cnt = 0

    def compute_train_epoch_metrics(self):
        try:
            logits = torch.cat(self._train_logits, dim=0)
            targets = torch.cat(self._train_targets, dim=0)
            losses = torch.stack(self._train_loss, dim=0)

            mean_loss = losses.mean().item()

            probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
            targets = targets.numpy()
            preds = logits.argmax(dim=-1).numpy()

            auc = roc_auc_score(targets, probs)
            f1 = f1_score(targets, preds)
            acc = accuracy_score(targets, preds)
            precison = precision_score(targets, preds, average="macro")
            recall = recall_score(targets, preds, average="macro")
            cm = confusion_matrix(targets, preds)

            np.savez("../../dataset/train_results.npz", probs=probs, targets=targets, preds=preds)

            logger.info(f"[TrainEpoch] Train_sample_count={self._train_sample_cnt} | Loss={mean_loss:.4f} | Accuracy={acc:.4f} | AUC={auc:.4f} | F1={f1:.4f} | Precision={precison:.4f} | Recall={recall:.4f}"
                        f"TN={cm[0,0]:.4f}, FP={cm[0,1]: .4f}, FN={cm[1,0]:.4f}, TP={cm[1,1]:.4f}")
        except Exception as e:
            logger.warning(f"[TrainEpoch] Metric aggregation failed: {e}")

        # Reset for next epoch
        self._train_logits.clear()
        self._train_targets.clear()
        self._train_loss.clear()
        self._train_sample_cnt = 0




