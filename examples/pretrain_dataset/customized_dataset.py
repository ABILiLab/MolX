from molx.data import register_dataset
from dgl.data import QM9
import numpy as np
from sklearn.model_selection import train_test_split
from molx.data.pyg_datasets.pcqm4mv2_dataset import PygPCQM4Mv2Dataset
from molx.data.pyg_datasets.moltextnet_dataset import PygMolTextNetDataset
from molx.data.pyg_datasets.molmask_dataset import MaskPointsDataset
from molx.data.pyg_datasets.pocket_dataset import PocketDataset

from torch_geometric.data import InMemoryDataset

import torch

VOCAB = ['[PAD]', "[CLS]", "[SEP]", "[UNK]", "C", "N", "O", "S", "H", "Cl", "F" ,"Br", "I",
        "Si", "P", "B", "Na", "K", "Al", "Ca", "Sn", "As", "Hg", "Fe", "Zn", "Cr", "Se",
         "Gd", "Au", "Li"]

@register_dataset("combined_pcqm4mv2_moltextnet_pocket")
def create_combined_dataset():
    """Combined dataset: PCQM4Mv2 + MolTextNet + PocketDataset"""

    # === 1. PCQM4Mv2 ===
    pcqm_dataset = PygPCQM4Mv2Dataset()
    print('[Load] PCQM4Mv2:', len(pcqm_dataset))
    idx_split = pcqm_dataset.get_idx_split()
    train_idx_p = idx_split["train"]
    valid_idx_p = idx_split["valid"]
    test_idx_p = idx_split["test-dev"]
    pcqm_dic = {
        "dataset": pcqm_dataset,
        "train_idx": train_idx_p,
        "valid_idx": valid_idx_p,
        "test_idx": test_idx_p,
        "source": "pyg"
    }

    # === 2. MolTextNet ===
    moltextnet_dataset = PygMolTextNetDataset(limit=2000000)
    print('[Load] MolTextNet:', len(moltextnet_dataset))
    idx_split = moltextnet_dataset.get_idx_split()
    train_idx_m = idx_split["train"]
    valid_idx_m = idx_split["valid"]
    test_idx_m = idx_split["test"]
    moltextnet_dic = {
        "dataset": moltextnet_dataset,
        "train_idx": train_idx_m,
        "valid_idx": valid_idx_m,
        "test_idx": test_idx_m,
        "source": "pyg"
    }

    # === 3. PocketDataset ===
    pocket_dataset = PocketDataset(
        root="dataset",
        lmdb_path="train.lmdb",
        cutoff=10.0,
        max_entries=100000     # 1330000
    )
    print('[Load] PocketDataset:', len(pocket_dataset))

    # 简单划分（如果没有固定 split）
    n_pocket = len(pocket_dataset)
    train_end = int(0.8 * n_pocket)
    valid_end = int(0.9 * n_pocket)
    train_idx_c = torch.arange(0, train_end)
    valid_idx_c = torch.arange(train_end, valid_end)
    test_idx_c = torch.arange(valid_end, n_pocket)
    pocket_dic = {
        "dataset": pocket_dataset,
        "train_idx": train_idx_c,
        "valid_idx": valid_idx_c,
        "test_idx": test_idx_c,
        "source": "pyg"
    }

    # === 4. 合并所有 ===
    dataset_ds = [pcqm_dic, moltextnet_dic, pocket_dic]

    datasets = []
    dataset_sources = []
    train_indices = []
    valid_indices = []
    test_indices = []

    idx_offset = 0
    merged_data_list = []

    for d in dataset_ds:
        data_list = [d["dataset"][i] for i in range(len(d["dataset"]))]

        datasets.append(d["dataset"])
        dataset_sources.append(d["source"])

        # Shift indices and append
        train_indices.append(d["train_idx"] + idx_offset)
        valid_indices.append(d["valid_idx"] + idx_offset)
        test_indices.append(d["test_idx"] + idx_offset)

        merged_data_list.extend(data_list)
        idx_offset += len(data_list)

    # === 5. 创建合并后的 PyG Dataset ===
    class MergedDataset(InMemoryDataset):
        def __init__(self, data_list):
            super().__init__(None)
            self.data, self.slices = self.collate(data_list)

        def __len__(self):
            return self.slices['x'].size(0) - 1

        def get(self, idx):
            return super().get(idx)

    merged_dataset = MergedDataset(merged_data_list)

    # === 6. 可选掩码预训练包装 ===
    masked_dataset = MaskPointsDataset(
        root='dataset',
        base_dataset=merged_dataset,
        vocab=VOCAB,
        pad_idx=0,
        mask_idx=1,
        noise_type="normal",
        noise=0.1
    )

    # === 7. 合并索引 ===
    merged_train = torch.cat(train_indices, dim=0)
    merged_valid = torch.cat(valid_indices, dim=0)
    merged_test = torch.cat(test_indices, dim=0)

    print(f'[Summary]')
    print(f'  Total samples: {len(merged_dataset)}')
    print(f'  Train: {len(merged_train)} | Valid: {len(merged_valid)} | Test: {len(merged_test)}')

    return {
        "dataset": masked_dataset,
        "train_idx": merged_train,
        "valid_idx": merged_valid,
        "test_idx": merged_test,
        "source": "pyg"
    }