import os
import lmdb
import pickle
import numpy as np
import torch
from tqdm import tqdm
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.data.separate import separate


# =====================================
# 1. 原子字典：使用整数索引
# =====================================
ATOM_VOCAB = ['[PAD]', "[CLS]", "[SEP]", "[UNK]", "C", "N", "O", "S", "H", "Cl", "F" ,"Br", "I",
        "Si", "P", "B", "Na", "K", "Al", "Ca", "Sn", "As", "Hg", "Fe", "Zn", "Cr", "Se",
         "Gd", "Au", "Li"]

def atom_name_to_index(atom_name: str):
    """Convert atom symbol (e.g. 'CA', 'O', 'CL') to integer index."""
    for i, name in enumerate(ATOM_VOCAB):
        if atom_name.startswith(name):
            return i
    return len(ATOM_VOCAB)  # unknown element token


# =====================================
# 2. 辅助函数：基于距离的边构建
# =====================================
def build_edges(coords: np.ndarray, cutoff: float = 5.0):
    coords = np.asarray(coords, dtype=np.float32)
    N = len(coords)
    if N == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 1), dtype=np.float32)

    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)

    edge_mask = (dists > 0) & (dists < cutoff)
    src, dst = np.nonzero(edge_mask)
    edge_index = np.stack([src, dst], axis=0)
    edge_attr = dists[edge_mask].reshape(-1, 1)
    return edge_index, edge_attr


# =====================================
# 3. PocketDataset (MolTextNet 格式)
# =====================================
class PocketDataset(InMemoryDataset):
    def __init__(self, root='dataset', lmdb_path='train.lmdb',
                 transform=None, pre_transform=None,
                 cutoff=5.0, max_entries=None):
        self.cutoff = cutoff
        self.max_entries = max_entries
        self.dataset_name = 'pocket'
        self.lmdb_path = lmdb_path
        super(PocketDataset, self).__init__(os.path.join(root, self.dataset_name), transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return ['protein_pocket_processed.pt']

    def process(self):
        import math

        env = lmdb.open(os.path.join(self.raw_dir, self.lmdb_path),
                        subdir=False,
                        readonly=True,
                        lock=False,
                        readahead=False,
                        meminit=False,
                        max_readers=256
                        )
        txn = env.begin()
        keys = [key for key, _ in txn.cursor()]

        # ====== 限制加载数量 ======
        if self.max_entries is not None:
            keys = keys[:self.max_entries]

        print(f"Processing {len(keys)} pocket entries from {self.lmdb_path} ...")

        data_list = []
        y_values = []

        for key in tqdm(keys, desc="LMDB → PyG Data"):
            item = pickle.loads(txn.get(key))
            coords = np.array(item['coordinates'][0], dtype=np.float32)
            atoms = item['atoms']
            meta_fpocket = item.get('meta_info', {}).get('fpocket', {})

            # === 数据合法性检查 ===
            if len(coords) != len(atoms) or len(atoms) == 0:
                continue

            # === 节点特征 ===
            node_feat = np.array([atom_name_to_index(a) for a in atoms], dtype=np.int64)
            num_nodes = len(node_feat)

            # === 构建边 ===
            edge_index, edge_attr = build_edges(coords, cutoff=self.cutoff)

            # === Volume 作为 y ===
            vol_raw = meta_fpocket.get('Volume', None)
            try:
                vol = float(vol_raw)
            except Exception:
                vol = math.nan
            if math.isnan(vol):
                continue

            vol = np.log1p(vol)
            y_values.append(vol)

            # === 构建 Data ===
            data = Data()
            data.__num_nodes__ = int(num_nodes)
            data.edge_index = torch.from_numpy(edge_index).to(torch.int64)
            data.edge_attr = torch.from_numpy((edge_attr * 10).astype(np.int64))
            data.x = torch.from_numpy(node_feat).to(torch.int64)
            data.coords = torch.from_numpy(coords).to(torch.float)
            data.y = torch.tensor([vol], dtype=torch.float)

            data_list.append(data)

        env.close()

        # === 计算目标标准化参数 ===
        if len(y_values) == 0:
            print("⚠️ No valid pocket entries found.")
            return

        y_arr = np.array(y_values)
        mean_y = np.mean(y_arr)
        std_y = np.std(y_arr) + 1e-6
        torch.save({"mean": mean_y, "std": std_y}, os.path.join(self.processed_dir, "pocket_y_stats.pt"))

        # === 对所有样本的 y 做标准化 ===
        for d in data_list:
            d.y = (d.y - mean_y) / std_y

        # === 保存全部数据 ===
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

        print(f"\n✅ Finished LMDB→PyG conversion")
        print(f"  Total valid samples: {len(data_list)}")
        print(f"  Volume(log1p) mean={mean_y:.4f}, std={std_y:.4f}")
        print(f"  Cutoff: {self.cutoff:.1f} Å")
        print(f"  Saved to: {self.processed_paths[0]}")


# =====================================
# 4. 运行示例
# =====================================
if __name__ == "__main__":
    dataset = PocketDataset(
        root='dataset/pocket',
        lmdb_path='train.lmdb',
        cutoff=5.0,          # 距离阈值（Å）
        max_entries=500      # 可限制数量进行调试
    )

    print("Dataset loaded:", len(dataset))
    print("Example data:", dataset[0])
    print("Node feature (x):", dataset[0].x[:10])
    print("Position (pos):", dataset[0].pos[:3])
    print("Edge index shape:", dataset[0].edge_index.shape)
