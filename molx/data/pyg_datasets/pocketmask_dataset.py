from torch_geometric.data import InMemoryDataset, Data
import torch
import numpy as np
import os.path as osp
from tqdm import tqdm

class PygPocketGraphUnsupervisedDataset(InMemoryDataset):
    def __init__(
        self,
        root,
        coord_dataset,
        transform=None,
        pre_transform=None,
        noise_type='normal',
        noise=0.1,
        seed=1,
    ):
        self.atom_dataset = atom_dataset
        self.coord_dataset = coord_dataset
        self.noise_type = noise_type
        self.noise = noise
        self.seed = seed
        self.version = 1

        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['unsup_structural_pretrain.pt']

    def download(self):
        pass  # not used

    def process(self):
        data_list = []

        for i in tqdm(range(len(self.atom_dataset))):
            atom_types = np.asarray(self.atom_dataset[i])
            coords = np.asarray(self.coord_dataset[i])

            num_nodes = len(atom_types)
            assert coords.shape == (num_nodes, 3)

            # Add noise to coordinates (input)
            clean_coords = np.copy(coords)
            noisy_coords = clean_coords + self._get_noise(num_nodes)

            data = Data(
                x=torch.from_numpy(atom_types).long(),        # atom features
                pos=torch.from_numpy(noisy_coords).float(),   # noisy coordinates as input
                coord_target=torch.from_numpy(clean_coords).float(),  # target is original coords
            )
            data.__num_nodes__ = num_nodes
            data_list.append(data)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    def _get_noise(self, n):
        np.random.seed(self.seed)
        if self.noise_type == "trunc_normal":
            return np.clip(np.random.randn(n, 3) * self.noise, -2 * self.noise, 2 * self.noise)
        elif self.noise_type == "normal":
            return np.random.randn(n, 3) * self.noise
        elif self.noise_type == "uniform":
            return np.random.uniform(low=-self.noise, high=self.noise, size=(n, 3))
        return 0.0
