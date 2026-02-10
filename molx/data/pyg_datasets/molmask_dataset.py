import torch
import numpy as np
from torch_geometric.data import InMemoryDataset, Data

class MaskPointsDataset(InMemoryDataset):
    def __init__(
        self,
        root,
        base_dataset,  # should be a processed InMemoryDataset (e.g., PygPCQM4Mv2Dataset)
        vocab,
        pad_idx: int,
        mask_idx: int,
        noise_type: str = "normal",
        noise: float = 1.0,
        seed: int = 1,
        mask_prob: float = 0.15,
        leave_unmasked_prob: float = 0.1,
        random_token_prob: float = 0.1,
        transform=None,
        pre_transform=None,
    ):
        self.base_dataset = base_dataset
        self.vocab = vocab
        self.pad_idx = pad_idx
        self.mask_idx = mask_idx
        self.noise_type = noise_type
        self.noise = noise
        self.seed = seed
        self.mask_prob = mask_prob
        self.leave_unmasked_prob = leave_unmasked_prob
        self.random_token_prob = random_token_prob

        if random_token_prob > 0.0:
            weights = np.ones(len(self.vocab))

            # Mark special tokens (set prob to 0)
            special_tokens = ['[PAD]', '[CLS]', '[SEP]', '[UNK]']
            for tok in special_tokens:
                idx = self.vocab.index(tok)
                weights[idx] = 0

            self.weights = weights / weights.sum()
        else:
            self.weights = None

        if self.noise_type == "trunc_normal":
            self.noise_f = lambda n: np.clip(np.random.randn(n, 3) * self.noise, -2.0 * self.noise, 2.0 * self.noise)
        elif self.noise_type == "normal":
            self.noise_f = lambda n: np.random.randn(n, 3) * self.noise
        elif self.noise_type == "uniform":
            self.noise_f = lambda n: np.random.uniform(-self.noise, self.noise, size=(n, 3))
        else:
            self.noise_f = lambda n: np.zeros((n, 3))

        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return ['masked_data.pt']

    def process(self):
        np.random.seed(self.seed)

        processed_data_list = []
        for i in range(len(self.base_dataset)):
            data = self.base_dataset[i]
            print('data', data)
            atoms = data.x.numpy()
            coords = data.coords.numpy()
            sz = len(atoms)

            # mask atom positions
            num_mask = int(self.mask_prob * sz + np.random.rand())
            mask_idc = np.random.choice(sz, num_mask, replace=False)
            mask = np.zeros(sz, dtype=bool)
            mask[mask_idc] = True

            targets = coords

            # random token & unmasking logic
            rand_or_unmask_prob = self.random_token_prob + self.leave_unmasked_prob
            unmask = rand_mask = None
            if rand_or_unmask_prob > 0.0:
                rand_or_unmask = mask & (np.random.rand(sz) < rand_or_unmask_prob)
                if self.random_token_prob == 0.0:
                    unmask = rand_or_unmask
                elif self.leave_unmasked_prob == 0.0:
                    rand_mask = rand_or_unmask
                else:
                    unmask_prob = self.leave_unmasked_prob / rand_or_unmask_prob
                    decisions = np.random.rand(sz) < unmask_prob
                    unmask = rand_or_unmask & decisions
                    rand_mask = rand_or_unmask & (~decisions)

            if unmask is not None:
                mask = mask ^ unmask

            # new_atoms = np.copy(atoms)
            # new_atoms[mask] = self.mask_idx

            # if rand_mask is not None and self.weights is not None:
            #     num_rand = rand_mask.sum()
            #     if num_rand > 0:
            #         new_atoms[rand_mask] = np.random.choice(len(self.vocab), num_rand, p=self.weights)

            new_coords = np.copy(coords)
            new_coords[mask] += self.noise_f(mask.sum())

            # Create new Data object
            masked_data = Data(
                x=torch.from_numpy(atoms).long(),
                coords=torch.from_numpy(new_coords).float(),
                coords_targets=torch.from_numpy(targets).float(),
                mask=torch.from_numpy(mask).bool()

            )

            # Keep graph structure from original data
            for attr in ['edge_index', 'edge_attr', 'y', '__num_nodes__']:
                if hasattr(data, attr):
                    setattr(masked_data, attr, getattr(data, attr))

            processed_data_list.append(masked_data)

        data, slices = self.collate(processed_data_list)
        torch.save((data, slices), self.processed_paths[0])
