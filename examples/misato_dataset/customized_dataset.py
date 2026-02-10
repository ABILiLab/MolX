from molx.data import register_dataset
from torch.utils.data import Dataset
from dgl.data import QM9
from sklearn.model_selection import train_test_split
from torch_geometric.data import InMemoryDataset, Data
import torch
from os.path import basename, splitext, isfile
import numpy as np
import os
import glob

ATOMS = [ # Periodic Table
    # 1
    'H', 'He',
    # 2
    'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    # 3
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
    # 4
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
    # 5
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'In', 'Sn', 'Sb', 'Te', 'I', 'Xe',
    # 6
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy',
    'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi',
    'Po', 'At', 'Rn',
    # 7
    'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk',
    'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr',
    'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg', 'Cn', 'Nh', 'Fl', 'Mc',
    'Lv', 'Ts', 'Og'
]
EDGE_ATTR = {'1':1,'2':2,'3':3,'ar':4,'am':5}

class MISATODataset(Dataset):
    def __init__(self, molecule, label):
        assert len(molecule) == len(label), "Datasets must be aligned"
        self.molecule = molecule
        self.label = label

    def __len__(self):
        return len(self.molecule)


    def __getitem__(self, idx):
        item =  {
            "molecule": self.molecule[idx],
            "target": self.label[idx]
        }
        for part in ['molecule', 'target']:
            if hasattr(item[part], '__dict__'):
                item[part].idx = idx

        return item

    def index_select(self, indices):
        return MISATODataset(
            [self.molecule[i] for i in indices],
            [self.label[i] for i in indices],
        )


class GraphData(InMemoryDataset):
    def __init__(self, name, root="../../MISATO", conv_name='EGNN', dataset_type='name_fine'):
        self.conv_name = conv_name
        self.dataset_type = dataset_type

        super().__init__(root)

        if name == "molecule":
            self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return ["molecule.pt",
                "label.pt",
                'data_names.txt'
                ]

    def process(self):
        # directory where you saved graphs in the previous script
        graph_dir = os.path.join(self.root, "graphs")
        graph_files = sorted(glob.glob(os.path.join(graph_dir, "*.pt")))
        if not graph_files:
            raise RuntimeError(f"No graphs found in {graph_dir}")

        data_list = []
        data_names = []
        labels = []

        for gf in graph_files:
            data = torch.load(gf)
            if 'y' in data and data.y is not None and not torch.isnan(data.y).any():
                data_list.append(data)
                data_names.append(gf)
                labels.append(data.y.item())
            else:
                continue

        # apply optional transforms
        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])  # molecule.pt
        torch.save(torch.tensor(labels, dtype=torch.float32), self.processed_paths[1])  # label.pt
        np.savetxt(self.processed_paths[2], data_names, fmt='%s')
        print(f"Processed {len(data_list)} graphs into {self.processed_paths[0]}")

@register_dataset("misato_dataset")
def create_customized_dataset():
    max_node = 400  # set to your actual model limit

    dataset_mol = GraphData(name='molecule')
    label = torch.load(os.path.join(dataset_mol.processed_dir, "label.pt"))

    assert len(dataset_mol) == len(label)

    # Apply max_node filtering across all triples
    filtered_idx = [
        i for i in range(len(dataset_mol))
        if dataset_mol[i].x.size(0) <= max_node
    ]

    # Filter datasets
    dataset_mol = dataset_mol.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    label = label[filtered_idx]
    data_names = np.loadtxt('../../MISATO/processed/data_names.txt', dtype=str)
    data_names = data_names[filtered_idx]
    np.savetxt('../../MISATO/processed/data_names_filtered.txt', data_names, fmt='%s')
    np.savetxt('../../MISATO/processed/label.txt', label, fmt='%.8f')

    num_graphs = len(dataset_mol)
    print('num_graphs after filtering', num_graphs)
    for i in range(len(dataset_mol)):
        print('molecule graph size', dataset_mol[i].x.size(0))

    # Split
    train_valid_idx, test_idx = train_test_split(
        np.arange(num_graphs), test_size=num_graphs // 10, random_state=0
    )
    train_idx, valid_idx = train_test_split(
        train_valid_idx, test_size=num_graphs // 5, random_state=0
    )
    print('train_idx', len(train_idx))
    print('valid_idx', len(valid_idx))
    print('test_idx', len(test_idx))


    dataset = MISATODataset(dataset_mol, label)

    return {
        "dataset": dataset,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
        "source": "pyg"
    }
