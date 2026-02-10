from molx.data import register_dataset
from torch.utils.data import Dataset
from dgl.data import QM9
from sklearn.model_selection import train_test_split
from torch_geometric.data import InMemoryDataset, Data
import torch
from os.path import basename, splitext, isfile
from pymol import cmd
import numpy as np
import os
import json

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

class PROTACTripleDataset(Dataset):
    def __init__(self, protac, target, e3, label):
        assert len(protac) == len(target) == len(e3), "Datasets must be aligned"
        self.protac = protac
        self.target = target
        self.e3 = e3
        self.label = label

    def __len__(self):
        return len(self.protac)


    def __getitem__(self, idx):
        item =  {
            "protac": self.protac[idx],
            "target_protein": self.target[idx],
            "e3": self.e3[idx],
            "target": self.label[idx]
        }
        for part in ['protac', 'target_protein', 'e3', 'target']:
            if hasattr(item[part], '__dict__'):
                item[part].idx = idx

        return item

    def index_select(self, indices):
        return PROTACTripleDataset(
            [self.protac[i] for i in indices],
            [self.target[i] for i in indices],
            [self.e3[i] for i in indices],
            [self.label[i] for i in indices],
        )


class GraphData(InMemoryDataset):
    def __init__(self, name, root="data", select_pocket_war=None, select_pocket_e3=None, conv_name='EGNN', dataset_type='name_fine'):
        self.select_pocket_war = select_pocket_war
        self.select_pocket_e3 = select_pocket_e3
        self.conv_name = conv_name
        self.dataset_type = dataset_type

        super().__init__(root)

        if name == "protac":
            self.data, self.slices = torch.load(self.processed_paths[0])
        elif name == "ligase_pocket":
            self.data, self.slices = torch.load(self.processed_paths[1])
        elif name == "target_pocket":
            self.data, self.slices = torch.load(self.processed_paths[2])

    @property
    def processed_file_names(self):
        return ["protac.pt",
                "ligase_pocket.pt",
                "target_pocket.pt",
                'feature.pt',
                "label.pt",
                ]

    def process(self):
        with open(os.path.join(self.root, '{}.json'.format(self.dataset_type)), 'r') as f:
            name_dic = json.load(f)

        key_list = list(name_dic.keys())

        print('Pocket selection starts!')
        tar_path_d, e3_path_d = {}, {}
        for key in key_list:
            tar_path = os.path.join(self.root, 'target_pocket', name_dic[key]['tar_path'])
            war_path = os.path.join(self.root, 'target_ligand', name_dic[key]['war_path'])
            e3_ligase_path = os.path.join(self.root, 'ligase_pocket', name_dic[key]['e3_ligase_path'])
            e3_lig_path = os.path.join(self.root, 'ligase_ligand', name_dic[key]['e3_lig_path'])

            if isinstance(self.select_pocket_war, int):
                tar_name = basename(splitext(tar_path)[0])
                war_name = basename(splitext(war_path)[0])
                selection_name = '%s_pocket_%d' % (tar_name, self.select_pocket_war)
                tar_path_s = '../../MG/selected_target/' + selection_name + '.mol2'    #
                if not isfile(tar_path_s):
                    print("Selecting residues within %d of warhead" % self.select_pocket_war)
                    try:
                        cmd.load(tar_path, format='pdb')
                        cmd.load(war_path, format='mol2')
                        cmd.select(selection_name,
                                   selection='(not %s) & br. all within %d of %s'
                                             % (war_name, self.select_pocket_war, war_name))
                        cmd.save(tar_path_s, selection_name)
                        cmd.delete('all')
                    except:
                        print(f'Error in pocket selection for {selection_name}')
                tar_path = tar_path_s
                tar_path_d[key] = tar_path
                # cmd.quit()
            if isinstance(self.select_pocket_e3, int):
                e3_name = basename(splitext(e3_ligase_path)[0])
                e3_lig_name = basename(splitext(e3_lig_path)[0])
                selection_name = '%s_pocket_%d' % (e3_name, self.select_pocket_e3)
                e3_ligase_path_s = '../../MG/selected_e3/' + selection_name + '.mol2'
                if not isfile(e3_ligase_path_s):
                    print("Selecting residues within %d of e3 ligand" % self.select_pocket_e3)
                    cmd.load(e3_ligase_path, format='pdb')
                    cmd.load(e3_lig_path, format='mol2')

                    cmd.select(name=selection_name,
                               selection='(not %s) & br. all within %d of %s'
                                         % (e3_lig_name, self.select_pocket_e3, e3_lig_name))
                    cmd.save(e3_ligase_path_s, selection_name)
                    cmd.delete('all')
                e3_ligase_path = e3_ligase_path_s
                e3_path_d[key] = e3_ligase_path
        print('Pocket selection finished!')

        protac_graphs = []
        for key in key_list:
            if self.conv_name == 'EGNN':
                graph = mol2_to_graph_coords(os.path.join(self.root, 'protac', name_dic[key]['protac_path']), ATOMS,
                                             False, 'pocket', lbl=name_dic[key]['label']) # input_type: ligand for protac
            else:
                graph = mol2graph(os.path.join(self.root, 'protac', name_dic[key]['protac_path']), ATOMS, 'ligand',
                                  lbl=name_dic[key]['label'])
            protac_graphs.append(graph)
        data, slices = self.collate(protac_graphs)
        torch.save((data, slices), self.processed_paths[0])
        print('protac graph processed!')

        ligase_pocket = []
        for key in key_list:
            if isinstance(self.select_pocket_e3, int):
                if self.conv_name == 'EGNN':
                    graph = mol2_to_graph_coords(e3_path_d[key], ATOMS, False, 'protein',
                                                 lbl=name_dic[key]['label'])
                else:
                    graph = mol2graph(e3_path_d[key], ATOMS, 'pocket', lbl=name_dic[key]['label'])
            else:
                mol2path = pdb_to_mol2(os.path.join(self.root, 'ligase_pocket', name_dic[key]['e3_ligase_path']))
                if self.conv_name == 'EGNN':
                    graph = mol2_to_graph_coords(mol2path, ATOMS, False, 'protein',
                                                 lbl=name_dic[key]['label'])
                else:
                    graph = mol2graph(mol2path, ATOMS, 'protein', lbl=name_dic[key]['label'])
                # graph = pdb2graph(os.path.join(self.root, 'ligase_pocket', name_dic[key]['e3_ligase_path']))
            ligase_pocket.append(graph)
        data, slices = self.collate(ligase_pocket)
        torch.save((data, slices), self.processed_paths[1])
        print('ligase_pocket processed!')

        target_pocket = []
        for key in key_list:
            try:
                if isinstance(self.select_pocket_war, int):
                    if self.conv_name == 'EGNN':
                        graph = mol2_to_graph_coords(tar_path_d[key], ATOMS, False, 'protein',
                                                     lbl=name_dic[key]['label'])
                    else:
                        graph = mol2graph(tar_path_d[key], ATOMS, 'pocket', lbl=name_dic[key]['label'])
                else:
                    mol2path = pdb_to_mol2(os.path.join(self.root, 'target_pocket', name_dic[key]['tar_path']))
                    if self.conv_name == 'EGNN':
                        graph = mol2_to_graph_coords(mol2path, ATOMS, False, 'protein',
                                                     lbl=name_dic[key]['label'])
                    else:
                        graph = mol2graph(mol2path, ATOMS, 'protein', lbl=name_dic[key]['label'])
                    # graph = pdb2graph(os.path.join(self.root, 'target_pocket', name_dic[key]['tar_path']))
            except:
                # pass
                print('Something wrong!')
                print('{}: {}'.format(key, name_dic[key]))
            target_pocket.append(graph)
        data, slices = self.collate(target_pocket)
        torch.save((data, slices), self.processed_paths[2])
        print('target_pocket processed!')

        # features = []
        # with open('../../dataset/features/protac_feature.npy', 'rb') as f:
        #     protac_feature = np.load(f, allow_pickle=True)
        #
        # with open('./data/PROTAC/features/target_feature.npy', 'rb') as f:
        #     target_feature = np.load(f, allow_pickle=True)
        #
        # with open('./data/PROTAC/features/e3_feature.npy', 'rb') as f:
        #     e3_feature = np.load(f, allow_pickle=True)
        #
        # feature = np.concatenate((protac_feature, target_feature, e3_feature), axis=1)
        # torch.save(feature, self.processed_paths[3])
        # print('Features processed!')

        labels = []
        for key in key_list:
            labels.append(name_dic[key]['label'])
        labels = torch.tensor(labels, dtype=torch.int64)
        torch.save(labels, self.processed_paths[4])
        print('Labels processed!')

def mol2_to_graph_coords(mol2_file, ATOM_TYPE, using_hydrogen, input_type, lbl):
    '''
        Convert an Mol2 file to a list of lists of blocks for each molecule / residue.

        Parameters:
            mol2_file: Path to the Mol2 file
            using_hydrogen: Whether to preserve hydrogen atoms, default false
            input_type: "protein" or "ligand" (small molecule). If not specified, deduce from the mol2 file

        Returns:
            A list of blocks reprensenting a small molecule / protein, etc.
    '''
    # Read Mol2 file
    with open(mol2_file, 'r') as fin:
        lines = fin.readlines()

    atom_lines = lines[lines.index('@<TRIPOS>ATOM\n')+1:lines.index('@<TRIPOS>BOND\n')]
    if input_type == 'ligand':
        bond_lines = lines[lines.index('@<TRIPOS>BOND\n') + 1:]
    else:
        bond_lines = lines[lines.index('@<TRIPOS>BOND\n')+1:lines.index('@<TRIPOS>SUBSTRUCTURE\n')]

    def extract_coord(line):
        indx = line.split()[0]
        element = line.split()[5].split('.')[0]
        x, y, z= line.split()[2:5]

        return indx, element, [float(x), float(y), float(z)]

    # to graph
    coord_list, atom_list, index_list = [], [], []
    cnt = 0
    for line in atom_lines:
        if len(line.split()) < 6:
            print('atom error!')
            print(line)
            continue
        indx, element, coord = extract_coord(line)
        if not using_hydrogen and element == 'H':
            continue
        coord_list.append(coord)
        atom_list.append(ATOM_TYPE.index(element)
                     if element in ATOM_TYPE
                     else len(ATOM_TYPE))
        index_list.append(indx)
    src_edge, dst_edge, edge_attr = [], [], []
    for line in bond_lines:
        _, src, dst, _type = line.split()
        if _type.isdigit():
            _type = int(_type)
        elif _type == 'ar':  # aromatic
            _type = 4
        elif _type == 'am':  # amide
            _type = 5
        elif _type in ['du', 'un', 'nc']:
            continue
        else:
            raise ValueError(f'bond type {_type} not recognized!')
        if src not in index_list or dst not in index_list:
            continue

        src, dst =  index_list.index(src), index_list.index(dst)
        src_edge.append(src)
        dst_edge.append(dst)
        edge_attr.append(_type)


    x = torch.tensor(atom_list)
    edge_idx = torch.tensor([src_edge + dst_edge, dst_edge + src_edge], dtype=torch.long)
    edge_attr = torch.tensor(edge_attr + edge_attr)
    coords = torch.tensor(coord_list)
    y = torch.tensor(lbl, dtype=torch.int64)
    graph = Data(x=x, coord=coords, edge_index=edge_idx, edge_attr=edge_attr)

    graph.y = y

    for idx in src_edge + dst_edge:
        if idx >= len(coord_list):
            raise ValueError(f'atom {idx} in {mol2_file} out of range!')

    return graph

def mol2graph(path, ATOM_TYPE, input_type, lbl):
    with open(path) as f:
        lines = f.readlines()
    atom_lines = lines[lines.index('@<TRIPOS>ATOM\n')+1:lines.index('@<TRIPOS>BOND\n')]
    if input_type == 'ligand':
        bond_lines = lines[lines.index('@<TRIPOS>BOND\n') + 1:]
    else:
        bond_lines = lines[lines.index('@<TRIPOS>BOND\n')+1:lines.index('@<TRIPOS>SUBSTRUCTURE\n')]
    atoms = []
    for atom in atom_lines:
        if len(atom.split()) < 6:
            print('atom error!')
            print(path)
            continue
        ele = atom.split()[5].split('.')[0]
        atoms.append(ATOM_TYPE.index(ele)
                        if ele in ATOM_TYPE
                        else len(ATOM_TYPE))
    edge_1 = [int(i.split()[1])-1 for i in bond_lines]
    edge_2 = [int(i.split()[2])-1 for i in bond_lines]
    edge_attr = [EDGE_ATTR[i.split()[3]] for i in bond_lines]
    x = torch.tensor(atoms)
    edge_idx=torch.tensor([edge_1+edge_2,edge_2+edge_1])
    edge_attr=torch.tensor(edge_attr+edge_attr)
    y = torch.tensor(lbl, dtype=torch.int64)
    graph = Data(x=x, edge_index=edge_idx, edge_attr=edge_attr, y=y)
    return graph

def pdb_to_mol2(pdb_path):

    mol2path = os.path.splitext(pdb_path)[0] + ".mol2"
    cmd.load(pdb_path, format='pdb')
    cmd.save(mol2path, format='mol2')
    cmd.delete('all')

    return mol2path


@register_dataset("mg_dataset")
def create_customized_dataset():
    max_node = 400  # set to your actual model limit

    dataset_protac = GraphData(name='protac', root='../../MG', select_pocket_e3=3, select_pocket_war=3, dataset_type='all')
    dataset_target = GraphData(name='target_pocket', root='../../MG', select_pocket_e3=3, select_pocket_war=3, dataset_type='all')
    dataset_e3 = GraphData(name='ligase_pocket', root='../../MG', select_pocket_e3=3, select_pocket_war=3, dataset_type='all')
    label = torch.load(os.path.join(dataset_target.processed_dir, "label.pt"))

    assert len(dataset_protac) == len(dataset_target) == len(dataset_e3) == len(label)

    # Apply max_node filtering across all triples
    filtered_idx = [
        i for i in range(len(dataset_protac))
        if dataset_protac[i].x.size(0) <= max_node
        and dataset_target[i].x.size(0) <= max_node
        and dataset_e3[i].x.size(0) <= max_node
    ]

    for i in range(len(dataset_protac)):
        print('mg graph size', dataset_protac[i].x.size(0))
        print('target graph size', dataset_target[i].x.size(0))
        print('e3 graph size', dataset_e3[i].x.size(0))

    # Filter datasets
    dataset_protac = dataset_protac.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    dataset_target = dataset_target.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    dataset_e3 = dataset_e3.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    label = label[filtered_idx]

    with open('../../MG/all.json', 'r') as f:
        name_dic = json.load(f)

    data_names_all = list(name_dic.values())
    data_names = [data_names_all[i] for i in filtered_idx]
    np.savetxt('../../MG/data_names_filtered.txt', data_names, fmt='%s')

    num_graphs = len(dataset_protac)
    print('num_graphs', num_graphs)

    # Split
    train_valid_idx, test_idx = train_test_split(
        np.arange(num_graphs), test_size=num_graphs // 10, random_state=0
    )
    train_idx, valid_idx = train_test_split(
        train_valid_idx, test_size=num_graphs // 5, random_state=0
    )
    print('train_idx', train_idx)
    print('valid_idx', valid_idx)
    print('test_idx', test_idx)

    dataset = PROTACTripleDataset(dataset_protac, dataset_target, dataset_e3, label)

    return {
        "dataset": dataset,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
        "source": "pyg"
    }
