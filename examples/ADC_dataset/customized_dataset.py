import os, json, math
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import numpy as np
import torch
from torch_geometric.data import InMemoryDataset, Data

# ---- Optional deps: Biopython for PDB, RDKit for SMILES, ESM for antigen LM ----
from Bio.PDB import PDBParser, Polypeptide
from Bio.SeqUtils import seq1
from molx.data import register_dataset
from sklearn.model_selection import train_test_split

try:
    from rdkit import Chem
except Exception:
    Chem = None

_ESM_AVAILABLE = False
try:
    import esm
    _ESM_AVAILABLE = True
except Exception:
    _ESM_AVAILABLE = False


residue_to_idx = {
    'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4, 'GLU': 5,
    'GLN': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9, 'LEU': 10, 'LYS': 11,
    'MET': 12, 'PHE': 13, 'PRO': 14, 'SER': 15, 'THR': 16,
    'TRP': 17, 'TYR': 18, 'VAL': 19, 'UNK': 20
}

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


AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

def _aa_one_hot(resname: str) -> torch.Tensor:
    # robust 3-letter -> 1-letter (handles MSE, HIP, SEC, etc.)
    res3 = str(resname).strip().upper()[:3]
    try:
        aa1 = seq1(res3).upper()          # e.g. "GLY" -> "G"
    except Exception:
        aa1 = "X"                          # unknown / non-standard
    x = torch.zeros(21, dtype=torch.float32)
    x[AA_TO_IDX.get(aa1, 20)] = 1.0        # 20 = UNK slot
    return x

def _residue_ca_xyz(res):
    ca = res['CA'] if 'CA' in res else None
    if ca is None:
        coords = [a.get_coord() for a in res.get_atoms()]
        return np.mean(coords, axis=0) if len(coords) else np.array([0., 0., 0.])
    return ca.get_coord()

def _torsion_like(res_prev, res, res_next) -> torch.Tensor:
    # lightweight φ/ψ-ish angles from 3 points (not exact Ramachandran)
    def angle(a, b, c):
        ba, bc = a - b, c - b
        denom = (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        cosang = float(np.dot(ba, bc) / denom)
        return math.acos(max(-1.0, min(1.0, cosang)))
    phi = psi = 0.0
    try:
        if res_prev and 'C' in res_prev and 'N' in res and 'CA' in res:
            phi = angle(res_prev['C'].get_coord(), res['N'].get_coord(), res['CA'].get_coord())
        if 'N' in res and 'CA' in res and 'C' in res and res_next and 'N' in res_next:
            psi = angle(res['N'].get_coord(), res['CA'].get_coord(), res['C'].get_coord())
    except Exception:
        pass
    return torch.tensor([phi, psi], dtype=torch.float32)


def build_residue_graph_from_pdb(
        pdb_path: str,
        chain_id: Optional[str] = None,
        r_edge: float = 10.0,
) -> Data:
    """One residue = one node. Edge_attr = [distance]."""
    s = PDBParser(QUIET=True).get_structure("adc", pdb_path)
    model = next(s.get_models())

    # Get chain
    if chain_id is None:
        for ch in model:
            residues = [r for r in ch.get_residues() if Polypeptide.is_aa(r, standard=True)]
            if residues:
                chain = ch
                break
        else:
            raise ValueError(f"No standard residues found in {pdb_path}")
    else:
        chain = model[chain_id]

    residues = [r for r in chain.get_residues() if Polypeptide.is_aa(r, standard=True)]
    if not residues:
        raise ValueError(f"No standard residues in chain {chain_id} of {pdb_path}")

    coords, residue_ids = [], []
    for r in residues:
        coords.append(_residue_ca_xyz(r))
        resname = r.get_resname().upper()
        idx = residue_to_idx.get(resname, residue_to_idx['UNK'])  # default to UNK
        residue_ids.append(idx)

    pos = torch.tensor(np.stack(coords, axis=0), dtype=torch.float32)  # (N, 3)
    x = torch.tensor(residue_ids, dtype=torch.long)  # (N,)
    N = x.size(0)

    # Spatial edges within r_edge
    dij = torch.cdist(pos, pos, p=2.0)  # (N, N)
    spatial_mask = (dij <= r_edge) & (~torch.eye(N, dtype=torch.bool))
    src, dst = spatial_mask.nonzero(as_tuple=True)

    # Sequence edges
    seq_src = torch.arange(0, N - 1, dtype=torch.long)
    seq_dst = torch.arange(1, N, dtype=torch.long)

    # Combine edges (directed)
    edges = torch.cat([
        torch.stack([src, dst], dim=0),
        torch.stack([dst, src], dim=0),
        torch.stack([seq_src, seq_dst], dim=0),
        torch.stack([seq_dst, seq_src], dim=0),
    ], dim=1)

    if edges.numel() == 0:
        return Data(x=x, pos=pos,
                    edge_index=torch.empty(2, 0, dtype=torch.long),
                    edge_attr=torch.empty(0, 1, dtype=torch.float32),
                    n_residues=N)

    edge_index = torch.unique(edges, dim=1)
    i, j = edge_index[0], edge_index[1]

    # edge_attr = distance (Å), shape (E,1)
    edge_attr = dij[i, j].unsqueeze(-1).to(torch.float32)

    return Data(x=x, pos=pos, edge_index=edge_index,
                edge_attr=edge_attr, n_residues=N)


# =========================
# Helpers: Ligand (SMILES → atom graph)
# =========================
def smiles_to_graph(smiles: str) -> Data:
    """
    Build a molecular graph from SMILES with:
      - x:         atom features (float32)
      - coord:     3D coordinates (N, 3) from RDKit ETKDG (float32)
      - edge_index: (2, E) directed edges (long)
      - edge_attr:  edge type as integer index (long): [0=single, 1=double, 2=triple, 3=aromatic]
    """
    if Chem is None:
        raise ImportError("RDKit is required for SMILES → graph. Install 'rdkit-pypi'.")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol = Chem.AddHs(mol)

    # --- Atom features ---
    ATOM_TO_IDX = {elem: idx for idx, elem in enumerate(ATOMS)}

    # Build atom index list
    atom_indices = []
    for a in mol.GetAtoms():
        symbol = a.GetSymbol()
        idx = ATOM_TO_IDX.get(symbol, len(ATOMS))  # default to len(ATOMS) → UNK
        atom_indices.append(idx)

    x = torch.tensor(atom_indices, dtype=torch.long)  # shape: [N]

    # --- Edge features ---
    bond_type_to_index = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }

    edges = []
    edge_types = []

    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()

        if bt not in bond_type_to_index:
            continue  # skip unsupported bond types

        bond_idx = bond_type_to_index[bt]

        # Add bidirectional edges
        edges.append((i, j))
        edge_types.append(bond_idx)

        edges.append((j, i))
        edge_types.append(bond_idx)

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()   # (2, E)
        edge_attr = torch.tensor(edge_types, dtype=torch.long)               # (E,)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0,), dtype=torch.long)

    # --- 3D coordinates ---
    coords = torch.zeros((x.size(0), 3), dtype=torch.float32)
    try:
        from rdkit.Chem import AllChem
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xF00D
        ok = AllChem.EmbedMolecule(mol, params)
        if ok == 0:
            try:
                AllChem.UFFOptimizeMolecule(mol, maxIters=200)
            except Exception:
                pass
            conf = mol.GetConformer()
            coords = torch.tensor(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                 for i in range(mol.GetNumAtoms())],
                dtype=torch.float32
            )
    except Exception:
        pass  # embedding failed; keep coords zero

    return Data(x=x, coord=coords, edge_index=edge_index, edge_attr=edge_attr)


# =========================
# Helpers: Antigen (sequence → global embedding)
# =========================
class _ESMEncoderSingleton:
    _model = None
    _alphabet = None
    _batch_converter = None
    _dim = None

    @classmethod
    def load(cls, model_name: str = "esm2_t12_35M_UR50D", device: str = "cpu"):
        if not _ESM_AVAILABLE:
            raise ImportError("esm is not installed. `pip install fair-esm`.")
        if cls._model is None:
            model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
            model.eval().to(device)
            cls._model = model
            cls._alphabet = alphabet
            cls._batch_converter = alphabet.get_batch_converter()
            cls._dim = model.embed_dim
        return cls._model, cls._alphabet, cls._batch_converter, cls._dim

def antigen_sequence_to_embedding(seq: str, use_esm: bool = True, esm_model_name: str = "esm2_t12_35M_UR50D", device: str = "cpu") -> torch.Tensor:
    """Return a single 1D embedding vector for the antigen sequence."""
    seq = seq.replace(" ", "").strip()
    if use_esm and _ESM_AVAILABLE:
        model, alphabet, batch_converter, dim = _ESMEncoderSingleton.load(esm_model_name, device=device)
        batch = [("antigen", seq)]
        _, _, toks = batch_converter(batch)
        toks = toks.to(device)
        with torch.no_grad():
            out = model(toks, repr_layers=[model.num_layers])
            reps = out["representations"][model.num_layers][0, 1:1+len(seq), :]  # drop BOS/EOS
            emb = reps.mean(dim=0).cpu()  # (D,)
        return emb  # torch.float32
    # Fallback: 20-aa composition + length (scaled)
    comp = torch.zeros(21, dtype=torch.float32)
    L = 0
    for ch in seq:
        idx = AA_TO_IDX.get(ch.upper(), 20)
        comp[idx] += 1.0; L += 1
    if L > 0:
        comp[:20] = comp[:20] / float(L)
        comp[20] = min(L/2000.0, 1.0)  # rough length scale
    return comp  # (21,)


# =========================
# Dataset
# =========================
class GraphData(InMemoryDataset):
    """
    Components:
      - 'heavy_chain': residue graph from heavy_chain_pdb
      - 'light_chain': residue graph from light_chain_pdb
      - 'antigen'    : single-node Data with x[0] = antigen embedding vector
      - 'payload'    : atom graph from payload_smiles
      - 'linker'     : atom graph from linker_smiles
      - labels       : tensor of shape [num_samples]
    JSON (dataset_type).json maps sample_id -> filepaths/strings.
    """
    def __init__(
        self,
        name: str,
        root: str = "data",
        dataset_type: str = "adc",
        r_edge: float = 10.0,
        esm_use: bool = True,
        esm_model_name: str = "esm2_t12_35M_UR50D",
        esm_device: str = "cpu",
        transform=None,
        pre_transform=None
    ):
        self.dataset_type = dataset_type
        self.r_edge = r_edge
        self.esm_use = esm_use
        self.esm_model_name = esm_model_name
        self.esm_device = esm_device

        super().__init__(root, transform, pre_transform)

        idx = {"heavy_chain": 0, "light_chain": 1, "antigen": 2, "payload": 3, "linker": 4}
        if name not in idx:
            raise ValueError(f"Unknown component name: {name}")
        self.component = name
        self.data, self.slices = torch.load(self.processed_paths[idx[name]])

        # labels loaded separately if needed:
        self.labels = torch.load(self.processed_paths[5])

    @property
    def processed_file_names(self) -> List[str]:
        return [
            "heavy_chain.pt",
            "light_chain.pt",
            "antigen.pt",
            "payload.pt",
            "linker.pt",
            "labels.pt",
        ]

    def process(self):
        json_path = os.path.join(self.root, f"{self.dataset_type}.json")
        if not os.path.isfile(json_path):
            raise FileNotFoundError(f"Missing dataset spec JSON: {json_path}")
        with open(json_path, "r") as f:
            name_dic: Dict[str, Dict] = json.load(f)

        sample_ids = list(name_dic.keys())

        # ---- Heavy chain graphs ----
        heavy_graphs = []
        for k in sample_ids:
            entry = name_dic[k]
            hc_pdb = os.path.join(self.root, 'HC', entry["heavy_chain_pdb"])
            hc_id = entry.get("heavy_chain_id", None)
            g = build_residue_graph_from_pdb(hc_pdb, chain_id=hc_id, r_edge=self.r_edge)
            g.sample_id = k
            heavy_graphs.append(g)
        data, slices = self.collate(heavy_graphs)
        torch.save((data, slices), self.processed_paths[0])
        print("[OK] heavy_chain processed")

        # ---- Light chain graphs ----
        light_graphs = []
        for k in sample_ids:
            entry = name_dic[k]
            lc_pdb = os.path.join(self.root, 'LC', entry["light_chain_pdb"])
            lc_id = entry.get("light_chain_id", None)
            g = build_residue_graph_from_pdb(lc_pdb, chain_id=lc_id, r_edge=self.r_edge)
            g.sample_id = k
            light_graphs.append(g)
        data, slices = self.collate(light_graphs)
        torch.save((data, slices), self.processed_paths[1])
        print("[OK] light_chain processed")

        # ---- Antigen global embeddings (as single-node graphs) ----
        antigen_graphs = []
        for k in sample_ids:
            entry = name_dic[k]
            seq = entry["antigen_seq"]
            emb = antigen_sequence_to_embedding(seq, use_esm=self.esm_use, esm_model_name=self.esm_model_name, device=self.esm_device)
            x = emb.unsqueeze(0) if emb.dim() == 1 else emb  # (1,D)
            g = Data(x=x)  # single node holding global embedding
            g.sample_id = k
            antigen_graphs.append(g)
        data, slices = self.collate(antigen_graphs)
        torch.save((data, slices), self.processed_paths[2])
        print("[OK] antigen embeddings processed")

        # ---- Payload graphs (SMILES) ----
        payload_graphs = []
        for k in sample_ids:
            entry = name_dic[k]
            g = smiles_to_graph(entry["payload_smiles"])
            g.sample_id = k
            payload_graphs.append(g)
        data, slices = self.collate(payload_graphs)
        torch.save((data, slices), self.processed_paths[3])
        print("[OK] payload graphs processed")

        # ---- Linker graphs (SMILES) ----
        linker_graphs = []
        for k in sample_ids:
            entry = name_dic[k]
            g = smiles_to_graph(entry["linker_smiles"])
            g.sample_id = k
            linker_graphs.append(g)
        data, slices = self.collate(linker_graphs)
        torch.save((data, slices), self.processed_paths[4])
        print("[OK] linker graphs processed")

        # ---- Labels ----
        labels = torch.tensor([int(name_dic[k]["label"]) for k in sample_ids], dtype=torch.long)
        torch.save(labels, self.processed_paths[5])
        print(f"[OK] labels processed ({labels.numel()} samples)")

from torch.utils.data import Dataset

class ADCDataset(Dataset):
    def __init__(self, heavy_chain, light_chain, antigen, payload, linker, label):
        assert len(heavy_chain) == len(light_chain) == len(antigen) == len(payload) == len(linker) == len(label), \
            "Datasets must be aligned"
        self.heavy_chain = heavy_chain
        self.light_chain = light_chain
        self.antigen = antigen
        self.payload = payload
        self.linker = linker
        self.label = label

    def __len__(self):
        return len(self.heavy_chain)

    def __getitem__(self, idx):
        item = {
            "heavy_chain": self.heavy_chain[idx],
            "light_chain": self.light_chain[idx],
            "antigen": self.antigen[idx],
            "payload": self.payload[idx],
            "linker": self.linker[idx],
            "target": self.label[idx],
        }
        # Attach index info if part is a PyG Data or similar
        for part in ["heavy_chain", "light_chain", "antigen", "payload", "linker", "target"]:
            if hasattr(item[part], "__dict__"):
                item[part].idx = idx
        return item

    def index_select(self, indices):
        return ADCDataset(
            [self.heavy_chain[i] for i in indices],
            [self.light_chain[i] for i in indices],
            [self.antigen[i] for i in indices],
            [self.payload[i] for i in indices],
            [self.linker[i] for i in indices],
            [self.label[i] for i in indices],
        )


@register_dataset("adc_dataset")
def create_customized_dataset():
    max_node = 500  # set to your actual model limit

    dataset_heavy_chain = GraphData(name='heavy_chain', root='../../ADC')
    dataset_light_chain = GraphData(name='light_chain', root='../../ADC')
    dataset_antigen = GraphData(name='antigen', root='../../ADC')
    dataset_payload = GraphData(name='payload', root='../../ADC')
    dataset_linker = GraphData(name='linker', root='../../ADC')
    label = torch.load(os.path.join(dataset_heavy_chain.processed_dir, "labels.pt"))

    assert len(dataset_heavy_chain) == len(dataset_light_chain) == len(dataset_antigen) == len(dataset_payload) == len(dataset_linker) == len(label)

    # Apply max_node filtering across all triples
    filtered_idx = [
        i for i in range(len(dataset_heavy_chain))
        if dataset_heavy_chain[i].x.size(0) <= max_node
        and dataset_light_chain[i].x.size(0) <= max_node
        and dataset_payload[i].x.size(0) <= max_node
        and dataset_linker[i].x.size(0) <= max_node
    ]

    for i in range(len(dataset_heavy_chain)):
        print('heavy_chain graph size', dataset_heavy_chain[i].x.size(0))
        print('light_chain graph size', dataset_light_chain[i].x.size(0))
        print('payload graph size', dataset_payload[i].x.size(0))
        print('linker graph size', dataset_linker[i].x.size(0))


    # Filter datasets
    dataset_heavy_chain = dataset_heavy_chain.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    dataset_light_chain = dataset_light_chain.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    dataset_antigen = dataset_antigen.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    dataset_payload = dataset_payload.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    dataset_linker = dataset_linker.index_select(torch.tensor(filtered_idx, dtype=torch.long))
    label = label[filtered_idx]

    num_graphs = len(dataset_heavy_chain)
    print('num_graphs', num_graphs)

    # Split
    train_valid_idx, test_idx = train_test_split(
        np.arange(num_graphs), test_size=num_graphs // 10, random_state=0
    )
    train_idx, valid_idx = train_test_split(
        train_valid_idx, test_size=num_graphs // 10, random_state=0
    )
    print('train_idx', train_idx)
    print('valid_idx', valid_idx)
    print('test_idx', test_idx)

    dataset = ADCDataset(dataset_heavy_chain, dataset_light_chain, dataset_antigen, dataset_payload, dataset_linker, label)

    return {
        "dataset": dataset,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
        "source": "pyg"
    }
