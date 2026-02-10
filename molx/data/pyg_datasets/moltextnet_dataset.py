import os
import os.path as osp
import re
import torch
from tqdm import tqdm
from datasets import load_dataset
from ogb.utils import smiles2graph
from ..utils.prepare_data import smiles2coordgraph
from torch_geometric.data import InMemoryDataset, Data
import numpy as np

from multiprocessing import Pool, cpu_count
from functools import partial
import os, multiprocessing as mp
import itertools
import glob


def _process_entry(entry, smiles2graph):

    try:
        smiles = entry['canonical_smiles']
        description = entry['description']
        mol_id = entry['id']

        graph = smiles2graph(smiles)

        if graph is None:
            return None

        targets = parse_description(description)
        logp = float(targets['LogP'])


        data_dict = {
            'num_nodes': int(graph['num_nodes']),
            'edge_index': graph['edge_index'].tolist(),
            'edge_attr': graph['edge_feat'].tolist(),
            'x': graph['node_feat'].tolist(),
            'coords': graph['coords'].tolist(),
            'y': logp,
        }
        return data_dict

    except Exception as e:
        # Optional: log failed SMILES
        # print(f"Failed to process row: {row} due to {e}")
        return None

def parse_description(desc):
    """Extracts multiple numerical properties from a molecule's description."""
    def extract_number(pattern):
        match = re.search(pattern, desc)
        return float(match.group(1)) if match else float('nan')

    return {
        "MW": extract_number(r"molecular weight .*? <number>([\d\.]+)</number>"),
        "HAC": extract_number(r"total of (\d+) heavy atoms"),
        "HBA": extract_number(r"(\d+) hydrogen bond acceptors"),
        "HBD": extract_number(r"(\d+) donor"),
        "LogP": extract_number(r"logP value .*? <number>([\d\.]+)</number>"),
        "PSA": extract_number(r"polar surface area .*? <number>([\d\.]+)</number>"),
        "Bioactivity_ppm": extract_number(r"minimum effective concentration .*? <number>([\d\.]+)</number>"),
        "QED": extract_number(r"quantitative estimate of drug-likeness .*? <number>([\d\.]+)</number>"),
        "pKa": extract_number(r"acidic pKa .*? <number>([\d\.]+)</number>"),
        "SCS": extract_number(r"SCS.*? <number>([\d\.]+)</number>"),
        "SAS": extract_number(r"SAS.*? <number>([\d\.]+)</number>"),
        "RotBonds": extract_number(r"rotatable bonds \((\d+)\)")
    }


class PygMolTextNetDataset(InMemoryDataset):
    def __init__(self, root='dataset', smiles2graph=smiles2coordgraph, transform=None, pre_transform=None, limit=None, seed=0):
        self.smiles2graph = smiles2graph
        self.dataset_name = 'moltextnet'
        self.limit = limit  # optionally limit the number of entries
        self.seed = seed

        super(PygMolTextNetDataset, self).__init__(osp.join(root, self.dataset_name), transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

        # load all shards
        # files = sorted(glob.glob(osp.join(self.processed_dir, "moltextnet_*.pt")))
        # if len(files) == 0:
        #     raise RuntimeError("No processed shard files found. Did you run process()?")
        #
        # data_list = []
        # slices_list = []
        # for f in files:
        #     data, slices = torch.load(f)
        #     data_list.append(data)
        #     slices_list.append(slices)
        #
        # # merge into single big structure
        # self.data, self.slices = self._merge_shards(data_list, slices_list)

    def _merge_shards(self, data_list, slices_list):
        # merge multiple (data, slices) into one

        out = data_list[0]
        out_slices = slices_list[0]
        offset = {key: out[key].size(0) if hasattr(out[key], "size") else len(out[key])
                  for key in out.keys()}

        for i in range(1, len(data_list)):
            data, slices = data_list[i], slices_list[i]
            for key in data.keys():
                # concatenate tensors
                out[key] = torch.cat([out[key], data[key]], dim=0)

                # update slices (shift by offset)
                shift = offset[key]
                slices[key] = slices[key][1:] + shift
                out_slices[key] = torch.cat([out_slices[key], slices[key]], dim=0)

            # update offsets
            offset = {key: out[key].size(0) for key in out.keys}

        return out, out_slices

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return 'geometric_data_processed.pt'

    def download(self):
        pass  # handled by Hugging Face datasets

    def process(self):
        print("Loading dataset...")
        dataset = load_dataset("liuganghuggingface/moltextnet", split="train")

        if self.limit:
            dataset = dataset.select(range(self.limit))

        print("Processing graphs and extracting regression labels...")
        func = partial(_process_entry, smiles2graph=self.smiles2graph)

        # Use multiprocessing safely
        with Pool(processes=cpu_count()) as pool:
            results = list(tqdm(pool.imap(func, dataset), total=len(dataset)))

        # Filter out failed preprocessing results
        data_list = []
        for d in results:
            if d is None:
                continue
            try:
                data = Data()
                data.__num_nodes__ = d['num_nodes']
                data.edge_index = torch.tensor(d['edge_index']).long()
                data.edge_attr = torch.tensor(d['edge_attr']).long()
                data.x = torch.tensor(d['x']).long()
                data.coords = torch.tensor(d['coords']).float()
                data.y = torch.tensor([d['y']], dtype=torch.float)
                data_list.append(data)
            except Exception as e:
                print(f"Error reconstructing Data: {e}")
                continue

        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        print(f"Saving {len(data_list)} processed graphs to: {self.processed_paths[0]}")
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    # def process(self):
    #     print("Loading dataset...")
    #     dataset = load_dataset("liuganghuggingface/moltextnet", split="train")
    #
    #     if self.limit:
    #         dataset = dataset.select(range(self.limit))
    #
    #     print("Processing graphs and extracting regression labels...")
    #     func = partial(_process_entry, smiles2graph=self.smiles2graph)
    #
    #     # Multiprocessing
    #     with Pool(processes=cpu_count()) as pool:
    #         results = list(tqdm(pool.imap(func, dataset), total=len(dataset)))
    #
    #     # Filter & reconstruct
    #     data_list = []
    #     chunk_size = 50000  # save every 50k molecules
    #     shard_id = 0
    #
    #     for i, d in enumerate(results):
    #         if d is None:
    #             continue
    #         try:
    #             data = Data()
    #             data.__num_nodes__ = d['num_nodes']
    #             data.edge_index = torch.tensor(d['edge_index']).long()
    #             data.edge_attr = torch.tensor(d['edge_attr']).long()
    #             data.x = torch.tensor(d['x']).long()
    #             data.coords = torch.tensor(d['coords']).float()
    #             data.y = torch.tensor([d['y']], dtype=torch.float)
    #             if self.pre_transform is not None:
    #                 data = self.pre_transform(data)
    #             data_list.append(data)
    #         except Exception as e:
    #             print(f"Error reconstructing Data: {e}")
    #             continue
    #
    #         # dump one shard
    #         if (i + 1) % chunk_size == 0:
    #             data, slices = self.collate(data_list)
    #             path = osp.join(self.processed_dir, f"moltextnet_{shard_id}.pt")
    #             torch.save((data, slices), path)
    #             print(f"Saved shard {shard_id} with {len(data_list)} graphs → {path}")
    #             data_list = []
    #             shard_id += 1
    #
    #     # save last incomplete shard
    #     if len(data_list) > 0:
    #         data, slices = self.collate(data_list)
    #         path = osp.join(self.processed_dir, f"moltextnet_{shard_id}.pt")
    #         torch.save((data, slices), path)
    #         print(f"Saved final shard {shard_id} with {len(data_list)} graphs → {path}")

    def get_idx_split(self):
        np.random.seed(self.seed)
        num_data = len(self)
        indices = np.random.permutation(num_data)

        train_end = int(0.8 * num_data)
        valid_end = int(0.9 * num_data)

        train_idx = torch.tensor(indices[:train_end])
        valid_idx = torch.tensor(indices[train_end:valid_end])
        test_idx = torch.tensor(indices[valid_end:])

        return {
            "train": train_idx,
            "valid": valid_idx,
            "test": test_idx
        }


if __name__ == "__main__":
    dataset = PygMolTextNetDataset(limit=10000)  # limit to 10k for testing
    print(f"Loaded dataset with {len(dataset)} samples.")
    print("Example:", dataset[0])
    print("y (multi-target regression):", dataset[0].y)
