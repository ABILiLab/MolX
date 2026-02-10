# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch
from torch_geometric.data import Batch


def pad_1d_unsqueeze(x, padlen):
    x = x + 1  # pad id = 0
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen], dtype=x.dtype)
        new_x[:xlen] = x
        x = new_x
    return x.unsqueeze(0)


def pad_2d_unsqueeze(x, padlen):
    if x.dim() == 1:
        x = x.unsqueeze(1)
    x = x + 1  # pad id = 0
    xlen, xdim = x.size()
    if xlen < padlen:
        new_x = x.new_zeros([padlen, xdim], dtype=x.dtype)
        new_x[:xlen, :] = x
        x = new_x
    return x.unsqueeze(0)


def pad_attn_bias_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen], dtype=x.dtype).fill_(float("-inf"))
        new_x[:xlen, :xlen] = x
        new_x[xlen:, :xlen] = 0
        x = new_x
    return x.unsqueeze(0)


def pad_edge_type_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen, x.size(-1)], dtype=x.dtype)
        new_x[:xlen, :xlen, :] = x
        x = new_x
    return x.unsqueeze(0)


def pad_spatial_pos_unsqueeze(x, padlen):
    x = x + 1
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen], dtype=x.dtype)
        new_x[:xlen, :xlen] = x
        x = new_x
    return x.unsqueeze(0)


def pad_3d_unsqueeze(x, padlen1, padlen2, padlen3):
    x = x + 1
    xlen1, xlen2, xlen3, xlen4 = x.size()
    if xlen1 < padlen1 or xlen2 < padlen2 or xlen3 < padlen3:
        new_x = x.new_zeros([padlen1, padlen2, padlen3, xlen4], dtype=x.dtype)
        new_x[:xlen1, :xlen2, :xlen3, :] = x
        x = new_x
    return x.unsqueeze(0)


def collator(items, max_node=512, multi_hop_max_dist=20, spatial_pos_max=20):

    items = [item for item in items if item is not None and item.x.size(0) <= max_node]
    items = [
        (
            item.idx,
            item.attn_bias,
            item.attn_edge_type,
            item.spatial_pos,
            item.in_degree,
            item.out_degree,
            item.x,
            item.edge_input[:, :, :multi_hop_max_dist, :],
            # item.y,
        )
        for item in items
    ]
    (
        idxs,
        attn_biases,
        attn_edge_types,
        spatial_poses,
        in_degrees,
        out_degrees,
        xs,
        edge_inputs,
        # ys,
    ) = zip(*items)

    for idx, _ in enumerate(attn_biases):
        attn_biases[idx][1:, 1:][spatial_poses[idx] >= spatial_pos_max] = float("-inf")
    max_node_num = max(i.size(0) for i in xs)
    max_dist = max(i.size(-2) for i in edge_inputs)
    # y = torch.cat(ys)
    x = torch.cat([pad_2d_unsqueeze(i, max_node_num) for i in xs])
    edge_input = torch.cat(
        [pad_3d_unsqueeze(i, max_node_num, max_node_num, max_dist) for i in edge_inputs]
    )
    attn_bias = torch.cat(
        [pad_attn_bias_unsqueeze(i, max_node_num + 1) for i in attn_biases]
    )
    attn_edge_type = torch.cat(
        [pad_edge_type_unsqueeze(i, max_node_num) for i in attn_edge_types]
    )
    spatial_pos = torch.cat(
        [pad_spatial_pos_unsqueeze(i, max_node_num) for i in spatial_poses]
    )
    in_degree = torch.cat([pad_1d_unsqueeze(i, max_node_num) for i in in_degrees])

    return dict(
        idx=torch.LongTensor(idxs),
        attn_bias=attn_bias,
        attn_edge_type=attn_edge_type,
        spatial_pos=spatial_pos,
        in_degree=in_degree,
        out_degree=in_degree,  # for undirected graph
        x=x,
        edge_input=edge_input,
        # y=y,
    )

def safe_triple_input_collator(samples, max_node=512, multi_hop_max_dist=20, spatial_pos_max=20):
    try:
        return triple_input_collator(samples, max_node=max_node, multi_hop_max_dist=multi_hop_max_dist, spatial_pos_max=spatial_pos_max)
    except Exception as e:
        print(f"[Collator] Batch skipped due to: {e}")
        return None  # causes dataset to skip this batch


def triple_input_collator(samples, max_node=512, multi_hop_max_dist=20, spatial_pos_max=20):

    filtered = []
    for s in samples:
        try:
            graph_keys = [key for key in s.keys() if key != 'target']
            if all(g is not None and g.x.size(0) <= max_node for g in [s[key] for key in graph_keys]):
                filtered.append(s)
            else:
                print(f"[collater] Sample skipped due to max_node filter", flush=True)
        except Exception as e:
            print(f"[collater] Error filtering sample: {e}", flush=True)

    if len(filtered) == 0:
        print("[collater] WARNING: No valid samples in batch after filtering. Returning None", flush=True)
        return None  # or return {} if Fairseq can handle it

    protac_list = [s['protac'] for s in filtered]
    target_list = [s['target_protein'] for s in filtered]
    e3_list = [s['e3'] for s in filtered]
    label_list = [s['target'] for s in filtered]

    batch = {
        'protac': collator(protac_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'target_protein': collator(target_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'e3': collator(e3_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'target': torch.stack(label_list) if isinstance(label_list[0], torch.Tensor) else torch.tensor(label_list),
    }

    return batch

def double_input_collator(samples, max_node=512, multi_hop_max_dist=20, spatial_pos_max=20):
    filtered = []
    for s in samples:
        try:
            graph_keys = [key for key in s.keys() if key != 'target']
            if all(g is not None and g.x.size(0) <= max_node for g in [s[key] for key in graph_keys]):
                filtered.append(s)
            else:
                print(f"[collater] Sample skipped due to max_node filter", flush=True)
        except Exception as e:
            print(f"[collater] Error filtering sample: {e}", flush=True)

    if len(filtered) == 0:
        print("[collater] WARNING: No valid samples in batch after filtering. Returning None", flush=True)
        return None  # or return {} if Fairseq can handle it

    molecule_list = [s['molecule'] for s in filtered]
    target_list = [s['target_protein'] for s in filtered]
    label_list = [s['target'] for s in filtered]

    batch = {
        'molecule': collator(molecule_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'target_protein': collator(target_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'target': torch.stack(label_list) if isinstance(label_list[0], torch.Tensor) else torch.tensor(label_list),
    }

    return batch

def one_input_collator(samples, max_node=512, multi_hop_max_dist=20, spatial_pos_max=20):
    filtered = []
    for s in samples:
        try:
            graph_keys = [key for key in s.keys() if key != 'target']
            if all(g is not None and g.x.size(0) <= max_node for g in [s[key] for key in graph_keys]):
                filtered.append(s)
            else:
                print(f"[collater] Sample skipped due to max_node filter", flush=True)
        except Exception as e:
            print(f"[collater] Error filtering sample: {e}", flush=True)

    if len(filtered) == 0:
        print("[collater] WARNING: No valid samples in batch after filtering. Returning None", flush=True)
        return None  # or return {} if Fairseq can handle it

    molecule_list = [s['molecule'] for s in filtered]
    label_list = [s['target'] for s in filtered]

    batch = {
        'molecule': collator(molecule_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'target': torch.stack(label_list) if isinstance(label_list[0], torch.Tensor) else torch.tensor(label_list),
    }

    return batch

def five_input_collator(samples, max_node=512, multi_hop_max_dist=20, spatial_pos_max=20):

    heavy_chain_list = [s['heavy_chain'] for s in samples]
    light_chain_list = [s['light_chain'] for s in samples]
    antigen_list = [s['antigen'].x for s in samples]
    payload_list = [s['payload'] for s in samples]
    linker_list = [s['linker'] for s in samples]
    label_list = [s['target'] for s in samples]

    batch = {
        'heavy_chain': collator(heavy_chain_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'light_chain': collator(light_chain_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'antigen': torch.stack(antigen_list) if isinstance(antigen_list[0], torch.Tensor) else torch.tensor(antigen_list),
        'payload': collator(payload_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'linker': collator(linker_list, max_node, multi_hop_max_dist, spatial_pos_max),
        'target': torch.stack(label_list) if isinstance(label_list[0], torch.Tensor) else torch.tensor(label_list),
    }

    return batch