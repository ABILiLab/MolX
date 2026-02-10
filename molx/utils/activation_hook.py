# utils/activation_hook.py
import torch

class ActivationSaver:
    """Forward hook to save activations from a given module."""
    def __init__(self):
        self.activations = []

    def __call__(self, module, input, output):
        # output from GraphormerGraphEncoder: (inner_states, graph_rep)
        inner_states, graph_rep, _ = output
        # inner_states is list: each element [T, B, D]
        last_layer = inner_states[-1]  # shape [T, B, D]
        self.activations.append(last_layer.detach().cpu())

