"""Module construction and checkpoint utilities."""
from types import SimpleNamespace
from dataclasses import asdict
from inspect import signature
import torch
from torch import nn
from lib.train.dataset import DOMAINS
from lib.models.spectral import RMSA, SPSFPostAdapter
from lib.test.rmb import RMBOptions


def adapter_options():
    return {name: param.default for name, param in signature(RMSA).parameters.items()}


def fusion_args(config=None):
    config = config or {}
    return SimpleNamespace(**{**adapter_options(), **config.get('model', {})},
                           **{**asdict(RMBOptions()), **config.get('rmb', {})})


def build_adapters(config=None, device='cpu'):
    options = (config or {}).get('model', {})
    return RMSA(**options).to(device), nn.ModuleDict({d: SPSFPostAdapter(256) for d in DOMAINS}).to(device)


def load_adapter_weights(checkpoint, prompter, post_adapters):
    for key, module in (('prompter', prompter), ('post_adapters', post_adapters)):
        module.load_state_dict(checkpoint[key], strict=True)


def load_checkpoint(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)
