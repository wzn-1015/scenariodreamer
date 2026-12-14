"""Statistical input interventions for the previously mean-trained decoder."""

import json
from pathlib import Path

import torch

from experiments.road_prior_vector.model import build_decoder as original_decoder

HERE = Path(__file__).resolve().parent


def build_decoder(base, arm):
    if arm not in ('inactive_mask', 'variance_calibration'):
        raise ValueError(arm)
    parameters = json.loads((HERE / 'preprocessing_protocol.json').read_text())
    mean = torch.tensor(parameters['agent_mean'])
    scale = torch.tensor(parameters['scales'][arm])
    decoder = original_decoder(base, 'control')
    def preprocess(module, inputs):
        agents, *others = inputs
        corrected = mean.to(agents) + scale.to(agents) * (agents - mean.to(agents))
        return (corrected, *others)
    decoder.register_forward_pre_hook(preprocess)
    return decoder
