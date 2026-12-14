"""Geometry-conditioned channel residuals using the existing lane features."""

import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


def association(states, lanes, edges):
    lane_ids, agent_ids = edges
    agent_ids = agent_ids - len(lanes)
    points = states[agent_ids, :2].detach()
    segments = lanes[lane_ids].detach()
    start = segments[:, :-1]
    delta = segments[:, 1:] - start
    fraction = ((points[:, None] - start) * delta).sum(-1)
    fraction = (fraction / delta.square().sum(-1).clamp_min(1e-10)).clamp(0, 1)
    offset = start + fraction[..., None] * delta - points[:, None]
    distances = offset.square().sum(-1)
    nearest = distances.argmin(-1)
    indices = torch.arange(len(nearest), device=nearest.device)
    relative = offset[indices, nearest] * 32
    tangent = F.normalize(delta[indices, nearest], dim=-1)
    heading = F.normalize(states[agent_ids, 3:5].detach(), dim=-1)
    alignment = (heading * tangent).sum(-1)
    distance = relative.norm(dim=-1)
    features = torch.cat((relative / 8, distance[:, None] / 8, alignment[:, None]), dim=-1)
    logits = -(distance / 3).square() / 2 + 2 * alignment
    weights = softmax(logits, agent_ids, num_nodes=len(states))
    return lane_ids, agent_ids, features, weights


class GeometryBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        for name in ('l2l_transformer_layer', 'downsample_lane_emb', 'l2a_transformer_layer',
                     'a2a_transformer_layer', 'update_edge_embeddings'):
            setattr(self, name, getattr(block, name))
        width = block.agent_hidden_dim
        self.gate = nn.Sequential(nn.Linear(2 * width + 4, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.Sigmoid())
        self.value = nn.Sequential(nn.Linear(2 * width + 4, width), nn.SiLU())
        self.output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.output.weight)
        self.geometry = None

    def forward(self, agents, lanes, connections, edge_emb, a2a, l2l, l2a):
        lanes = self.l2l_transformer_layer(lanes, connections, l2l)
        projected = self.downsample_lane_emb(lanes)
        combined = torch.cat((projected, agents), dim=0)
        vehicles = self.l2a_transformer_layer(combined, None, l2a)[len(lanes):]
        lane_ids, agent_ids, geometry, weights = self.geometry
        road = vehicles.new_zeros(vehicles.shape).index_add_(
            0, agent_ids, projected[lane_ids] * weights[:, None])
        relative = vehicles.new_zeros((len(vehicles), 4)).index_add_(
            0, agent_ids, geometry * weights[:, None])
        inputs = torch.cat((vehicles, road, relative), dim=-1)
        vehicles = vehicles + self.output(self.gate(inputs) * self.value(inputs))
        agents = self.a2a_transformer_layer(vehicles, None, a2a)
        connections = self.update_edge_embeddings(projected, l2l, connections)
        return agents, lanes, connections


class GeometryDecoder(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.reference = copy.deepcopy(base).eval().requires_grad_(False)
        self.core = copy.deepcopy(base).eval().requires_grad_(False)
        self.core.decoder_transformer_blocks = nn.ModuleList(
            GeometryBlock(block) for block in self.core.decoder_transformer_blocks)

    @property
    def decoder_transformer_blocks(self):
        return self.core.decoder_transformer_blocks

    def forward(self, a, l, a2a, l2l, l2a):
        self.reference.eval()
        with torch.no_grad():
            original = self.reference(a, l, a2a, l2l, l2a)
            geometry = association(original[0], original[3], l2a)
        for block in self.decoder_transformer_blocks:
            block.geometry = geometry
        return self.core(a, l, a2a, l2l, l2a)


def build_decoder(base, mode):
    if mode == 'control':
        return copy.deepcopy(base).eval().requires_grad_(False)
    if mode not in ('geometry', 'geometry_loss'):
        raise ValueError(mode)
    return GeometryDecoder(base)


def training_parameters(decoder):
    decoder.requires_grad_(False)
    core = decoder.core if isinstance(decoder, GeometryDecoder) else decoder
    backbone, added = [], []
    for block in core.decoder_transformer_blocks:
        block.a2a_transformer_layer.requires_grad_(True)
        backbone.extend(block.a2a_transformer_layer.parameters())
        if isinstance(block, GeometryBlock):
            for module in (block.gate, block.value, block.output):
                module.requires_grad_(True)
                added.extend(module.parameters())
    for head in (core.pred_agent_states, core.pred_agent_types):
        head.requires_grad_(True)
        backbone.extend(head.parameters())
    return backbone, added


def road_loss(predicted, batch):
    """Match each GT vehicle's local lane relation, preserving lateral offset."""
    losses = []
    for scene in range(batch.num_graphs):
        mask = (batch['agent'].batch == scene) & (batch['agent'].type.argmax(-1) == 0)
        target = batch['agent'].x[mask].float()
        if not len(target):
            continue
        pred = predicted[mask]
        lanes = batch['lane'].x[batch['lane'].batch == scene].float()
        start = lanes[:, :-1].reshape(-1, 2)
        delta = (lanes[:, 1:] - lanes[:, :-1]).reshape(-1, 2)
        if not len(start):
            continue
        relative = target[:, None, :2] - start[None]
        fraction = ((relative * delta).sum(-1) / delta.square().sum(-1).clamp_min(1e-10)).clamp(0, 1)
        closest = start[None] + fraction[..., None] * delta
        distance = (target[:, None, :2] - closest).norm(dim=-1)
        tangent = F.normalize(delta, dim=-1)
        heading = F.normalize(target[:, 3:5], dim=-1)
        alignment = heading @ tangent.T
        chosen = (distance * 32 + 2 * (1 - alignment)).argmin(-1)
        row = torch.arange(len(target), device=pred.device)
        t = tangent[chosen]
        normal = torch.stack((-t[:, 1], t[:, 0]), dim=-1)
        gt_offset = ((target[:, :2] - closest[row, chosen]) * normal).sum(-1)
        pred_offset = ((pred[:, :2] - closest[row, chosen]) * normal).sum(-1)
        confidence = ((distance[row, chosen] * 32 < 3) & (alignment[row, chosen] > .5)).float()
        lateral = F.smooth_l1_loss(pred_offset * 32, gt_offset * 32, reduction='none') / 32
        angular = 1 - (F.normalize(pred[:, 3:5], dim=-1) * heading).sum(-1)
        losses.append(((lateral + .01 * angular) * confidence).sum() / confidence.sum().clamp_min(1))
    return torch.stack(losses).mean() if losses else predicted.sum() * 0
