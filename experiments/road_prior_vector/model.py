"""Reuse post-L2L lane vectors for a scalar road gate on each vehicle."""

import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


class RoadGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, lanes, agents, lane_to_agent):
        lane_index = lane_to_agent[0]
        agent_index = lane_to_agent[1] - len(lanes)
        lane_keys = F.normalize(lanes, dim=-1)
        agent_queries = F.normalize(agents, dim=-1)
        similarity = (lane_keys[lane_index] * agent_queries[agent_index]).sum(dim=-1)
        weights = softmax(similarity, agent_index, num_nodes=len(agents))
        road = agents.new_zeros(agents.shape).index_add_(0, agent_index, lanes[lane_index] * weights[:, None])
        has_road = torch.zeros(len(agents), dtype=torch.bool, device=agents.device)
        has_road.index_fill_(0, agent_index, True)
        gate = torch.sigmoid(self.score(road)) * has_road[:, None]
        return road, gate, has_road[:, None]


class VectorFAB(nn.Module):
    def __init__(self, block, mode):
        super().__init__()
        for name in ('l2l_transformer_layer', 'downsample_lane_emb', 'l2a_transformer_layer',
                     'a2a_transformer_layer', 'update_edge_embeddings'):
            setattr(self, name, getattr(block, name))
        if mode not in ('replace', 'vehicle_residual_replace', 'retain'):
            raise ValueError(mode)
        self.mode = mode
        self.road_gate = RoadGate(block.agent_hidden_dim)
        if mode == 'retain':
            self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, agent_embeddings, lane_embeddings, lane_conn_embeddings,
                edge_emb, a2a_edge_index, l2l_edge_index, l2a_edge_index):
        lanes = self.l2l_transformer_layer(lane_embeddings, lane_conn_embeddings, l2l_edge_index)
        projected_lanes = self.downsample_lane_emb(lanes)
        road, gate, has_road = self.road_gate(projected_lanes, agent_embeddings, l2a_edge_index)
        if self.mode == 'replace':
            vehicles = torch.where(has_road, road + gate * agent_embeddings, agent_embeddings)
        elif self.mode == 'vehicle_residual_replace':
            vehicles = agent_embeddings + gate * agent_embeddings
        else:
            combined = torch.cat((projected_lanes, agent_embeddings), dim=0)
            vehicles = self.l2a_transformer_layer(combined, None, l2a_edge_index)[len(lanes):]
            vehicles = vehicles + self.gamma * gate * vehicles
        agents = self.a2a_transformer_layer(vehicles, None, a2a_edge_index)
        connections = self.update_edge_embeddings(projected_lanes, l2l_edge_index, lane_conn_embeddings)
        return agents, lanes, connections


def build_decoder(base, mode):
    decoder = copy.deepcopy(base).eval().requires_grad_(False)
    if mode in ('replace', 'vehicle_residual_replace', 'retain'):
        decoder.decoder_transformer_blocks = nn.ModuleList(
            VectorFAB(block, mode) for block in decoder.decoder_transformer_blocks
        )
    elif mode not in ('official', 'control'):
        raise ValueError(mode)
    return decoder


def training_parameters(decoder):
    backbone = []
    new = []
    decoder.requires_grad_(False)
    for block in decoder.decoder_transformer_blocks:
        block.a2a_transformer_layer.requires_grad_(True)
        backbone.extend(block.a2a_transformer_layer.parameters())
        if isinstance(block, VectorFAB):
            block.road_gate.requires_grad_(True)
            new.extend(block.road_gate.parameters())
            if block.mode == 'retain':
                block.gamma.requires_grad_(True)
                new.append(block.gamma)
    for head in (decoder.pred_agent_states, decoder.pred_agent_types):
        head.requires_grad_(True)
        backbone.extend(head.parameters())
    return backbone, new
