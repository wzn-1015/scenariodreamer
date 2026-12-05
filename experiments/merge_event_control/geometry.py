"""Map matching and independent passage measurements for a fixed merge gate."""

from dataclasses import dataclass

import networkx as nx
import numpy as np


GATE_OFFSET = 5.0
CORRIDOR = 2.0


class Path:
    def __init__(self, before, after, *, gate_station=None):
        points = np.concatenate([*before, *after])[:, :2]
        start = points[:-1]
        delta = np.diff(points, axis=0)
        length = np.linalg.norm(delta, axis=1)
        s = np.r_[0.0, np.cumsum(length)]
        boundary = sum(map(len, before))
        origin = (s[boundary] if gate_station is None else gate_station) + GATE_OFFSET
        keep = length > 1e-7
        self.start = start[keep]
        self.length = length[keep]
        self.tangent = delta[keep] / self.length[:, None]
        self.s_start = s[:-1][keep] - origin
        self.s_end = s[-1] - origin
        if self.s_end < 3 or not len(self.length):
            raise ValueError("Merge gate lacks downstream support")

    def project(self, states):
        states = np.atleast_2d(states)
        dx = states[:, None, :2] - self.start
        along = np.clip(np.einsum("npi,pi->np", dx, self.tangent), 0, self.length)
        dist = np.linalg.norm(dx - along[..., None] * self.tangent, axis=-1)
        heading = np.column_stack((np.cos(states[:, 4]), np.sin(states[:, 4])))
        cosine = heading @ self.tangent.T
        cost = dist + 2.5 * (1.0 - cosine)
        index = cost.argmin(axis=1)
        rows = np.arange(len(states))
        return self.s_start[index] + along[rows, index], dist[rows, index], cosine[rows, index]

    def position(self, station):
        index = np.clip(np.searchsorted(self.s_start, station, side="right") - 1, 0, len(self.length) - 1)
        along = np.clip(station - self.s_start[index], 0, self.length[index])
        return self.start[index] + along[..., None] * self.tangent[index]


@dataclass
class Merge:
    actor: int
    nearest: int
    node: int
    ego_path: Path
    actor_path: Path
    actor_nodes: tuple
    ego_nodes: tuple


def make_merge(data, case):
    spec, = case["candidate_vehicles"]
    actor = spec["actor_index"]
    if "crossing_paths" in data:
        paths = [Path([], [item["points"]], gate_station=item["station"])
                 for item in data["crossing_paths"]]
        return Merge(actor, case["nearest_moving_vehicle"], spec["merge_node"], paths[0], paths[1],
                     tuple(data["crossing_paths"][1]["lanes"]), tuple(data["crossing_paths"][0]["lanes"]))
    node = spec["merge_node"]
    route = list(map(int, data["route_lane_indices"]))
    lanes = data["lanes"]
    index = route.index(node)
    before = route[:index]
    after = route[index:] if "source_ego_index" in case else route[index:index + 3]
    graph = data["lane_graph"]
    actor_before = nx.shortest_path(graph, spec["actor_lane"], node)[:-1]
    ego_path = Path(lanes[before], lanes[after])
    actor_path = Path(lanes[actor_before], lanes[after])
    return Merge(actor, case["nearest_moving_vehicle"], node, ego_path, actor_path,
                 tuple(actor_before + after), tuple(before + after))


def passage(path, states, visible, dt):
    station, offset, heading = path.project(states)
    matches = visible & (offset <= CORRIDOR) & (heading >= 0.68)
    approach = matches & (station <= -0.5)
    downstream = matches & (station >= 0.25)
    consecutive = np.flatnonzero(downstream[:-1] & downstream[1:])
    for i in consecutive:
        approach_steps = np.flatnonzero(approach[:i])
        if not len(approach_steps):
            continue
        previous = int(approach_steps[-1])
        # Reject disappearance, a large skip over the gate, and backward crossings.
        jumps = np.linalg.norm(np.diff(states[previous:i + 1, :2], axis=0), axis=1)
        if not matches[previous:i + 1].all() or np.any(jumps > 4):
            continue
        local = station[previous:i + 1]
        crossed = np.flatnonzero((local[:-1] < 0) & (local[1:] >= 0))
        if not len(crossed):
            continue
        j = previous + int(crossed[-1])
        time = (j - station[j] / (station[j + 1] - station[j])) * dt
        cleared = bool(np.any(matches[i:] & (station[i:] >= 3.0)))
        return float(time), cleared
    return None, False


def verify():
    line = Path([np.array([[-10.0, 0.0], [0.0, 0.0]])],
                [np.array([[0.0, 0.0], [20.0, 0.0]])])
    states = np.zeros((12, 8))
    states[:, 0] = np.arange(12)
    visible = np.ones(len(states), dtype=bool)
    assert passage(line, states, visible, 0.1) == (0.5, True)
    assert passage(line, states[::-1], visible, 0.1) == (None, False)
    visible[4:8] = False
    assert passage(line, states, visible, 0.1) == (None, False)
    states[:, 1] = 3
    assert passage(line, states, np.ones(len(states), bool), 0.1) == (None, False)
