"""Pre-pilot audit: compare exported successor edges with a geometry-only graph.

This is an information-overlap diagnostic, not a collision-generation result.
The thresholds are explicit parameters and must be frozen using a development
split before interpreting any test-set outcome.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


def end_tangent(polyline: np.ndarray, at_end: bool) -> np.ndarray:
    points = polyline[:, :2]
    delta = points[-1] - points[-2] if at_end else points[1] - points[0]
    norm = np.linalg.norm(delta)
    return delta / norm if norm > 1e-8 else np.zeros(2)


def reconstruct_edges(lanes: np.ndarray, max_gap: float, min_cos: float) -> set[tuple[int, int]]:
    starts, ends = lanes[:, 0, :2], lanes[:, -1, :2]
    start_dirs = np.stack([end_tangent(lane, False) for lane in lanes])
    end_dirs = np.stack([end_tangent(lane, True) for lane in lanes])
    edges: set[tuple[int, int]] = set()
    for i, end in enumerate(ends):
        distances = np.linalg.norm(starts - end[None], axis=1)
        for j in np.flatnonzero(distances <= max_gap):
            if i != j and float(end_dirs[i] @ start_dirs[j]) >= min_cos:
                edges.add((i, int(j)))
    return edges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-gap', type=float, default=4.0)
    parser.add_argument('--min-heading-deg', type=float, default=45.0)
    args = parser.parse_args()
    min_cos = float(np.cos(np.deg2rad(args.min_heading_deg)))
    files = sorted(args.data.glob('*.pkl'))
    scenes = []
    for path in files:
        with path.open('rb') as f:
            scene = pickle.load(f)
        graph = scene['lane_graph']
        n = len(scene['lanes'])
        exported = {(int(a), int(b)) for a, b in graph.edges() if a < n and b < n}
        scenes.append((path.stem, scene['lanes'], exported))
    ranked = sorted(scenes, key=lambda x: hashlib.sha256(('road-risk-v1:' + x[0]).encode()).hexdigest())
    dev, test = ranked[:8], ranked[8:32]

    def score(split, gap, heading_deg):
        tp = fp = fn = 0
        for _, lanes, exported in split:
            geometric = reconstruct_edges(lanes, gap, float(np.cos(np.deg2rad(heading_deg))))
            tp += len(exported & geometric)
            fp += len(geometric - exported)
            fn += len(exported - geometric)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {'precision': precision, 'recall': recall, 'f1': f1,
                'tp': tp, 'fp': fp, 'fn': fn, 'n_scenes': len(split)}

    grid = [(gap, angle) for gap in (2., 3., 4., 5., 6.) for angle in (20., 30., 45., 60.)]
    tuned = [(score(dev, gap, angle)['f1'], gap, angle) for gap, angle in grid]
    _, selected_gap, selected_angle = max(tuned, key=lambda x: (x[0], -x[1], x[2]))
    rows = []
    for name, lanes, exported in scenes:
        geometric = reconstruct_edges(lanes, args.max_gap, min_cos)
        tp = len(exported & geometric)
        rows.append({'scene': name, 'lanes': len(lanes), 'exported_edges': len(exported),
                     'geometry_edges': len(geometric), 'intersection': tp,
                     'geometry_precision_vs_exported': tp / len(geometric) if geometric else None,
                     'exported_recall_from_geometry': tp / len(exported) if exported else None,
                     'edge_disagreement': len(exported ^ geometric)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        'purpose': 'exploratory representation overlap diagnostic; not generation or collision evidence',
        'num_scenes': len(rows), 'max_gap_m': args.max_gap,
        'min_heading_difference_deg': args.min_heading_deg,
        'per_scene': rows,
    }
    for field in ('geometry_precision_vs_exported', 'exported_recall_from_geometry'):
        values = [r[field] for r in rows if r[field] is not None]
        summary[field + '_mean_scene'] = float(np.mean(values)) if values else None
    summary['split_protocol'] = {'status': 'exploratory only; earlier all-scene summary at the default threshold used these data',
                                 'hash_salt': 'road-risk-v1:', 'development_scenes': [x[0] for x in dev],
                                 'locked_test_scenes': [x[0] for x in test],
                                 'unused_scenes': len(scenes) - len(dev) - len(test)}
    summary['development_selected'] = {'max_gap_m': selected_gap, 'min_heading_difference_deg': selected_angle,
                                       **score(dev, selected_gap, selected_angle)}
    summary['exploratory_holdout'] = score(test, selected_gap, selected_angle)
    args.out.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_scene'}, indent=2))


if __name__ == '__main__':
    main()
