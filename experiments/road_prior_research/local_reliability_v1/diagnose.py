"""Static paired real-cache corruption diagnostic. Run from the repository root."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
PROTOCOL = HERE / "CORRUPTION_PROTOCOL.json"
DOMAINS = ("lane", "link", "vehicle")
ARMS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")
ABLATIONS = {
    "lane_without_endpoint": (0, (2, 3, 4, 5, 6)),
    "link_without_endpoint": (1, (2, 3, 4, 5, 6)),
    "vehicle_without_alignment": (2, (2, 3, 4, 5, 6, 7)),
    "vehicle_without_neighbors": (2, (0, 1, 2, 6, 7)),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def wrap(v):
    return (v + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Scene:
    lane: np.ndarray
    succ: np.ndarray
    car: np.ndarray


def load(name, split):
    folder = "test" if split == "test" else "train"
    with (ROOT / "scenario_dreamer_ae_preprocess_waymo" / folder / name).open("rb") as stream:
        data = pickle.load(stream)
    lanes = np.asarray(data["road_points"], dtype=float)
    edges = np.asarray(data["edge_index_lane_to_lane"])
    category = data["road_connection_types"].argmax(-1)
    succ = np.zeros((len(lanes), len(lanes)), dtype=bool)
    # The edge type describes the message sender relative to the receiver.
    # An incoming "pred" edge is forward in driving order.
    succ[edges[0], edges[1]] = category == 1
    cars = np.asarray(data["agent_states"], dtype=float)[data["agent_types"].argmax(-1) == 0]
    assert np.isfinite(lanes).all() and np.isfinite(cars).all()
    assert (cars[:, 5:7] > 0).all()
    return Scene(lanes, succ, cars), data


def perturb(clean, level, rng):
    scene = Scene(*(x.copy() for x in (clean.lane, clean.succ, clean.car)))
    labels = [np.zeros(len(scene.lane), dtype=bool), np.zeros_like(scene.succ),
              np.zeros(len(scene.car), dtype=bool)]
    types = [np.full(len(scene.lane), "", dtype="U16"), np.full(scene.succ.shape, "", dtype="U16"),
             np.full(len(scene.car), "", dtype="U16")]
    edits = []
    if not level["lane_shift_m"]:
        return scene, labels, types, edits
    lane = scene.lane
    for i, kind in zip(rng.permutation(len(lane)), ("lane_shift", "lane_jitter")):
        direction = unit(lane[i, -1] - lane[i, 0])
        if not direction.any():
            continue
        normal = np.array([-direction[1], direction[0]])
        amount = level[kind + "_m"] * rng.choice([-1, 1])
        if kind == "lane_shift":
            shift = np.broadcast_to(amount * normal, lane[i].shape)
        else:
            t = np.linspace(0., 1., lane.shape[1])
            envelope = np.sin(np.pi * t) ** 2
            shift = amount * envelope[:, None] * normal
        lane[i] += shift
        labels[0][i], types[0][i] = True, kind
        edits.append({"kind": kind, "index": int(i), "signed_m": float(amount), "delta_xy": shift.tolist()})
    links = np.argwhere(scene.succ)
    if len(links):
        a, b = links[rng.integers(len(links))]
        scene.succ[a, b] = False
        labels[1][a, b], types[1][a, b] = True, "delete_successor"
        edits.append({"kind": "delete_successor", "src": int(a), "dst": int(b)})
    chosen = set()
    for kind in rng.permutation(["speed", "yaw", "position"]):
        candidates = np.array([i for i, row in enumerate(scene.car)
                               if i not in chosen and (kind != "speed" or row[2] >= level["speed_mps"])], dtype=int)
        if not len(candidates):
            continue
        i, sign = int(rng.choice(candidates)), int(rng.choice([-1, 1]))
        chosen.add(i)
        car = scene.car[i]
        angle = np.arctan2(car[4], car[3])
        edit = {"kind": str(kind), "index": i}
        if kind == "speed":
            edit["signed_mps"] = sign * level["speed_mps"]
            car[2] += edit["signed_mps"]
        elif kind == "yaw":
            edit["signed_deg"] = sign * level["yaw_deg"]
            changed = angle + np.deg2rad(edit["signed_deg"])
            car[3:5] = np.cos(changed), np.sin(changed)
        else:
            move = sign * level["position_m"] * np.array([-np.sin(angle), np.cos(angle)])
            car[:2] += move
            edit["delta_xy"] = move.tolist()
        labels[2][i], types[2][i] = True, kind
        edits.append(edit)
    return scene, labels, types, edits


def extract(scene):
    lane, succ, car = scene.lane, scene.succ, scene.car
    src, dst = np.where(~np.eye(len(lane), dtype=bool))
    dp = lane[None, :, 0] - lane[:, None, -1]
    first, last = unit(lane[:, 1] - lane[:, 0]), unit(lane[:, -1] - lane[:, -2])
    gap = np.linalg.norm(dp, axis=-1)
    angle = np.einsum("ni,mi->nm", last, first)
    straight = np.linalg.norm(lane[:, -1] - lane[:, 0], axis=1)
    curvature = np.linalg.norm(np.diff(unit(np.diff(lane, axis=1)), axis=1), axis=-1)
    chord_steps = np.linalg.norm(np.diff(lane, axis=1), axis=-1)
    turns = curvature.max(1)
    linked = succ | succ.T
    endpoint_error = np.maximum(np.where(succ, gap, 0).max(1), np.where(succ, gap, 0).max(0))
    angular_error = np.maximum(np.where(succ, 1 - angle, 0).max(1), np.where(succ, 1 - angle, 0).max(0))
    lane_x = np.column_stack((endpoint_error, angular_error, linked.sum(1), turns, curvature.mean(1),
                              chord_steps.std(1), straight))
    link_x = np.column_stack((np.minimum(gap[src, dst], 20), angle[src, dst], succ[src, dst],
                              succ.sum(1)[src], succ.sum(0)[dst], turns[src], turns[dst]))
    proposal_lane = lane.copy()
    for i in range(len(lane)):
        adjustments = np.concatenate((dp[i, succ[i]], -dp[succ[:, i], i]), axis=0)
        if len(adjustments):
            offset = np.median(adjustments, axis=0)
            proposal_lane[i] += offset * min(1., 0.6 / max(np.linalg.norm(offset), 1e-8))
    proposal_lane[:, 1:-1] += .35 * ((lane[:, :-2] + lane[:, 2:]) / 2 - lane[:, 1:-1])
    proposal_link = (~succ[src, dst]) & (gap[src, dst] < 1.0) & (angle[src, dst] > .9)

    start = lane[:, :-1].reshape(-1, 2)
    vec = np.diff(lane, axis=1).reshape(-1, 2)
    disp = car[:, None, :2] - start
    s = np.clip(np.einsum("nmi,mi->nm", disp, vec) / np.maximum((vec * vec).sum(-1), 1e-8), 0, 1)
    displ = disp - s[..., None] * vec
    distances = np.linalg.norm(displ, axis=-1)
    near = distances.argmin(axis=1)
    i = np.arange(len(car))
    pos = car[:, :2]
    yaw = np.arctan2(car[:, 4], car[:, 3])
    speed = car[:, 2]
    direction = unit(vec[near])
    delta = wrap(yaw - np.arctan2(direction[:, 1], direction[:, 0]))
    undirected = np.where(np.abs(delta) > np.pi / 2, wrap(delta + np.pi), delta)
    pd = np.linalg.norm(pos[:, None] - pos, axis=-1)
    same = near[:, None] // (lane.shape[1] - 1) == near[None, :] // (lane.shape[1] - 1)
    similar = same & (pd < 22) & (~np.eye(len(car), dtype=bool)) & (np.abs(wrap(yaw[:, None] - yaw)) < np.pi / 4)
    same_speed = np.array([np.median(speed[available]) if available.any() else speed[j]
                           for j, available in enumerate(similar)])
    nearest = np.where(np.eye(len(car), dtype=bool), np.inf, pd)
    nearest_dist = np.minimum(nearest.min(1, initial=np.inf), 30)
    agent_x = np.column_stack((distances[i, near], np.abs(undirected), speed, np.abs(speed - same_speed),
                               similar.sum(1), nearest_dist, car[:, 5], car[:, 6]))
    proposal_car = car.copy()
    correction = displ[i, near]
    proposal_car[:, :2] -= correction * np.minimum(1, .45 / np.maximum(np.linalg.norm(correction, axis=1), 1e-8))[:, None]
    proposal_car[:, 2] += np.clip(same_speed - speed, -1.2, 1.2)
    new_yaw = yaw - np.clip(undirected, -.16, .16)
    proposal_car[:, 3:5] = np.column_stack((np.cos(new_yaw), np.sin(new_yaw)))
    ab = scene.succ[src, dst]
    return [lane_x, link_x, agent_x], (proposal_lane, proposal_link, proposal_car), (src, dst, ab), (pd, same)


def pool(x):
    if not len(x):
        return np.zeros(x.shape[1] * 2)
    return np.r_[x.mean(0), x.max(0)]


def fit(x, y):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-9] = 1.
    z = np.column_stack((np.ones(len(x)), np.clip((x - mean) / scale, -6, 6)))

    def objective(w):
        logits = z @ w
        reg = .002 * w[1:]
        value = np.mean(np.logaddexp(0, logits) - y * logits) + .5 * (reg @ w[1:])
        grad = z.T @ (expit(logits) - y) / len(y)
        grad[1:] += reg
        return value, grad

    optim = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    assert optim.success, optim.message
    return optim.x, mean, scale


def predict(model, x):
    w, mu, sigma = model
    return expit(w[0] + np.clip((x - mu) / sigma, -6, 6) @ w[1:])


def auc_ap(y, p):
    pos = int(y.sum())
    if not pos or pos == len(y):
        return None, None
    order = np.argsort(-p, kind="stable")
    cut = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = np.cumsum(y[order])[cut]
    fp = cut + 1 - tp
    recall = np.r_[0., tp / pos]
    fpr = np.r_[0., fp / (len(y) - pos)]
    return float(np.trapz(recall, fpr)), float(np.dot(np.diff(recall), tp / (tp + fp)))


def identity(y, p):
    if not len(y):
        return None
    auc, ap = auc_ap(y, p)
    bins = np.minimum((10 * p).astype(int), 9)
    calibration = np.bincount(bins, weights=p - y, minlength=10)
    return dict(auroc=auc, auprc=ap, brier=float(np.mean((p - y) ** 2)),
                ece=float(np.abs(calibration).sum() / len(y)), n=len(y), positives=int(y.sum()))


def mean_or_none(x):
    return float(np.mean(x)) if len(x) else None


def recovery(clean, scene, proposal, pairs, scores, labels):
    lane_proposal, link_proposal, car_proposal = proposal
    src, dst, links = pairs
    a, b, c = scores
    lane = scene.lane + a[:, None, None] * (lane_proposal - scene.lane)
    link = links | (link_proposal & (b >= .5))
    car = scene.car + c[:, None] * (car_proposal - scene.car)
    dxy = np.linalg.norm(lane - clean.lane, axis=-1).mean(1)
    xy = np.linalg.norm(car[:, :2] - clean.car[:, :2], axis=-1)
    speed = np.abs(car[:, 2] - clean.car[:, 2])
    yaw = np.abs(wrap(np.arctan2(car[:, 4], car[:, 3]) - np.arctan2(clean.car[:, 4], clean.car[:, 3])))
    target = clean.succ[src, dst]
    tp = (link & target).sum()
    topology = 2 * tp / max(1, int(link.sum() + target.sum())) if (link | target).any() else 1.
    v = car[:, 2, None] * unit(car[:, 3:5])
    v0 = clean.car[:, 2, None] * unit(clean.car[:, 3:5])
    dr = np.linalg.norm((v - v0)[:, None] - (v - v0)[None], axis=-1)
    d = np.linalg.norm(clean.car[:, None, :2] - clean.car[None, :, :2], axis=-1)
    above = np.triu((d < 20) & (d > .1), 1)
    return {"geometry_m": mean_or_none(dxy), "geometry_affected_m": mean_or_none(dxy[labels[0]]),
            "topology_f1": float(topology), "topology_false_links": int((link & ~target).sum()),
            "topology_deleted_recall": mean_or_none(link[labels[1]]),
            "position_m": mean_or_none(xy), "position_affected_m": mean_or_none(xy[labels[2]]),
            "speed_mps": mean_or_none(speed), "speed_affected_mps": mean_or_none(speed[labels[2]]),
            "yaw_deg": mean_or_none(np.rad2deg(yaw)), "yaw_affected_deg": mean_or_none(np.rad2deg(yaw[labels[2]])),
            "relative_velocity_mps": mean_or_none(dr[above]),
            "relative_velocity_affected_mps": mean_or_none(dr[above & (labels[2][:, None] | labels[2][None, :])])}


def flatten_labels(labs, types, pairs):
    src, dst, _ = pairs
    return [labs[0], labs[1][src, dst], labs[2]], [types[0], types[1][src, dst], types[2]]


def record_seed(name, seed):
    return int.from_bytes(hashlib.sha256(f"{name}:{seed}".encode()).digest()[:8], "little")


def source_key(name):
    return name.rsplit("_", 2)[0]


def rows_for(name, split, protocol, clean_store, cache_fields):
    clean, raw = load(name, split)
    cache_fields[split].update(raw.keys())
    for tag, val in zip(("lane", "succ", "car"), (clean.lane, clean.succ, clean.car)):
        clean_store[f"{split}/{name}/{tag}"] = val
    rng = np.random.default_rng(record_seed(name, protocol["seed"]))
    for severity, config in protocol["levels"].items():
        noisy, labels, types, edits = perturb(clean, config, rng)
        features, proposal, pairs, geometry = extract(noisy)
        labels, types = flatten_labels(labels, types, pairs)
        yield clean, noisy, features, proposal, pairs, geometry, labels, types, severity, edits


def estimate(train, protocol, clean_store, cache_fields):
    xs = [[], [], []]
    ys = [[], [], []]
    gxs, gys = [], []
    counts = Counter()
    ledger = []
    for name in train:
        for row in rows_for(name, "train", protocol, clean_store, cache_fields):
            _, _, feats, _, _, _, labels, _, severity, edits = row
            counts.update(f"{severity}/{event['kind']}" for event in edits)
            ledger.append({"split": "train", "source": name, "severity": severity, "edits": edits})
            for i in range(3):
                xs[i].append(feats[i])
                ys[i].append(labels[i])
            gxs.append(np.concatenate([pool(x) for x in feats]))
            combined = np.concatenate(labels)
            struct = np.concatenate(labels[:2])
            gys.append([combined.mean(), struct.mean(), labels[2].mean() if len(labels[2]) else 0.])
    X, Y = np.asarray(gxs), np.asarray(gys)
    inputs, targets = [np.concatenate(x) for x in xs], [np.concatenate(y) for y in ys]
    ablations = {tag: fit(inputs[i][:, subset], targets[i]) for tag, (i, subset) in ABLATIONS.items()}
    return ([fit(x, y) for x, y in zip(inputs, targets)],
            [fit(X, Y[:, j]) for j in range(3)], ablations, counts, ledger)


def evaluate(names, split, protocol, models, global_models, ablations, clean_store, cache_fields):
    results, all_edits, kinds = [], [], []
    for name in names:
        for row in rows_for(name, split, protocol, clean_store, cache_fields):
            clean, scene, fx, proposal, pairs, geometry, y, types, level, edits = row
            px = np.concatenate([pool(x) for x in fx])[None]
            g = [float(predict(model, px)[0]) for model in global_models]
            local = [predict(model, x) for model, x in zip(models, fx)]
            rng = np.random.default_rng(record_seed(name + level, protocol["seed"]))
            zero = [np.zeros_like(a, dtype=float) for a in y]
            scores = [zero, zero, [np.full(len(a), g[0]) for a in y],
                      [np.full(len(a), g[1 if i < 2 else 2]) for i, a in enumerate(y)],
                      [rng.permutation(a) for a in local], local, [a.astype(float) for a in y]]
            pd, _ = geometry
            near = np.triu(pd < 20, 1)
            py = (y[2][:, None] | y[2][None, :])[near]
            rec = {"source": name, "severity": level, "methods": {}, "removed_feature_group": {
                tag: identity(y[i], predict(ablations[tag], fx[i][:, subset]))
                for tag, (i, subset) in ABLATIONS.items()}}
            for arm, p in zip(ARMS, scores):
                pp = np.maximum(p[2][:, None], p[2][None, :])[near]
                profiles = {domain: identity(observed, predicted)
                            for domain, observed, predicted in zip(DOMAINS, y, p)}
                profiles["near_pair"] = identity(py, pp)
                correct_input = clean if arm == "B0" else scene
                readout = recovery(clean, correct_input, proposal, pairs if arm != "B0" else (
                    pairs[0], pairs[1], clean.succ[pairs[0], pairs[1]]), p, y)
                rec["methods"][arm] = {"recognition": profiles if arm != "B0" else {}, "recovery": readout}
            for t, yt, pred in zip(types, y, local):
                for kind in np.unique(t[yt]):
                    mask = (t == kind) | ~yt
                    kinds.append({"source": name, "severity": level, "kind": kind,
                                  **identity(yt[mask], pred[mask])})
            results.append(rec)
            all_edits.append({"split": split, "source": name, "severity": level, "edits": edits})
    return results, all_edits, kinds


def collect(records, arm, category, metric, domain=None, level=None):
    grouped = {}
    for rec in records:
        if level is not None and rec["severity"] != level:
            continue
        section = rec["methods"][arm][category]
        if domain is not None:
            section = section.get(domain)
        value = section.get(metric) if section else None
        if value is not None:
            grouped.setdefault(rec["source"], []).append(value)
    return {key: float(np.mean(v)) for key, v in grouped.items()}


def describe(records, protocol):
    report = {}
    bootstrap = {}
    measurements = [("recognition", m, d) for m in ("auroc", "auprc", "brier", "ece")
                    for d in (*DOMAINS, "near_pair")]
    measurements += [("recovery", m, None) for m in records[0]["methods"]["B1"]["recovery"]]
    for group, key, domain in measurements:
        field = f"{domain}.{key}" if domain else key
        aggregate = {}
        for arm in ARMS:
            clean = collect(records, arm, group, key, domain, "clean")
            all_rows = collect(records, arm, group, key, domain)
            aggregate[arm] = all_rows
            measures = {level: mean_or_none(list(collect(records, arm, group, key, domain, level).values()))
                        for level in protocol["levels"]}
            report.setdefault(field, {})[arm] = dict(overall=mean_or_none(list(all_rows.values())),
                                                     scenes=len(all_rows), **measures)
        base = aggregate["B5"]
        for comparison in ("B1", "B2", "B3", "B4", "B6"):
            control = aggregate[comparison]
            common = sorted(base.keys() & control.keys())
            if not common:
                continue
            dx = np.array([base[name] - control[name] for name in common])
            rng = np.random.default_rng(26121232)
            boot = rng.choice(dx, size=(2000, len(dx)), replace=True).mean(1)
            bootstrap.setdefault(field, {})[f"B5-{comparison}"] = {
                "n": len(dx), "difference": float(dx.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()
            }
        if group == "recovery":
            clean_base = collect(records, "B5", group, key, domain, "clean")
            if clean_base:
                delta = np.array(list(clean_base.values())) - (1 if key == "topology_f1" else 0)
                rng = np.random.default_rng(26121232)
                boot = rng.choice(delta, size=(2000, len(delta)), replace=True).mean(1)
                bootstrap.setdefault(field, {})["B5-B1_clean"] = {
                    "n": len(delta), "difference": float(delta.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()
                }
    for tag, (i, _) in ABLATIONS.items():
        differences = {}
        for rec in records:
            base = rec["methods"]["B5"]["recognition"][DOMAINS[i]]
            remove = rec["removed_feature_group"][tag]
            if not base or not remove:
                continue
            differences.setdefault(rec["source"], []).append(remove["brier"] - base["brier"])
        vals = np.array([np.mean(v) for v in differences.values()])
        rng = np.random.default_rng(26121232)
        boot = rng.choice(vals, (2000, len(vals)), replace=True).mean(1)
        bootstrap.setdefault("feature_ablation_delta_brier", {})[tag] = {
            "n": len(vals), "difference": float(vals.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()
        }
    return report, bootstrap


def main():
    protocol = read(PROTOCOL)
    manifest = read((HERE / protocol["manifest"]).resolve())
    sealed_names = read(HERE.parent / "confirmation_protocol.json")["real_reference_names"]
    sealed = {source_key(name) for name in sealed_names}
    names = {split: [n for n in manifest[split] if source_key(n) not in sealed] for split in ("train", "val", "test")}
    removed = {split: len(manifest[split]) - len(group) for split, group in names.items()}
    names["train"] = names["train"][:protocol["train_first_n"]]
    groups = [{source_key(n) for n in group} for group in names.values()]
    assert all(len(g) == len(group) for g, group in zip(groups, names.values()))
    assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
    print("Fixed names", {k: len(v) for k, v in names.items()}, "sealed ordinal exclusions", removed, flush=True)
    clean_store, cache_fields = {}, {s: Counter() for s in names}
    models, global_models, ablations, train_events, edit_log = estimate(
        names["train"], protocol, clean_store, cache_fields)
    print("Fitted three local estimators and three scalar comparators", flush=True)
    rows, kind_rows, intervals, metrics = {}, {}, {}, {}
    for split in ("val", "test"):
        rows[split], edits, kind_rows[split] = evaluate(
            names[split], split, protocol, models, global_models, ablations, clean_store, cache_fields)
        edit_log.extend(edits)
        metrics[split], intervals[split] = describe(rows[split], protocol)
        print("Completed", split, len(rows[split]), "scene variants", flush=True)
    save("field_counts_run.json", {k: dict(v) for k, v in cache_fields.items()})
    save("split_manifest.json", names)
    save("record_metrics.json", rows)
    save("paired_bootstrap.json", {"draws": 2000, "unit": "original scenario ordinal", "splits": intervals})
    save("kind_metrics.json", kind_rows)
    save("model_coefficients.json", {"local": [[x.tolist() for x in l] for l in models],
                                     "global": [[x.tolist() for x in l] for l in global_models]})
    np.savez_compressed(HERE / "clean_samples.npz", **clean_store)
    with (HERE / "perturbation_ledger.jsonl").open("w", encoding="utf-8") as stream:
        for event in edit_log:
            stream.write(json.dumps(event) + "\n")
    save("summary.json", {"counts": {k: len(v) for k, v in names.items()}, "sealed_ordinal_exclusions": removed,
                          "training_event_counts": dict(train_events),
                          "manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                          "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "metrics": metrics})


if __name__ == "__main__":
    main()
