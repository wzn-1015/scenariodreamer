"""Measure topology's incremental value with blinded, real static vehicle pairs."""
from collections import Counter
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit, log_expit
from scipy.stats import binomtest

from pre_edit_audit import COHORT, HERE, ROOT, OUT, digest, read, write

sys.path.insert(0, str(ROOT))
from utils.metrics_helpers import compute_vehicle_circles

RELATIONS = ("same_segment", "direct_predecessor", "direct_successor",
             "lateral_neighbor", "reachable_by_path", "other", "unassigned")


def lane_probes(points, headings, start, segment, full_len, tangent, assignment):
    relative = points[:, None, None] - start
    direction = np.einsum("ad,lsd->als", headings, tangent)
    f = np.clip((relative * tangent).sum(-1) / np.maximum(full_len, 1e-9), 0, 1)
    dist = np.linalg.norm(relative - f[..., None] * segment, axis=-1)
    aligned = np.where((direction >= assignment["minimum_heading_cosine"]) & (full_len >= 1e-6), dist, np.inf)
    flat_index = aligned.reshape(len(points), -1).argmin(1)
    lane, section = np.unravel_index(flat_index, aligned.shape[1:])
    nearest_per_lane = aligned.min(-1)
    best = nearest_per_lane[np.arange(len(points)), lane]
    second = (np.partition(nearest_per_lane, 1, axis=1)[:, 1]
              if len(start) > 1 else np.full(len(points), np.inf))
    margin = np.zeros_like(best)
    finite = np.isfinite(best)
    margin[finite] = second[finite] - best[finite]
    good = finite & (best <= assignment["max_offset_m"]) & (margin >= assignment["min_lane_margin_m"])
    features = np.column_stack((dist.min(axis=(1, 2)).clip(0, 10), best.clip(0, 10),
                                margin.clip(0, 10), direction[np.arange(len(points)), lane, section], finite))
    return np.where(good, lane, -1), features


def get_path(start, end, distances, parents):
    steps = distances[start, end]
    if not np.isfinite(steps) or steps > 3:
        return None
    trace = [int(end)]
    while trace[-1] != start:
        trace.append(int(parents[start, trace[-1]]))
    return trace[::-1]


def topology(a, b, edges, distances, parents):
    forward = reverse = None
    if a < 0 or b < 0:
        relation = "unassigned"
    else:
        forward, reverse = get_path(a, b, distances, parents), get_path(b, a, distances, parents)
        forward_edge, reverse_edge = int(edges[a, b]), int(edges[b, a])
        if a == b:
            relation = "same_segment"
        elif forward_edge == 1 or reverse_edge == 2:
            relation = "direct_successor"
        elif forward_edge == 2 or reverse_edge == 1:
            relation = "direct_predecessor"
        elif forward_edge in (3, 4) or reverse_edge in (3, 4):
            relation = "lateral_neighbor"
        elif forward or reverse:
            relation = "reachable_by_path"
        else:
            relation = "other"
    return {"lane_assignment": [int(a), int(b)], "forward_path": forward,
            "reverse_path": reverse, "relation": relation,
            "direct_edge_types": [int(edges[a, b]), int(edges[b, a])] if a >= 0 and b >= 0 else None}


def spacing_features(reference, candidate_xy, j, dimensions, circles):
    xy_distance = np.linalg.norm(reference[:, None] - reference[None, :], axis=-1)
    np.fill_diagonal(xy_distance, 1000.)
    old_nearest = xy_distance.min(1)
    radial = (dimensions[:, 1] + dimensions[j, 1]) / np.sqrt(3.8)

    def collision(position):
        shifted = circles[j] + position - reference[j]
        separation = np.linalg.norm(shifted[:, None, None, :] - circles[None, :, :, :], axis=-1)
        active = separation.min(axis=(0, 2)) < radial
        active[j] = False
        return active

    old_collision = collision(reference[j])
    edges = xy_distance[j]
    neighbor = edges <= 8.
    result = []
    for point in candidate_xy:
        new = np.linalg.norm(reference - point, axis=-1)
        new[j] = 1000.
        updated = xy_distance.copy()
        updated[j] = new
        updated[:, j] = new
        nearest = updated.min(1)
        change = float(np.max(np.abs(nearest - old_nearest)))
        crossing = np.minimum(nearest.astype(int), 49) != np.minimum(old_nearest.astype(int), 49)
        edge_change = float(np.abs(new[neighbor] - edges[neighbor]).max(initial=0.))
        introduced = int((collision(point) & ~old_collision).sum())
        accept = not crossing.any() and change <= .15 and edge_change <= .20 and introduced == 0
        result.append([int(accept), int(crossing.sum()), change, edge_change, introduced])
    return result


def scene_features(scene, protocol):
    lanes = scene["road_points"].astype(np.float64)
    tokens = np.flatnonzero(np.argmax(scene["agent_types"], axis=1) == 0)
    vehicles = scene["agent_states"][tokens].astype(np.float64)
    if len(vehicles) < 2 or not len(lanes):
        return [], [], {"insufficient_vehicles_or_roads": 1}
    if not np.isfinite(vehicles).all() or (vehicles[:, 5:] <= 0).any():
        return [], [], {"invalid_vehicle_geometry": 1}

    delta = np.diff(lanes, axis=1)
    length = np.linalg.norm(delta, axis=-1)
    tangent = delta / np.maximum(length[..., None], 1e-9)
    edge = scene["edge_index_lane_to_lane"]
    graph = np.zeros((len(lanes), len(lanes)), dtype=np.int8)
    graph[edge[0], edge[1]] = scene["road_connection_types"].argmax(1)
    directed = (graph == 1) | (graph.T == 2)
    distances, parents = shortest_path(directed, directed=True, unweighted=True, return_predecessors=True)
    headings = vehicles[:, 3:5] / np.maximum(np.linalg.norm(vehicles[:, 3:5], axis=1, keepdims=True), 1e-9)
    position = vehicles[:, :2]
    heading_angle = np.arctan2(headings[:, 1], headings[:, 0])
    shape_offsets = np.array([compute_vehicle_circles(np.zeros(2), angle, size[0], size[1])[0]
                              for angle, size in zip(heading_angle, vehicles[:, 5:], strict=True)])

    reasons = Counter()
    probes = []
    labels = []
    for i, j in zip(*np.triu_indices(len(vehicles), k=1)):
        difference = position[j] - position[i]
        distance = float(np.linalg.norm(difference))
        if not protocol["pair_range_m"][0] <= distance <= protocol["pair_range_m"][1]:
            reasons["out_of_range"] += 1
            continue
        alignment = float(headings[i] @ headings[j])
        if alignment < protocol["minimum_heading_cosine"]:
            reasons["non_codirectional"] += 1
            continue
        axis = headings[i] + headings[j]
        axis /= np.linalg.norm(axis)
        perpendicular = np.array([-axis[1], axis[0]])
        axial, lateral = float(difference @ axis), float(difference @ perpendicular)
        if abs(lateral) < protocol["minimum_abs_lateral_m"]:
            reasons["near_lateral_tie"] += 1
            continue

        # Reconstruct both options using the magnitude only. Hide the observed partner
        # from all background features and use the symmetric midpoint for Exact Spacing.
        midpoint = position[i] + axial * axis
        hypotheses = midpoint + np.array([-1., 1.])[:, None] * abs(lateral) * perpendicular
        lane_ids, lane_geometry = lane_probes(np.vstack((position[i], hypotheses)),
                                              headings[[i, j, j]], lanes[:, :-1], delta,
                                              length, tangent, protocol["lane_assignment"])
        background = position[np.arange(len(position)) != j]
        diff = hypotheses[:, None] - background
        bg_distance = np.linalg.norm(diff, axis=-1)
        context = [axial, abs(lateral), distance, float(vehicles[j, 2] - vehicles[i, 2]),
                   float((vehicles[i, 2] + vehicles[j, 2]) / 2), alignment,
                   float(headings[i, 0] * headings[j, 1] - headings[i, 1] * headings[j, 0]),
                   *lane_geometry[0].tolist(), float(len(background))]
        alt = np.column_stack((lane_geometry[1:], bg_distance.min(1),
                               (bg_distance < 4.).sum(1), (bg_distance < 8.).sum(1)))
        ref = position.copy()
        ref[j] = midpoint
        shapes = shape_offsets + ref[:, None, :]
        exact_spacing = spacing_features(ref, hypotheses, j, vehicles[:, 5:], shapes)
        relationship = [topology(lane_ids[0], lane_ids[slot], graph, distances, parents) for slot in (1, 2)]
        probes.append({
            "pair": [int(tokens[i]), int(tokens[j])], "geometry": context,
            "alternative_geometry": alt.tolist(), "alternative_xy_m": hypotheses.tolist(),
            "exact_spacing": exact_spacing, "topology": relationship,
        })
        labels.append(int(lateral > 0))
    return probes, labels, dict(reasons)


def prepare(protocol, audit):
    manifest = read(COHORT)
    cache = OUT / "phase1_recordings"
    cache.mkdir(exist_ok=True)
    hashes = {"source": digest(Path(__file__)), "protocol": digest(OUT / "protocol.json"),
              "audit": digest(OUT / "stage0_audit.json")}
    checkpoint = cache / "inputs.json"
    if checkpoint.exists() and read(checkpoint) != hashes:
        raise RuntimeError("Existing Phase 1 recording cache uses another protocol/source version")
    write(checkpoint, hashes)
    splits = {}
    for key, folder in (("fit_real", "train"), ("validation_real", "test")):
        block = []
        for k, name in enumerate(manifest[key]):
            path = cache / f"{folder}_{k:04}.json"
            original = ROOT / "scenario_dreamer_ae_preprocess_waymo" / folder / name
            original_hash = digest(original)
            if original_hash != audit["provenance"]["real_source_sha256"][key][name]:
                raise ValueError(f"Source changed after audit: {name}")
            if not path.exists():
                with original.open("rb") as stream:
                    probes, observed, excluded = scene_features(pickle.load(stream), protocol)
                write(path, {"scene": name, "source_sha256": original_hash, "probes": probes,
                             "outcome": observed, "excluded": excluded})
            result = read(path)
            if result["scene"] != name or result["source_sha256"] != original_hash:
                raise ValueError(f"Cache provenance mismatch: {name}")
            block.append(result)
            if (k + 1) % 100 == 0 or k + 1 == len(manifest[key]):
                print(f"{folder}: froze {k + 1}/{len(manifest[key])} recordings", flush=True)
        splits[folder] = block
    write(OUT / "frozen_topology_labels.json", {
        "scope": "real pre-edit masked-location probes only", "path_length_limit": 3,
        "alternatives": ["negative lateral", "positive lateral"],
        "recordings": {split: [{key: row[key] for key in ("scene", "source_sha256", "probes", "excluded")}
                               for row in block] for split, block in splits.items()},
        "editor_outputs": False, "true_lateral_sign_present": False,
        "provenance": hashes,
    })
    return splits


def path_vector(alt):
    return [float(alt["relation"] == item) for item in RELATIONS] + [
        float(alt["direct_edge_types"] is not None and code in alt["direct_edge_types"]) for code in (1, 2, 3, 4)
    ] + [len(alt["forward_path"] or []), len(alt["reverse_path"] or [])]


def matrices(rows, protocol):
    contexts, geometries, paths, exact, targets, ids = [], [], [], [], [], []
    for row in rows:
        group = row["scene"].rsplit("_", 2)[0]
        for p, y in zip(row["probes"], row["outcome"], strict=True):
            context = np.array(p["geometry"])
            geom = np.array(p["alternative_geometry"])
            geom_diff = geom[1] - geom[0]
            # The directional comparisons may depend on the longitudinal ordering,
            # lateral magnitude and signed relative speed, which are fixed across options.
            interaction = geom_diff[:, None] * context[[0, 1, 3, 4]]
            geometries.append(np.r_[context, geom_diff, geom.mean(0), interaction.flatten()])
            contexts.append(context)
            paths.append([path_vector(a) for a in p["topology"]])
            e = np.array(p["exact_spacing"], dtype=float)
            exact.append(np.r_[e[1] - e[0], e.mean(0)])
            targets.append(y)
            ids.append(group)
    contexts = np.array(contexts)
    geo = np.array(geometries)
    strata = protocol["permutation"]
    # The lane-geometry part of the stratum is the smaller of both aligned offsets.
    aligned = np.array([min(p["alternative_geometry"][0][1], p["alternative_geometry"][1][1])
                        for row in rows for p in row["probes"]])
    ctx = np.column_stack((np.digitize(contexts[:, 1], strata["lateral_cuts_m"]),
                           np.digitize(contexts[:, 2], strata["distance_cuts_m"]),
                           np.digitize(contexts[:, 3], strata["relative_speed_cuts_mps"]),
                           aligned < strata["minimum_alternative_centerline_cut_m"]))
    _, rec, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weight = 1. / counts[rec]
    return {"G0": geo, "G3": np.column_stack((geo, exact)), "G4": contexts[:, [1]],
            "topology": np.array(paths), "y": np.array(targets), "rec": rec,
            "groups": int(len(counts)), "weight": weight / weight.mean(), "strata": ctx}


def add_topology(data, values):
    return np.column_stack((data["G0"], values[:, 1] - values[:, 0], values.mean(axis=1)))


def permute(data, seed):
    rng = np.random.default_rng(seed)
    result = np.empty(len(data["y"]), dtype=int)
    _, groups = np.unique(data["strata"], axis=0, return_inverse=True)
    for k in np.unique(groups):
        indices = np.flatnonzero(groups == k)
        result[indices] = rng.permutation(indices)
    return data["topology"][result], float(np.mean(np.any(data["topology"][result] != data["topology"], axis=(1, 2))))


def fit_score(train, dev, tr, ev, cfg):
    weight, target = train["weight"], train["y"]
    total = weight.sum()
    center = np.average(tr, axis=0, weights=weight)
    scale = np.sqrt(np.average((tr - center) ** 2, axis=0, weights=weight))
    scale[scale < 1e-12] = 1.
    x = (tr - center) / scale
    design = np.column_stack((x, np.ones(len(x))))

    def objective(beta):
        logits = design @ beta
        penalty = np.r_[beta[:-1], 0.] / cfg["l2_C"]
        loss = weight @ np.logaddexp(0., (1 - 2 * target) * logits) + .5 * (penalty @ beta)
        gradient = design.T @ (weight * (expit(logits) - target)) + penalty
        return loss / total, gradient / total

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": cfg["max_iter"], "gtol": cfg["tol"], "ftol": 1e-13})
    if not fit.success:
        raise RuntimeError(f"Logistic fit failed: {fit.message}")
    logits = ((ev - center) / scale) @ fit.x[:-1] + fit.x[-1]
    prediction = np.column_stack((log_expit(-logits), log_expit(logits)))
    score = prediction[np.arange(len(dev["y"])), dev["y"]]
    return score, prediction[:, 1], {"columns": tr.shape[1], "fit_iterations": int(fit.nit)}


def macro(data, values):
    return np.bincount(data["rec"], weights=values) / np.bincount(data["rec"])


def compare(dev, scores, bootstrap):
    group = {name: macro(dev, value) for name, value in scores.items()}
    rng = np.random.default_rng(bootstrap["seed"])
    draws = rng.integers(dev["groups"], size=(bootstrap["repetitions"], dev["groups"]))
    boots = {}
    for control in ("G0", "G2", "G3"):
        delta = group["G1"] - group[control]
        wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
        boots[f"G1-{control}"] = {
            "macro_gain_nat": float(delta.mean()),
            "pair_weighted_gain_nat": float((scores["G1"] - scores[control]).mean()),
            "ci95": np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
            "wins": wins, "losses": losses,
            "p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.,
        }
    adjusted = 0.
    for i, stat in enumerate(sorted(boots.values(), key=lambda x: x["p"])):
        adjusted = max(adjusted, min(1., stat["p"] * (len(boots) - i)))
        stat["holm_p"] = adjusted
    return boots


def main():
    started = time.perf_counter()
    if (OUT / "completion.json").exists():
        raise SystemExit("Completed result already exists")
    protocol = read(OUT / "protocol.json")
    audit = read(OUT / "stage0_audit.json")
    splits = prepare(protocol, audit)
    train, dev = (matrices(splits[name], protocol) for name in ("train", "test"))
    model_cfg = protocol["estimator"]
    scores, probabilities, fitting = {}, {}, {}
    for name in ("G0", "G1", "G3", "G4"):
        tr, ev = (add_topology(train, train["topology"]), add_topology(dev, dev["topology"])) if name == "G1" else (
            train[name], dev[name])
        scores[name], probabilities[name], fitting[name] = fit_score(train, dev, tr, ev, model_cfg)

    shuffle_scores, shuffle_prob, shuffle_distribution = [], [], []
    setting = protocol["permutation"]
    for seed in range(setting["first_seed"], setting["first_seed"] + setting["n"]):
        x, changed_train = permute(train, seed)
        y, changed_dev = permute(dev, seed + 100000)
        alternative, q, meta = fit_score(train, dev, add_topology(train, x), add_topology(dev, y), model_cfg)
        assert meta["columns"] == fitting["G1"]["columns"]
        shuffle_scores.append(alternative)
        shuffle_prob.append(q)
        shuffle_distribution.append({"seed_train": seed, "seed_dev": seed + 100000,
                                     "macro_score_nat": float(macro(dev, alternative).mean()),
                                     "pair_score_nat": float(alternative.mean()), "changed_train": changed_train,
                                     "changed_dev": changed_dev, **meta})
    scores["G2"] = np.mean(shuffle_scores, axis=0)
    probabilities["G2"] = np.log(np.exp(shuffle_prob).mean(0))
    boots = compare(dev, scores, protocol["bootstrap"])
    metric = {name: {"macro_score_nat": float(macro(dev, value).mean()),
                     "pair_score_nat": float(value.mean())} for name, value in scores.items()}
    null = np.array([row["macro_score_nat"] for row in shuffle_distribution])
    percentile = float(np.quantile(null, .95))
    gate = protocol["phase1_gate"]
    for stat in boots.values():
        stat["passes"] = (stat["macro_gain_nat"] >= gate["minimum_scene_macro_gain_nat_per_choice"] and
                          stat["ci95"][0] > gate["ci_lower_bound_strictly_above"] and
                          stat["holm_p"] < gate["max_holm_p_exclusive"])
    enough = dev["groups"] >= gate["minimum_recordings"]
    go = enough and all(stat["passes"] for stat in boots.values()) and metric["G1"]["macro_score_nat"] > percentile

    counts = {}
    for name, data in splits.items():
        counts[name] = dict(Counter(a["relation"] for row in data for probe in row["probes"] for a in probe["topology"]))
    result = {
        "phase": 1, "decision": "PASS_PHASE_1" if go else "NO-GO", "scores": metric, "contrasts": boots,
        "train_scene_count": len(splits["train"]), "train_pair_count": len(train["y"]),
        "development_scene_count": len(splits["test"]), "development_pair_count": len(dev["y"]),
        "development_supported_recordings": dev["groups"], "relations_across_both_alternatives": counts,
        "permutation_95th_percentile_nat": percentile,
        "g1_in_upper_tail": metric["G1"]["macro_score_nat"] > percentile,
        "monte_carlo_tail_p_descriptive": float((1 + (null >= metric["G1"]["macro_score_nat"]).sum()) / (len(null) + 1)),
        "estimator": fitting, "g2_placebo_distribution": shuffle_distribution,
        "elapsed_seconds": time.perf_counter() - started, "uses_gpu": False,
        "scored_generated_candidates": 0, "editor_calls": 0, "confirmation_access": False,
        "frozen_labels_sha256": digest(OUT / "frozen_topology_labels.json"),
        "source_sha256": digest(Path(__file__)), "protocol_sha256": digest(OUT / "protocol.json"),
    }
    pair_rows = []
    idx = 0
    for row in splits["test"]:
        for p in row["probes"]:
            pair_rows.append({"scene": row["scene"], "pair": p["pair"], "observed_side": int(dev["y"][idx]),
                              "log_scores_nat": {name: float(value[idx]) for name, value in scores.items()},
                              "g2_all_permutation_log_scores_nat": [float(value[idx]) for value in shuffle_scores],
                              "positive_side_probability": {name: float(np.exp(value[idx]))
                                                            for name, value in probabilities.items()}})
            idx += 1
    write(OUT / "candidate_scores.json", {
        "scope": "phase1 evaluation probabilities only", "generated_candidate_scores_status": "not_run",
        "G2_log_score_definition": "mean of per-permutation log scores; reported probability is mean probability",
        "outcome_side_coded": {"0": "negative lateral", "1": "positive lateral"},
        "frozen_labels_sha256": result["frozen_labels_sha256"], "rows": pair_rows,
    })
    write(OUT / "topology_incremental_value.json", result)
    write(OUT / "paired_bootstrap.json", {"phase1": boots, **protocol["bootstrap"], "phase2_or_3": "not_run"})
    print(json.dumps({"decision": result["decision"], "scores": metric, "contrasts": boots}, indent=2), flush=True)


if __name__ == "__main__":
    main()
