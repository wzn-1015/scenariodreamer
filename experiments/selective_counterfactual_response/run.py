"""Audit frozen decoder sensitivity, then compare fixed role selectors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import binomtest, spearmanr
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "topology_relational_intervention"))
import locality_pilot as old

base = old.base
ARCHIVE = old.HERE / "pilot_v3"
PROTOCOL = HERE / "EXPERIMENT_PROTOCOL.json"
ARMS = ("E0", "E1", "E2", "E3", "E4", "E5")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def deterministic_seed(number, key):
    slot, batch = map(int, key.split("_"))
    return number + 4 * batch + slot


def traffic_context(anchor, target):
    heading = anchor[:, 3:5]
    heading = heading / np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1e-9)
    position = anchor[:, :2] - anchor[target, :2]
    velocity = heading * anchor[:, 2, None]
    velocity -= velocity[target].copy()
    distance = np.linalg.norm(position, axis=1)
    speed2 = (velocity ** 2).sum(1)
    closest_t = np.clip(-(position * velocity).sum(1) / np.maximum(speed2, 1e-9), 0., 3.)
    closest = np.linalg.norm(position + closest_t[:, None] * velocity, axis=1)
    return distance, closest_t, closest, (distance <= 12.) & ((distance <= 5.) | (closest <= 4.))


class LocalDecoder:
    def __init__(self, model, graph, teacher, index, previous, dataset, cached):
        self.teacher, self.decoder, self.graph = teacher, model.decoder, graph
        self.latent = graph["agent"].z
        self.edge = base.reference.get_edge_indices(graph)
        self.mask = graph["agent"].batch == index
        self.cfg = dataset
        self.anchor = old.physical(teacher[0][self.mask], dataset).detach().cpu().numpy()
        self.selected = np.flatnonzero(teacher[2][self.mask].cpu().numpy() == 0)
        self.target = previous["target_token"]
        self.request = np.asarray(previous["request_xy_m"])
        self.scene = previous["scene"]
        self.lanes = np.asarray(cached["lanes"])
        assert self.selected[previous["target_vehicle_index"]] == self.target
        np.testing.assert_allclose(self.anchor[self.selected], cached["vehicles"], rtol=2e-5, atol=5e-5)
        eligible, reason = old.eligible(cached["vehicles"], self.lanes, read(old.PROTOCOL_PATH)["target"])
        if reason is not None or self.selected[eligible[0]] != self.target:
            raise ValueError(f"Archived target identity differs for {self.scene}")
        np.testing.assert_allclose(self.request, eligible[1], atol=2e-3, rtol=0)
        self.editable = torch.nonzero(self.mask, as_tuple=True)[0][previous["editable_tokens"]]
        self.zero = self.latent.new_zeros((len(self.editable), self.latent.shape[1]))
        if int(self.editable[0]) != int(torch.nonzero(self.mask, as_tuple=True)[0][self.target]):
            raise ValueError("Archived first editable token is not the target")
        n = len(self.anchor)
        self.weights = self.latent.new_tensor([.05, .05, .25, .05, .10, .10])
        self.distance, self.closest_t, self.closest, self.traffic = traffic_context(self.anchor, self.target)
        self.others = self.selected[self.selected != self.target]
        self.output_bg = np.arange(n) != self.target

    def decode(self, delta):
        edited = self.latent.index_add(0, self.editable, delta.reshape(self.zero.shape))
        return self.decoder(edited, self.graph["lane"].z, *self.edge)

    def outputs(self, delta):
        state = old.physical(self.decode(delta)[0][self.mask], self.cfg)
        angle = torch.atan2(state[:, 4], state[:, 3])
        return torch.cat((state[:, :3], angle[:, None], state[:, 5:]), dim=1) / self.weights

    def jacobian(self):
        value = torch.autograd.functional.jacobian(self.outputs, self.zero).detach().cpu().numpy()
        return value.reshape(len(self.anchor), 6, -1).astype(np.float64)

    def xy(self, step):
        with torch.no_grad():
            return old.physical(self.decode(self.zero.new_tensor(step))[0][self.mask], self.cfg)[:, :2].cpu().numpy()

    def archive_effect(self, jac):
        weight = self.weights.cpu().numpy()
        physical = jac * weight[None, :, None]
        score = np.linalg.norm(physical[:, :2, :self.zero.shape[1]], axis=(1, 2))
        # Linear attribution of the archived single-token operator, without re-running that edit.
        single = old.solve(jac[self.target, :2, :self.zero.shape[1]], self.request / .05, .16, 1e-5)
        pred = np.linalg.norm(physical[:, :2, :self.zero.shape[1]] @ single, axis=1)
        rng = np.random.default_rng(deterministic_seed(88241, self.scene))
        vector = rng.normal(size=self.zero.shape[1])
        vector /= np.linalg.norm(vector)
        perturb = np.pad(.08 * vector, (0, self.zero.numel() - len(vector)))
        plus, minus = self.xy(perturb), self.xy(-perturb)
        measured = np.linalg.norm((plus - minus) / 2., axis=1)
        directional = np.linalg.norm(physical[:, :2, :self.zero.shape[1]] @ (.08 * vector), axis=1)
        others = self.others
        effect = [{"token": int(j), "distance_m": float(self.distance[j]), "pre_edit_traffic": bool(self.traffic[j]),
                   "closest_time_s": float(self.closest_t[j]), "closest_distance_m": float(self.closest[j]),
                   "sensitivity_xy_m_per_ae": float(score[j]),
                   "sensitivity_scaled_state_per_ae": float(np.linalg.norm(jac[j, :, :self.zero.shape[1]])),
                   "archived_single_linear_pred_m": float(pred[j]),
                   "probe_actual_m": float(measured[j]), "probe_directional_pred_m": float(directional[j])}
                  for j in others]
        rank = spearmanr(score[others], measured[others]).statistic if len(others) >= 2 else np.nan
        lead = int(others[np.argmax(measured[others])])
        top = int(others[np.argmax(score[others])])
        geometry = int(others[np.argmin(self.distance[others])])
        return score, {"vehicles": effect, "spearman": float(rank) if np.isfinite(rank) else None,
                       "probe_actual_top_token": lead, "sensitivity_top_token": top, "nearest_token": geometry,
                       "random_expected_hit": 1. / len(others),
                       "actual_top_motion_m": float(measured[lead]),
                       "largest_single_linear_token": int(others[np.argmax(pred[others])])}

    def numeric(self, jac, setting):
        d = self.zero.shape[1]
        # Independent orthogonal Rademacher directions, full rank in the eight target dimensions.
        rng = np.random.default_rng(deterministic_seed(setting["seed"], self.scene))
        basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
        jac_xy = jac[:, :2, :d] * .05
        rows = []
        for h in setting["latent_amplitudes_ae_l2"]:
            errors, background_errors, absolute = [], [], []
            for direction in basis.T[:setting["directions_per_scene"]]:
                step = np.pad(h * direction, (0, self.zero.numel() - d))
                derivative = (self.xy(step) - self.xy(-step)) / (2 * h)
                expected = jac_xy @ direction
                residual = derivative - expected
                scale = np.linalg.norm(expected)
                errors.append(float(np.linalg.norm(residual) / max(scale, 1e-12)))
                bg = self.output_bg
                background_errors.append(float(np.linalg.norm(residual[bg]) / max(np.linalg.norm(expected[bg]), 1e-12)))
                absolute.append(float(np.max(np.abs(residual))))
            rows.append({"h": h, "relative_errors": errors, "max_relative_error": max(errors),
                         "background_max_relative_error": max(background_errors), "max_component_abs_m_per_ae": max(absolute)})
        return rows

    def evaluate(self, previous, jac, score, old_settings):
        guards = dict(old_settings["guardrails"], target_tolerance_m=.05)
        others = self.others
        admissible = others[self.traffic[others]]
        enabled = bool(len(admissible) and len(others) >= 2)
        random = np.random.default_rng(deterministic_seed(88242, self.scene))
        roles = {"E2": int(others[np.argmin(self.distance[others])]),
                 "E3": int(random.choice(others)), "E4": int(others[np.argmax(score[others])]),
                 "E5": int(admissible[np.argmax(score[admissible])]) if enabled else None}
        if not enabled:
            roles = dict.fromkeys(roles)
        arms = {}
        for name, key in (("E0", "E4_target"), ("E1", "E4_protected")):
            archived = previous["arms"][key]
            rms = archived["background_rms_m"]
            norm = rms * np.sqrt(self.output_bg.sum())
            failed = [*archived["failed"]]
            if norm > .05:
                failed.append("background_l2")
            arms[name] = {**archived, "historic_success": archived["success"], "success": not failed, "failed": failed,
                          "all_background_max_m": archived["background_max_m"], "background_l2_m": float(norm),
                          "background_mean_m": None, "background_count": int(self.output_bg.sum()), "responder_token": None,
                          "responder_motion_m": None, "responder_count": 0,
                          "target_ok": "target" not in archived["failed"], "archived": True}
        for name, responder in roles.items():
            if responder is None:
                # With no eligible responder all selectors are precisely the archived all-protected operator.
                arms[name] = {**arms["E1"], "reuse_reason": "shared_no_responder"}
                continue
            mask = self.output_bg.copy()
            mask[responder] = False
            preserve = np.vstack((jac[mask, :2].reshape(-1, jac.shape[-1]), jac[:, 2:].reshape(-1, jac.shape[-1])))
            delta = old.solve(jac[self.target, :2], self.request / .05, .16, 1e-5, preserve, 25.)
            with torch.no_grad():
                output = self.decode(self.zero.new_tensor(delta))
                state = old.physical(output[0][self.mask], self.cfg).cpu().numpy()
            if not np.isfinite(state).all() or (state[:, 5:] <= 0).any():
                arms[name] = {"success": False, "failed": ["invalid_decoded_state"], "target_ok": False,
                              "responder_token": responder, "responder_count": 1, "background_count": int(mask.sum())}
                continue
            types = torch.equal(output[2][self.mask], self.teacher[2][self.mask])
            map_ok = torch.equal(output[7], self.teacher[7]) and all(
                torch.allclose(output[idx], self.teacher[idx], atol=2e-5, rtol=2e-5) for idx in (3, 6))
            common = old.diagnostics(state, self.anchor, self.target, self.request, self.selected, types, map_ok, guards)
            movement = np.linalg.norm(state[:, :2] - self.anchor[:, :2], axis=1)
            background_l2 = float(np.linalg.norm(movement[self.output_bg]))
            offset0 = base.projections(self.anchor[self.selected, :2], self.lanes)[1].min(1)
            offset1 = base.projections(state[self.selected, :2], self.lanes)[1].min(1)
            ri = int(np.flatnonzero(self.selected == responder)[0])
            road_change = float(offset1[ri] - offset0[ri])
            plausible = movement[responder] <= .01 or (self.traffic[responder] and road_change <= .05)
            failed = [*common["failed"]]
            if background_l2 > .05:
                failed.append("background_l2")
            if not plausible:
                failed.append("static_response_plausibility")
            arms[name] = {**common, "success": not failed, "failed": failed, "target_ok": "target" not in failed,
                          "all_background_max_m": common["background_max_m"],
                          "background_max_m": float(movement[mask].max(initial=0)),
                          "background_mean_m": float(np.mean(movement[mask])),
                          "background_count": int(mask.sum()), "background_l2_m": background_l2,
                          "responder_count": 1, "responder_token": responder,
                          "responder_motion_m": float(movement[responder]), "responder_traffic": bool(self.traffic[responder]),
                          "responder_static_plausible": bool(plausible), "responder_road_delta_m": road_change,
                          "responder_speed_delta_mps": float(state[responder, 2] - self.anchor[responder, 2]),
                          "mean_centerline_delta_m": float((offset1 - offset0).mean()),
                          "latent_l2": float(np.linalg.norm(delta)),
                          "actor_outputs": [{"token": i, "vehicle_type_index": int(self.teacher[2][self.mask][i]),
                                             "xy_motion_m": float(movement[i]), "distance_m": float(self.distance[i]),
                                             "role": "target" if i == self.target else "responder" if i == responder else "background"}
                                            for i in range(len(state))]}
        return arms, roles, len(admissible)


def summarize(rows, rng):
    out = {}
    for name in ARMS:
        items = [r["arms"][name] for r in rows]
        rollup = {"joint": sum(x["success"] for x in items), "target": sum(x["target_ok"] for x in items),
                  "responder_count": sum(x["responder_count"] for x in items),
                  "background_count": sum(x["background_count"] for x in items),
                  "failures": dict(Counter(k for x in items for k in x["failed"]))}
        for key in ("target_error_m", "all_background_max_m", "background_max_m", "background_mean_m",
                    "background_l2_m", "responder_motion_m", "responder_road_delta_m", "responder_speed_delta_mps",
                    "mean_centerline_delta_m", "latent_l2"):
            vals = np.array([x[key] for x in items if x.get(key) is not None])
            if len(vals):
                idx = rng.integers(len(vals), size=(10000, len(vals)))
                rollup[key] = {"mean": float(vals.mean()), "count": len(vals),
                               "ci95": np.quantile(vals[idx].mean(1), [.025, .975]).tolist()}
        out[name] = rollup
    sample = rng.integers(len(rows), size=(10000, len(rows)))
    contrasts = {}
    for arm, metric in (("E0", "all_background_max_m"), ("E1", "target_ok"), ("E1", "success"),
                        ("E2", "success"), ("E3", "success")):
        def val(record):
            return float(record.get(metric, 1. if metric == "all_background_max_m" else 0.))
        difference = np.array([val(r["arms"]["E5"]) - val(r["arms"][arm]) for r in rows])
        wins, losses = int((difference > 0).sum()), int((difference < 0).sum())
        contrasts[f"E5-{arm}:{metric}"] = {
            "delta": float(difference.mean()), "ci95": np.quantile(difference[sample].mean(1), [.025, .975]).tolist(),
            "positive": wins, "negative": losses, "p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.}
    last = 0.
    for i, stat in enumerate(sorted(contrasts.values(), key=lambda row: row["p"])):
        last = max(last, min(1., stat["p"] * (len(contrasts) - i)))
        stat["holm_p"] = last
    if out["E5"]["joint"] <= max(out["E2"]["joint"], out["E3"]["joint"]):
        decision = "NO-GO"
    elif (all(stat["holm_p"] < .05 and (stat["delta"] < 0 if key.endswith("_m") else stat["delta"] >= .1)
              for key, stat in contrasts.items()) and all(out["E5"]["failures"].get(key, 0) == 0
              for key in ("collision", "map", "type", "invalid_decoded_state"))
          and out["E5"]["failures"].get("background_l2", 0) <= out["E0"]["failures"].get("background_l2", 0)):
        decision = "GO"
    else:
        decision = "HOLD"
    return {"decision": decision, "arms": out, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("diagnostic", "development"))
    args = parser.parse_args()
    settings = read(PROTOCOL)
    historical = read(old.PROTOCOL_PATH)
    folder = HERE / args.phase
    folder.mkdir(exist_ok=True)
    if (folder / "completion.json").exists():
        raise SystemExit("Phase already completed")
    if args.phase == "development":
        if read(HERE / "diagnostic/completion.json")["gate"] != "PASS":
            raise SystemExit("Diagnostics gate was not passed")
        if read(HERE / "novelty_gate.json")["static_diagnostic_gate"] != "PASS":
            raise SystemExit("Novelty gate not passed for the narrower mechanism")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    start = time.perf_counter()
    raw = read(ARCHIVE / "summary.json")
    assert read(ARCHIVE / "completion.json")["summary_sha256"] == base.reference.sha(ARCHIVE / "summary.json")
    assert base.reference.sha(Path(old.__file__)) == read(ARCHIVE / "inputs.json")["source_sha256"]
    rows = [row for row in raw["rows"] if row["eligible"]]
    assert len(rows) == 48 and raw["confirmation"] is False
    if args.phase == "diagnostic":
        rows = rows[::16]
    proof = {"code_sha256": base.reference.sha(Path(__file__)), "protocol_sha256": base.reference.sha(PROTOCOL),
             "old_protocol_sha256": base.reference.sha(old.PROTOCOL_PATH),
             "archive_sha256": base.reference.sha(ARCHIVE / "summary.json"),
             "asset_hashes": read(ARCHIVE / "inputs.json")["checkpoint_sha256"],
             "scene_ids": [row["scene"] for row in rows]}
    assert proof["old_protocol_sha256"] == read(ARCHIVE / "inputs.json")["protocol_sha256"]
    assert base.reference.sha(ROOT / "checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt") == proof["asset_hashes"]["ae"]
    path = folder / "inputs.json"
    if path.exists():
        assert read(path) == proof
    else:
        base.write_result(path, proof)
    pool = read(base.POOL / "completion.json")
    model, cfg = old.load_model()
    output, active = [], None
    for previous in rows:
        key = previous["scene"]
        scene_path = folder / f"scene_{key}.json"
        if scene_path.exists():
            output.append(read(scene_path))
            continue
        index, batch = map(int, key.split("_"))
        if batch != active:
            active = batch
            source = base.POOL / f"{batch:04d}.pt"
            assert batch % 8 == 7 and base.reference.sha(source) == pool["sha256"][source.name]
            record = torch.load(source, map_location="cpu", weights_only=False)
            assert record["split"] == "validation"
            cached = base.pool_scenes(source, record, model, cfg)
            graph = record["batch"].cuda()
            with torch.no_grad():
                teacher = model.decoder(graph["agent"].z, graph["lane"].z, *base.reference.get_edge_indices(graph))
        then = time.perf_counter()
        work = LocalDecoder(model, graph, teacher, index, previous, cfg.ae.dataset, cached[key])
        jac = work.jacobian()
        finite = bool(np.isfinite(jac).all())
        row = {"scene": key, "target_token": work.target, "all_agents": len(work.anchor),
               "vehicle_count": len(work.selected), "finite_jacobian": finite}
        if finite:
            score, effect = work.archive_effect(jac)
            row["effects"] = effect
            row["non_target_max_xy_jacobian"] = float(score[work.others].max())
            if args.phase == "diagnostic":
                row["finite_difference"] = work.numeric(jac, settings["diagnostic"])
            else:
                row["arms"], row["frozen_roles"], row["traffic_eligible_others"] = work.evaluate(
                    previous, jac, score, historical)
        elif args.phase == "development":
            raise ValueError(f"Nonfinite development Jacobian at {key}")
        row["seconds"] = time.perf_counter() - then
        base.write_result(scene_path, row)
        output.append(row)
        print(f"{args.phase}: {len(output)}/{len(rows)} {key}", flush=True)
    info = {"rows": output, "elapsed_seconds": time.perf_counter() - start,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "device": torch.cuda.get_device_name(), "torch": torch.__version__, "confirmation": False}
    if args.phase == "diagnostic":
        outcome = all(row["finite_jacobian"] and next(x for x in row["finite_difference"] if x["h"] == .005)
                      ["max_relative_error"] <= .05 for row in output)
        outcome = outcome and sum(row.get("non_target_max_xy_jacobian", 0) > .01 for row in output) >= 2
        info["gate"] = "PASS" if outcome else "NO-GO"
    else:
        info.update(summarize(output, np.random.default_rng(settings["inference"]["seed"])))
    base.write_result(folder / "summary.json", info)
    base.write_result(folder / "completion.json", {"complete": True, **{key: info[key] for key in ("gate", "decision") if key in info},
                                                   "summary_sha256": base.reference.sha(folder / "summary.json")})


if __name__ == "__main__":
    main()
