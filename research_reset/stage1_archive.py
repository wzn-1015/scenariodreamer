"""Preregistered retrospective static experiment. No model loading or protected data."""
import csv
import hashlib
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from audit_project import HERE, ROOT, LOCAL, TOPO, LOG, json_out, read, sha

PROTOCOL = HERE / "EXPERIMENT_PROTOCOL.json"
SINGLE = "E4_target"
PROTECTED = "E4_protected"
DIRECT = "E4_direct"

def category(arm):
    failures = set(arm["failed"])
    return "target_only" if failures == {"target"} else "target_and_guard" if "target" in failures else "guard_only"

def score(eligible, held_out, a):
    cal = [r for r in eligible if r["batch"] != held_out and not r["arms"][SINGLE]["success"]]
    pooled = (1 + sum(r["rescue"] for r in cal)) / (2 + len(cal))
    cell = [r for r in cal if r["failure_type"] == a]
    return (sum(r["rescue"] for r in cell) + score.prior * pooled) / (len(cell) + score.prior), pooled

def logloss(p, y):
    return -math.log(p if y else 1 - p)

def intervals(rows, series, repeats, seed):
    batches = [r["batch"] for r in rows]
    unique = sorted(set(batches))
    by_group = [[i for i, b in enumerate(batches) if b == batch] for batch in unique]
    totals = [[(sum(v[i] for i in group), len(group)) for group in by_group] for v in series]
    rng = random.Random(seed)
    draws = [[rng.randrange(len(unique)) for _ in unique] for _ in range(repeats)]
    out = []
    for values in totals:
        sims = sorted(sum(values[j][0] for j in draw) / sum(values[j][1] for j in draw) for draw in draws)
        out.append([sims[int((len(sims)-1)*q)] for q in (0.025, 0.975)])
    return out

def main():
    cfg = read("research_reset/EXPERIMENT_PROTOCOL.json")["stage1"]
    protocol_hash = sha(PROTOCOL)
    audit = read("research_reset/logs/audit_evidence.json")
    assert audit["local_summary_sha_match"] and audit["latent_batches_rehashed"] == 16
    lineage = {r["generated_id"]: r for r in read(f"{TOPO}/stage0_audit.json")["historical_sources"]}
    run_id = hashlib.sha256((protocol_hash + sha(Path(__file__))).encode()).hexdigest()[:12]
    shard_dir = LOG / ("stage1_" + run_id)
    shard_dir.mkdir(exist_ok=True)
    files = sorted((ROOT / LOCAL).glob("[0-9][0-9][0-9][0-9].json"))
    eligible, exclusions = [], Counter()
    for file in files:
        batch = file.stem
        historical = read(file.relative_to(ROOT))
        for x in historical:
            if not x["eligible"]:
                exclusions[x["reason"]] += 1
                continue
            row = {"scene": x["scene"], "batch": batch, "arms": x["arms"]}
            link = lineage[row["scene"]]
            assert link["historical_latent_batch_id"] == batch + ".pt" and link["old_locality_eligible"]
            row["rescue"] = int(not row["arms"][SINGLE]["success"] and row["arms"][PROTECTED]["success"])
            row["failure_type"] = None if row["arms"][SINGLE]["success"] else category(row["arms"][SINGLE])
            eligible.append(row)
            path = shard_dir / (row["scene"] + ".json")
            if path.exists():
                assert read(path.relative_to(ROOT)) == row
            else:
                json_out(path, row)
    eligible.sort(key=lambda r: r["scene"])
    assert len(eligible) == len({r["scene"] for r in eligible}) == cfg["expected_eligible"]
    assert len(eligible) + sum(exclusions.values()) == cfg["expected_sources"]
    failures = [a for a in eligible if a["failure_type"]]
    score.prior = cfg["prior_strength"]
    for row in failures:
        row["score"], row["pooled"] = score(eligible, row["batch"], row["failure_type"])

    quota = min(cfg["quota"], len(failures))
    def allocated(key):
        return {r["scene"] for r in sorted(failures, key=key)[:quota]}
    def target_error(row):
        return row["arms"][SINGLE].get("target_error_m", math.inf)
    policies = {
        "learned": allocated(lambda a: (-a["score"], target_error(a), a["scene"])),
        "closest_target": allocated(lambda a: (target_error(a), a["scene"])),
        "largest_background": allocated(lambda a: (-a["arms"][SINGLE].get("background_max_m", -math.inf), a["scene"])),
    }
    base = sum(r["arms"][SINGLE]["success"] for r in eligible)
    additions = {k: sum(r["rescue"] for r in failures if r["scene"] in v) for k, v in policies.items()}
    rescues = sum(r["rescue"] for r in failures)
    additions["uniform_expectation"] = quota / len(failures) * rescues
    additions["full_second_arm"] = rescues
    additions["oracle_quota_upper_bound"] = min(quota, rescues)
    brier = {key: statistics.mean((r[key] - r["rescue"]) ** 2 for r in failures) for key in ("score","pooled")}
    loss = {key: statistics.mean(logloss(r[key], r["rescue"]) for r in failures) for key in ("score","pooled")}
    compare = ["closest_target","largest_background"]
    ci = intervals(eligible, [[r["rescue"] * (int(r["scene"] in policies["learned"]) -
                   int(r["scene"] in policies[key])) for r in eligible] for key in compare],
                   cfg["bootstrap_replicates"], cfg["random_seeds"]["bootstrap"])
    by_arm = {}
    radius = read("experiments/new_research/EXPERIMENT_PROTOCOL.json")["optimization"]["max_scene_latent_l2_ae"]
    for name in cfg["archive_arms"]:
        out = [r["arms"][name] for r in eligible]
        why = Counter(tag for a in out for tag in a["failed"])
        def mean(field):
            v = [a[field] for a in out if field in a]
            return statistics.mean(v) if v else None
        by_arm[name] = {"joint": sum(a["success"] for a in out),
                        "target": sum("target" not in a["failed"] and "target_error_m" in a for a in out),
                        "mean_background_max_m": mean("background_max_m"),
                        "mean_max_speed_delta_mps": mean("max_speed_delta_mps"),
                        "mean_max_heading_delta_rad": mean("max_heading_delta_rad"),
                        "mean_max_size_delta_m": mean("max_size_delta_m"),
                        "new_static_collision_scenes": sum(bool(a.get("new_vehicle_collision_pairs")) for a in out),
                        "failure_counts": dict(why),
                        "target_failure_at_radius": sum("target" in a["failed"] and isinstance(a.get("latent_l2"),(int,float)) and
                                a["latent_l2"] >= radius*(1-1e-6) for a in out)}
    gain = additions["learned"] - max(additions[key] for key in compare + ["uniform_expectation"])
    brier_gain = brier["pooled"] - brier["score"]
    decision = "GO" if rescues >= 4 and gain >= 2 and min(c[0] for c in ci)>0 and brier_gain >= .02 else (
        "HOLD" if rescues >= 4 and gain > 0 and brier_gain > 0 else "NO-GO")
    out = {"decision_stage1": decision, "research_direction": "HOLD pending dynamic evidence",
           "stage2_started": False, "eligible": len(eligible), "all_sources": cfg["expected_sources"],
           "exclusions": dict(exclusions), "generation_batches": len(files), "bootstrap_eligible_batches": len({r["batch"] for r in eligible}),
           "failure_count": len(failures), "rescue_count": rescues, "base_success": base,
           "arm_results": by_arm, "quota": quota, "additional_joint_wins": additions, "delta_vs_strongest": gain,
           "brier": brier, "brier_improvement": brier_gain, "log_loss": loss,
           "paired_ci_fraction": dict(zip(compare,ci)), "protocol_sha256": protocol_hash,
           "analysis_sha256": sha(Path(__file__)), "archive_endpoint_sha256": {f.name: sha(f) for f in files},
           "history_reruns": 0, "new_generated_scenes": 0, "new_closed_loop_runs": 0, "confirmation_sources_accessed": 0,
           "not_measured": ["future target event", "TTC/PET", "actual off-road", "mechanism coverage", "wall/GPU costs for archived candidate actions", "true conditional probability in a new population"]}
    json_out(HERE / "summary.json", out)
    json_out(HERE / "failure_cases" / "static_witnesses.json", [{"scene": r["scene"], "batch": r["batch"],
            "single_joint": r["arms"][SINGLE]["success"], "protected_joint": r["arms"][PROTECTED]["success"],
            "direct_static_witness": r["arms"][DIRECT]["success"], "single_failures":r["arms"][SINGLE]["failed"],
            "protected_failures": r["arms"][PROTECTED]["failed"],
            "protected_latent_l2": r["arms"][PROTECTED].get("latent_l2")} for r in eligible
            if not r["arms"][SINGLE]["success"] or not r["arms"][PROTECTED]["success"]])
    with (LOG / "routing_decisions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csvw = csv.writer(f)
        csvw.writerow(["scene","batch","category","rescue","LOBO","pooled","learned","closest_target","largest_background"])
        csvw.writerows([r["scene"],r["batch"],r["failure_type"],r["rescue"],r["score"],r["pooled"],
                        *[r["scene"] in policies[k] for k in policies]] for r in failures)
    print(f"{decision}: rescued={rescues}; quota additions={additions}; Brier={brier}; CI={ci}")

if __name__ == "__main__":
    main()
