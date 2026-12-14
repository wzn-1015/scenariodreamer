"""Paired comparisons on the published local evaluation cohort."""
from collections import defaultdict

from scipy.stats import binomtest

import bounded_audit
from bounded_audit import F, SOURCE, dump, key, load, main as audit, np, plan, sha, table
from bounded_motion import arms, motion


def main():
    mass_dir = F.parent / "mass_gated_eval"
    mass_protocol = load(mass_dir / "protocol.json")
    for protocol in (plan, mass_protocol):
        for source, fingerprint in protocol["files"].items():
            assert sha(F.joinpath(source)) == fingerprint, source
    audit()
    legacy = load(SOURCE / "all_runs.json")
    new = load(F / "all_runs.json")
    assert len(new) == len(plan["jobs"]) == 70
    bounded_audit.F = mass_dir
    bounded_audit.plan = mass_protocol
    try:
        audit()
    finally:
        bounded_audit.F, bounded_audit.plan = F, plan
    mass = load(mass_dir / "all_runs.json")
    assert len(mass) == 35
    table(F / "new_runs.csv", new + mass)
    cohort_by_arm = defaultdict(dict)
    for row in legacy + new + mass:
        assert row["measured"] and row["status"] == "completed" and not row["eval_error"]
        cohort_by_arm[row["arm"]][row["sid"]] = row

    identifiers = list(cohort_by_arm["native"])
    for arm in arms:
        assert set(identifiers) == set(cohort_by_arm[arm])
        for sid in identifiers:
            assert cohort_by_arm[arm][sid]["initial_hash"] == cohort_by_arm["native"][sid]["initial_hash"]

    endpoints = ("hit", "confirmed_hit", "low_ttc", "event_yield", "valid_yield", "other", "kin", "both_edges")
    summary = []
    for arm in arms:
        rows = cohort_by_arm[arm].values()
        summary.append(dict(arm=arm, n=len(rows), steps=sum(x["steps"] for x in rows),
                            **{k: sum(bool(row[k]) for row in rows) for k in endpoints},
                            road_unknown=sum(x["road"] is None for x in rows),
                            road_flag=sum(x["road"] is True for x in rows)))

    rng = np.random.default_rng(261214)
    n = len(identifiers)
    samples = rng.integers(0, n, size=(20000, n))
    comparisons = []
    for method in ("bounded_adaptive", "mass_gated_adaptive"):
        for baseline in ("native", "route", "long", "extend", "bounded_fixed"):
            for metric in endpoints:
                difference = np.array([int(bool(cohort_by_arm[method][sid][metric]))
                                       - int(bool(cohort_by_arm[baseline][sid][metric]))
                                       for sid in identifiers])
                gained = int((difference > 0).sum())
                lost = int((difference < 0).sum())
                bounds = np.percentile(difference[samples].mean(axis=1) * 100, (2.5, 97.5))
                comparisons.append(dict(method=method, baseline=baseline, metric=metric, gained=gained,
                                        lost=lost, difference_pp=float(difference.mean() * 100),
                                        lo=float(bounds[0]), hi=float(bounds[1]),
                                        p=binomtest(gained, gained + lost).pvalue if gained + lost else 1.))
    adjust = 0.0
    for i, row in enumerate(sorted(comparisons, key=lambda q: q["p"])):
        adjust = max(adjust, min(1., (len(comparisons) - i) * row["p"]))
        row["holm"] = adjust

    motion()
    diagnostics = {}
    for arm in ("bounded_adaptive", "bounded_fixed", "mass_gated_adaptive"):
        directory = mass_dir if arm == "mass_gated_adaptive" else F
        rows = [load(directory / "diag" / (key(row) + ".json"))["bounded"] for row in cohort_by_arm[arm].values()]
        steps = [step for row in rows for step in row]
        assert len(steps) > 0
        assert max(x["kl"] for x in steps) <= .22000001
        diagnostics[arm] = dict(guided_windows=sum(bool(row) for row in rows),
                                guided_steps=len(steps), applied_steps=sum(x.get("applied", True) for x in steps), changed_steps=sum(x["changed"] for x in steps),
                                mean_conditional_kl=float(np.mean([x["kl"] for x in steps])),
                                p50_prior_mass=float(np.median([x["retained_mass"] for x in steps])),
                                p05_prior_mass=float(np.percentile([x["retained_mass"] for x in steps], 5)),
                                mean_desired_accel=float(np.mean([x["desired_acceleration"] for x in steps])),
                                mean_selected_accel=float(np.mean([x["selected_acceleration"] for x in steps])))
    table(F / "summary.csv", summary)
    table(F / "paired.csv", comparisons)
    dump(F / "summary.json", dict(summary=summary, diagnostics=diagnostics))
    print(summary)
    print(diagnostics)


if __name__ == "__main__":
    main()


