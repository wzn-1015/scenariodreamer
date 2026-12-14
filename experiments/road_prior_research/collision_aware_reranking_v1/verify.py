"""Check identity and completeness of the resulting native cache and deliverables."""

from collections import Counter
import ast
import re

import numpy as np
from PIL import Image

from trace import OUT, load, save


def main():
    protocol = load(OUT / "EXPERIMENT_PROTOCOL.json")
    summary = load(OUT / "summary.json")
    completion = load(OUT / "completion.json")
    selected = protocol["selection"]["selected"]
    assert len(selected) == len({w["scenario_id"] for w in selected}) == 64
    assert Counter(w["partition"] for w in selected) == {"tuning": 16, "development_evaluation": 48}
    count = 0
    for w in selected:
        sid = w["scenario_id"]
        base = OUT / "candidate_cache" / sid
        sha = set()
        assert (base / "observed.json").is_file()
        for seed in protocol["seeds"]:
            x = load(base / f"{seed}.json")
            assert (x["ordinal"], x["scenario_id"], x["seed"]) == (w["ordinal"], sid, seed)
            sha.add(x["condition_sha256"])
            assert [c["index"] for c in x["candidates"]] == list(range(protocol["K"]))
            for candidate in x["candidates"]:
                a = np.asarray(candidate["all_native_agent_states"])
                assert len(a) == len(candidate["classes"]) == len(np.unique(a, axis=0)) and np.isfinite(a).all()
                assert len(candidate["metrics"]["collision_pairs"]) == candidate["metrics"]["collision_pair_count"]
                count += 1
        assert len(sha) == 1
    assert count == summary["candidate_count"] == completion["generated_candidates"] == 768
    assert summary["heldout_development_windows"] == completion["evaluation_windows"] == 48
    for failure in load(OUT / "failure_cases" / "index_full.json"):
        assert (OUT / failure["retained_candidate_file"]).is_file()
    for name in completion["deliverables"]:
        f = OUT / name
        assert f.is_dir() if name.endswith("/") else f.stat().st_size > 0
    for f in (OUT / "figures").glob("*.png"):
        with Image.open(f) as image:
            image.verify()
    for f in OUT.glob("*.py"):
        ast.parse(f.read_text(encoding="utf-8"))
    for f in OUT.glob("*.md"):
        for rel in re.findall(r"\]\(([^ )]+)\)", f.read_text(encoding="utf-8")):
            assert (f.parent / rel).exists(), (f.name, rel)
    save(OUT / "logs" / "deliverable_verification.json", {"windows": len(selected), "candidates_verified": count,
         "complete_pools_verified": len(selected) * len(protocol["seeds"]), "partitions_verified": True,
         "html_and_figures_present": True, "failure_references_valid": True})


if __name__ == "__main__":
    main()
