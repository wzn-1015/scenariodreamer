from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "bounded_eval"
MASS = ROOT / "mass_gated_eval"
SCRIPT_NAMES = (
    "bounded_lead.py", "bounded_run.py", "bounded_audit.py", "bounded_stats.py",
    "bounded_common.py", "bounded_motion.py", "bounded_plot.py", "mass_gated_lead.py",
    "mass_gated_run.py", "package_bounded.py",
)


def archive(path, files):
    with ZipFile(path, "w", ZIP_DEFLATED) as package:
        for file in files:
            package.write(file, arcname=file.relative_to(ROOT))
    with ZipFile(path) as package:
        assert package.testzip() is None


def main():
    reports = [f for f in RESULT.iterdir() if f.suffix in {".json", ".csv", ".md", ".pdf", ".png"}]
    scripts = [ROOT / name for name in SCRIPT_NAMES]
    manifests = [RESULT / "logs" / "runtime.json", MASS / "logs" / "runtime.json",
                 MASS / "protocol.json", ROOT / "fresh_eval" / "design.json",
                 ROOT / "fresh_eval" / "cohort.json"]
    archive(RESULT / "results.zip", reports + scripts + manifests)
    traces = []
    for directory in (RESULT, MASS):
        rollouts = sorted((directory / "trajectories" / "smoke").glob("*.npz"))
        traces.extend(path for trace in rollouts for path in (trace, trace.with_suffix(".json")))
        traces.extend(sorted((directory / "diag").glob("*.json")))
    assert len(traces) == 315
    archive(RESULT / "traces_105.zip", traces)


if __name__ == "__main__":
    main()
