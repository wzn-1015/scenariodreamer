"""Record checkpoint, shared replay code and installed versions for reproduction."""

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timezone

import torch


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    "checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt",
    "metadata/k_disks_vocab_384_10Hz_seed42.pkl",
    "simulator.py",
    "models/ctrl_sim.py",
    "datasets/waymo/dataset_ctrl_sim.py",
    "policies/idm_policy.py",
    "utils/k_disks_helpers.py",
    "utils/collision_helpers.py",
    "runs/baseline_20261201/reproduce.py",
    "experiments/route_headway_pilot/run.py",
)
PACKAGES = ("torch", "numpy", "scipy", "pandas", "pyarrow", "hydra-core", "omegaconf", "networkx", "matplotlib")


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def package_versions():
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def collect():
    config_files = sorted((ROOT / "cfgs").rglob("*.yaml"))
    files = [*(ROOT / item for item in ARTIFACTS), *config_files]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return {"captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Observation of current files and interpreter; not a historical attestation for running jobs.",
            "git_head": git.stdout.strip(), "platform": platform.system(), "python": platform.python_version(),
            "packages": package_versions(), "torch_cuda_build": torch.version.cuda,
            "files": {path.relative_to(ROOT).as_posix(): file_digest(path) for path in files}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = collect()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Recorded {len(report['files'])} file hashes")
