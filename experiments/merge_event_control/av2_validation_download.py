"""Freeze and cache a bounded slice of public Argoverse 2 validation records."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree


ENDPOINT = "https://s3.amazonaws.com/argoverse"
PREFIX = "datasets/av2/motion-forecasting/val/"


def fetch(url):
    for attempt in range(5):
        try:
            with urlopen(url, timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def save(path, content):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_bytes(content)
    partial.replace(path)


def collect_ids(after, count, prefix=PREFIX):
    ids = []
    while len(ids) < count:
        settings = {"list-type": "2", "prefix": prefix, "delimiter": "/",
                    "max-keys": min(1000, count - len(ids))}
        if after:
            settings["start-after"] = f"{prefix}{after}/"
        listing = ElementTree.fromstring(fetch(f"{ENDPOINT}?{urlencode(settings)}"))
        page = [entry.text.rstrip("/").split("/")[-1] for entry in listing.findall("{*}CommonPrefixes/{*}Prefix")]
        if not page or page != sorted(set(page)) or page[0] <= after:
            raise RuntimeError("S3 listing did not advance through distinct scenario IDs")
        ids.extend(page)
        after = page[-1]
    return ids


def download(cache, scene, prefix=PREFIX):
    folder = cache / scene
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in (f"log_map_archive_{scene}.json", f"scenario_{scene}.parquet"):
        target = folder / name
        if not target.is_file():
            save(target, fetch(f"{ENDPOINT}/{prefix}{scene}/{name}"))
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    return scene, hashes


def run(cache, pilot, output, count, *, split="val"):
    after = json.loads(pilot.read_text(encoding="utf-8"))[-1]
    prefix = f"datasets/av2/motion-forecasting/{split}/"
    manifest = output / "av2_validation_ids.json"
    if not manifest.is_file():
        save(manifest, json.dumps(collect_ids(after, count, prefix), indent=2).encode("utf-8"))
    ids = json.loads(manifest.read_text(encoding="utf-8"))
    if len(ids) != count or ids != sorted(set(ids)) or ids[0] <= after:
        raise ValueError("Frozen manifest does not match the requested validation slice")
    hashes = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {pool.submit(download, cache, scene, prefix): scene for scene in ids}
        for job in as_completed(jobs):
            try:
                scene, digest = job.result()
            except OSError as error:
                errors[jobs[job]] = str(error)
                continue
            hashes[scene] = digest
            if len(hashes) % 128 == 0 or len(hashes) == len(ids):
                print(f"Cached {len(hashes)}/{len(ids)} scenes", flush=True)
    if errors:
        save(output / "download_errors.json", json.dumps(errors, indent=2, sort_keys=True).encode("utf-8"))
        raise OSError(f"Could not finish {len(errors)} of {len(ids)} scenarios; re-run to resume")
    ordered = {scene: hashes[scene] for scene in ids}
    save(output / "av2_validation_hashes.json", json.dumps(ordered, indent=2).encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--split", choices=("val", "train"), default="val")
    args = parser.parse_args()
    if not 1 <= args.count <= 4096:
        parser.error("--count must be between 1 and 4096")
    run(args.cache, args.pilot, args.output, args.count, split=args.split)
