"""Plan one official validation shard and ingest WOMD Scenario TFRecords offline."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from google.protobuf import descriptor_pb2, descriptor_pool, json_format, message_factory
from google.protobuf.message import DecodeError


HERE = Path(__file__).resolve().parent
DATA_ROOT = Path("D:/datasets/waymo_motion_v1_1_0")
VERSION = "1.1.0"
BUCKET = "waymo_open_dataset_motion_v_1_1_0"
PREFIX = "uncompressed/scenario/validation/"
SHARD = re.compile(r"validation\.tfrecord-(\d{5})-of-00150")
STATE_FIELDS = ("center_x", "center_y", "heading", "length", "width", "velocity_x", "velocity_y")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stable_hash(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def protected_shards():
    registry = load_json(HERE.parent / "confirmation_protocol.json")
    names = registry["real_reference_names"]
    assert hashlib.sha256(json.dumps(names).encode()).hexdigest() == registry["reference_sha256"]
    shards = {name.split("_", maxsplit=1)[0] for name in names}
    return {s for s in shards if SHARD.fullmatch(s)}


def checked_shard_name(name, protected):
    match = SHARD.fullmatch(name)
    if match is None or int(match.group(1)) >= 150:
        raise ValueError(f"Expected a v1.1.0 validation Scenario shard filename, got {name}")
    if name in protected:
        raise ValueError(f"Shard excluded by sealed reference metadata: {name}")


def listed_objects(listing):
    """Accept gcloud ls JSON (including nested metadata) or the GCS list response."""
    root = listing
    if isinstance(root, dict):
        root = [root] if "name" in root or "url" in root else root.get("items", [])
    for item in root:
        metadata = item.get("metadata", item)
        name = metadata.get("name") or item.get("url")
        if not isinstance(name, str):
            continue
        object_name = name.removeprefix(f"gs://{BUCKET}/")
        if metadata.get("bucket", BUCKET) != BUCKET or not object_name.startswith(PREFIX):
            continue
        shard = object_name[len(PREFIX):]
        if not SHARD.fullmatch(shard) or int(SHARD.fullmatch(shard).group(1)) >= 150:
            continue
        bytes_count = int(metadata["size"])
        if bytes_count <= 0:
            continue
        yield {
            "shard": shard, "uri": f"gs://{BUCKET}/{object_name}",
            "bytes": bytes_count, "generation": metadata.get("generation"),
            "gcs_crc32c": metadata.get("crc32c"), "gcs_md5": metadata.get("md5Hash"),
        }


def plan(args):
    excluded = protected_shards()
    rows = list(listed_objects(load_json(args.listing)))
    all_shards = {r["shard"]: r for r in rows}
    if not all_shards or len(all_shards) != len(rows):
        raise ValueError("Expected unique live objects under the official validation Scenario prefix")
    fetched = set(args.already_downloaded)
    for name in fetched:
        checked_shard_name(name, excluded)
    eligible = sorted((r for r in all_shards.values() if r["shard"] not in excluded and r["shard"] not in fetched),
                      key=lambda row: (row["bytes"], row["shard"]))
    if not eligible:
        raise ValueError("No eligible new validation shard in the official listing")
    write_new(args.output, {
        "version": VERSION, "split": "validation", "format": "Scenario proto TFRecord",
        "listed": len(all_shards), "complete_validation_listing": len(all_shards) == 150, "protected": len(excluded),
        "objects": sorted(all_shards.values(), key=lambda row: row["shard"]),
        "eligible_count": len(eligible), "next_one": eligible[0],
    })
    print(json.dumps(eligible[0], indent=2))


def scenario_class():
    descriptor = descriptor_pb2.FileDescriptorSet.FromString((HERE / "schema/scenario.desc").read_bytes())
    pool = descriptor_pool.DescriptorPool()
    for proto in descriptor.file:
        pool.Add(proto)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("waymo.open_dataset.Scenario"))


def crc_table():
    result = []
    for code in range(256):
        for _ in range(8):
            code = (code >> 1) ^ (0x82F63B78 if code & 1 else 0)
        result.append(code)
    return tuple(result)


CRC_TABLE = crc_table()


def crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc = CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc(data):
    value = crc32c(data)
    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def records(stream):
    """Verify TFRecord framing with Castagnoli CRC32C."""
    index = 0
    while header := stream.read(12):
        if len(header) != 12:
            raise ValueError(f"TFRecord {index}: truncated header")
        length, head_crc = struct.unpack("<QI", header)
        if head_crc != masked_crc(header[:8]) or length == 0 or length > (128 << 20):
            raise ValueError(f"TFRecord {index}: invalid length or length CRC32C")
        payload = stream.read(length)
        check = stream.read(4)
        if len(payload) != length or len(check) != 4 or struct.unpack("<I", check)[0] != masked_crc(payload):
            raise ValueError(f"TFRecord {index}: invalid or truncated payload CRC32C")
        yield index, payload
        index += 1


def serialize(message):
    return json_format.MessageToDict(message, preserving_proto_field_name=True)


def finite_state(state, fields):
    return all(state.HasField(field) and math.isfinite(getattr(state, field)) for field in fields)


def usable_polyline(points):
    if len(points) < 2 or not all(finite_state(p, ("x", "y")) for p in points):
        return False
    return any(p.x != points[0].x or p.y != points[0].y for p in points[1:])


def map_and_tracks(scenario):
    field_counts = Counter()
    boundary_kinds = Counter()
    geometry = []
    polylines = {}
    lanes = {}
    typed_boundary_ids = set()
    feature_ids = Counter(f.id for f in scenario.map_features if f.HasField("id"))
    for feature in scenario.map_features:
        kind = feature.WhichOneof("feature_data")
        if kind is None:
            continue
        field_counts[kind] += 1
        data = getattr(feature, kind)
        fields = data.DESCRIPTOR.fields_by_name
        for geometry_key in ("polyline", "polygon", "position"):
            if geometry_key not in fields:
                continue
            geometry_field = fields[geometry_key]
            repeated = geometry_field.label == descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
            points = (list(getattr(data, geometry_key)) if repeated else
                      [getattr(data, geometry_key)] if data.HasField(geometry_key) else [])
            coords = [serialize(p) for p in points]
            if coords:
                geometry.append([kind, geometry_key, coords])
            if (geometry_key == "polyline" and feature.HasField("id") and feature_ids[feature.id] == 1
                    and usable_polyline(points)):
                polylines[feature.id] = kind
                if kind == "lane":
                    lanes[feature.id] = data
                if kind in {"road_edge", "road_line"} and data.HasField("type") and data.type != 0:
                    typed_boundary_ids.add(feature.id)
        if kind in {"road_edge", "road_line"} and data.HasField("type"):
            boundary_kinds[f"{kind}/{serialize(data)['type']}"] += 1
    lane_with_sides = lane_shared_span = lane_typed_shared_span = 0
    boundaries = Counter()
    for lane in lanes.values():
        spans, typed_spans = defaultdict(list), defaultdict(list)
        for side in ("left_boundaries", "right_boundaries"):
            boundaries[f"lanes_declaring_{side}"] += bool(getattr(lane, side))
            for boundary in getattr(lane, side):
                boundaries[side] += 1
                has_indices = all(boundary.HasField(field) for field in ("lane_start_index", "lane_end_index"))
                valid_span = has_indices and 0 <= boundary.lane_start_index <= boundary.lane_end_index < len(lane.polyline)
                if (valid_span and boundary.HasField("boundary_feature_id") and
                        polylines.get(boundary.boundary_feature_id) in {"road_line", "road_edge"}):
                    boundaries[f"resolved_{side}"] += 1
                    interval = (boundary.lane_start_index, boundary.lane_end_index)
                    spans[side].append(interval)
                    if boundary.boundary_feature_id in typed_boundary_ids:
                        boundaries[f"typed_resolved_{side}"] += 1
                        typed_spans[side].append(interval)
                if boundary.HasField("boundary_type"):
                    boundaries[f"explicit_type_{side}"] += 1
                    boundary_kinds[f"lane_span/{serialize(boundary)['boundary_type']}"] += 1
            boundaries[f"lanes_resolving_{side}"] += bool(spans[side])
        lane_with_sides += bool(spans["left_boundaries"] and spans["right_boundaries"])
        lane_shared_span += any(max(a, c) < min(b, d)
                                for a, b in spans["left_boundaries"] for c, d in spans["right_boundaries"])
        lane_typed_shared_span += any(max(a, c) < min(b, d)
                                      for a, b in typed_spans["left_boundaries"]
                                      for c, d in typed_spans["right_boundaries"])
        boundaries["entry_lanes"] += len(lane.entry_lanes)
        boundaries["exit_lanes"] += len(lane.exit_lanes)
        boundaries["resolved_entry_lanes"] += sum(item in lanes for item in lane.entry_lanes)
        boundaries["resolved_exit_lanes"] += sum(item in lanes for item in lane.exit_lanes)
        boundaries["lanes_declaring_entry_or_exit"] += bool(lane.entry_lanes or lane.exit_lanes)
    vehicles = [t for t in scenario.tracks if t.HasField("object_type") and t.object_type == 1]
    clock = list(scenario.timestamps_seconds)
    valid_clock = len(clock) >= 2 and all(math.isfinite(t) for t in clock) and all(b > a for a, b in zip(clock, clock[1:]))
    sizes = [sum(s.HasField("valid") and s.valid for s in t.states) for t in vehicles]
    coverage = Counter()
    for t in vehicles:
        for s in t.states:
            coverage["state_slots"] += 1
            coverage["valid_flag_present"] += s.HasField("valid")
            if s.valid:
                coverage["valid_states"] += 1
                for field in (*STATE_FIELDS, "center_z", "height"):
                    coverage[field] += finite_state(s, (field,))
                coverage["position_xy"] += finite_state(s, ("center_x", "center_y"))
                coverage["velocity_xy"] += finite_state(s, ("velocity_x", "velocity_y"))
                coverage["size_lw_positive"] += finite_state(s, ("length", "width")) and s.length > 0 and s.width > 0
                coverage["incomplete_valid_states"] += not finite_state(s, STATE_FIELDS) or s.length <= 0 or s.width <= 0
    state_problems = coverage["incomplete_valid_states"]
    valid_tracks = valid_clock and bool(vehicles) and max(sizes, default=0) >= 2 and state_problems == 0 and all(
        len(t.states) == len(clock) and t.HasField("id") for t in vehicles) and len({t.id for t in vehicles}) == len(vehicles)
    track_values = [serialize(t) for t in scenario.tracks]
    return {
        "map_geometry_sha256": stable_hash(sorted(geometry, key=stable_hash)),
        "trajectory_sha256": stable_hash(sorted(track_values, key=stable_hash)),
        "time_window": [clock[0], clock[-1]] if valid_clock else None,
        "timestamps": len(clock), "current_time_index": scenario.current_time_index if scenario.HasField("current_time_index") else None,
        "tracks": len(scenario.tracks), "vehicles": len(vehicles),
        "vehicles_with_two_valid_states": sum(n >= 2 for n in sizes),
        "vehicle_valid_state_field_errors": state_problems,
        "vehicle_state_coverage": dict(coverage),
        "tracks_with_object_type_field": sum(t.HasField("object_type") for t in scenario.tracks),
        "usable_lanes": len(lanes),
        "map_feature_counts": dict(field_counts), "boundary_types": dict(boundary_kinds),
        "boundary_references": dict(boundaries),
        "lanes_with_resolvable_both_sides": lane_with_sides,
        "lanes_with_shared_bilateral_span": lane_shared_span,
        "lanes_with_typed_shared_bilateral_span": lane_typed_shared_span,
        "dynamic_map_states": len(scenario.dynamic_map_states),
        "map_and_vehicle_tracks_complete": bool(lanes and valid_tracks),
        "boundary_pilot_ready": bool(lane_typed_shared_span and valid_tracks and
                                     coverage["valid_flag_present"] == coverage["state_slots"]),
    }, vehicles


def moving_fragments(vehicles):
    """Map five-frame moving fingerprints to vehicle IDs and ordinal offsets."""
    result = defaultdict(list)
    for track in vehicles:
        points = [
            tuple(round(getattr(s, k), 2) for k in ("center_x", "center_y", "heading"))
            if s.valid and finite_state(s, ("center_x", "center_y", "heading")) else None
            for s in track.states
        ]
        for i in range(len(points) - 4):
            part = points[i:i+5]
            if None in part or math.dist(part[0][:2], part[-1][:2]) < 1.5:
                continue
            key = stable_hash(part)
            result[key].append((track.id, i))
    return result


class OverlapIndex:
    def __init__(self):
        self.exact = {}
        self.fragments = defaultdict(list)
        self.maps = defaultdict(list)

    def compare(self, row, fragments):
        for key in ("scenario_id", "raw_sha256", "trajectory_sha256"):
            if key == "trajectory_sha256" and row["tracks"] == 0:
                continue
            if row[key] in self.exact:
                return key, self.exact[row[key]]
        matches = defaultdict(set)
        for key, triples in fragments.items():
            for tid, start in triples:
                for source, other_tid, other_start in self.fragments.get(key, []):
                    matches[(source, start - other_start)].add((tid, other_tid))
        for (source, _), track_pairs in sorted(matches.items()):
            if len({a for a, _ in track_pairs}) >= 2 and len({b for _, b in track_pairs}) >= 2:
                return "two_moving_trajectories_consistent_frame_offset", source
        return None

    def remember(self, row, fragments):
        source = row["record_id"]
        for key in ("scenario_id", "raw_sha256", "trajectory_sha256"):
            if key == "trajectory_sha256" and row["tracks"] == 0:
                continue
            self.exact.setdefault(row[key], source)
        self.maps[row["map_geometry_sha256"]].append(source)
        for key, triples in fragments.items():
            self.fragments[key].extend((source, track, start) for track, start in triples)


def ingest(args):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,60}", args.run_id):
        raise ValueError("Invalid run ID")
    exclude = protected_shards()
    expected_folder = (DATA_ROOT / "validation").resolve()
    shards = [p.resolve(strict=True) for p in args.shards]
    if len(shards) != len(set(shards)):
        raise ValueError("Duplicate shard paths")
    if args.plan:
        cloud = load_json(args.plan)
        if cloud.get("version") != VERSION or cloud.get("split") != "validation":
            raise ValueError("Expected a v1.1.0 validation plan")
        registered = {r["shard"]: r for r in cloud["objects"]}
    else:
        if len(shards) != 1 or args.browser_source != f"gs://{BUCKET}/{PREFIX}{shards[0].name}":
            raise ValueError("Browser mode expects one file and its exact official gs:// object URI")
        registered = {shards[0].name: {"shard": shards[0].name, "uri": args.browser_source,
                                     "bytes": shards[0].stat().st_size, "cloud_size_verified": False,
                                     "provenance": "user-identified official browser download"}}
    for p in shards:
        checked_shard_name(p.name, exclude)
        spec = registered.get(p.name)
        if p.parent != expected_folder or spec is None or spec["uri"] != f"gs://{BUCKET}/{PREFIX}{p.name}":
            raise ValueError(f"Source not an official listed validation shard in {expected_folder}: {p}")
        if p.stat().st_size != spec["bytes"]:
            raise ValueError(f"Size mismatch for {p.name}. Verify the local file against Cloud Storage.")
    history_path = HERE.parent / "same_map_boundary_v1/logs/historical_ordinal_proxies.txt"
    history = set(history_path.read_text(encoding="utf-8").splitlines())
    out = (DATA_ROOT / "derived" / args.run_id).resolve()
    if not out.is_relative_to(DATA_ROOT.resolve()) or out == DATA_ROOT.resolve():
        raise ValueError("Export root resolves outside the intended dataset directory")
    evidence = HERE / "runs" / args.run_id
    if out.exists() or evidence.exists():
        raise FileExistsError("Choose a new run ID to preserve existing results")
    out.mkdir(parents=True, exist_ok=False)
    evidence.mkdir(parents=True, exist_ok=False)
    scenario_type = scenario_class()
    index = OverlapIndex()
    rows, errors = [], []
    skipped_history = 0
    terminated_early = False
    for path in shards:
        if len(rows) + len(errors) >= args.limit:
            break
        try:
            with path.open("rb") as stream:
                for ordinal, payload in records(stream):
                    source = f"{path.name}_{ordinal}"
                    if source in history:
                        skipped_history += 1
                        continue
                    record = scenario_type()
                    digest = hashlib.sha256(payload).hexdigest()
                    try:
                        record.ParseFromString(payload)
                        if not (record.HasField("scenario_id") and record.scenario_id and record.timestamps_seconds):
                            raise ValueError("Missing Scenario ID or timestamp grid. Check proto format.")
                        detail, vehicles = map_and_tracks(record)
                        row = {
                            "version": VERSION, "split": "validation", "shard": path.name,
                            "record_index": ordinal, "record_id": source, "scenario_id": record.scenario_id,
                            "raw_sha256": digest, "parent_log_id": None, **detail,
                        }
                        fragments = moving_fragments(vehicles) if row["map_and_vehicle_tracks_complete"] else {}
                        overlap = index.compare(row, fragments)
                        row["passes_duplicate_window_check"] = overlap is None
                        row["overlap_detection"] = list(overlap) if overlap else None
                        index.remember(row, fragments)
                        if not overlap and row["boundary_pilot_ready"]:
                            # Full public proto JSON preserves typed maps, object tracks, validity and signals.
                            dest = out / f"{path.name}_{ordinal:06d}.scenario.json.gz"
                            content = json.dumps(serialize(record), ensure_ascii=False, allow_nan=False).encode("utf-8")
                            with dest.open("xb") as output:
                                output.write(gzip.compress(content, compresslevel=5))
                            row["derived_path"] = str(dest)
                        rows.append(row)
                    except (DecodeError, ValueError) as error:
                        errors.append({"record": source, "raw_sha256": digest, "error": str(error)})
                        if args.fail_fast:
                            print(f"{source}: {error}", flush=True)
                            terminated_early = True
                            break
                    if len(rows) + len(errors) >= args.limit:
                        break
        except (OSError, ValueError) as error:
            errors.append({"shard": path.name, "error": str(error)})
            terminated_early = True
        if terminated_early:
            break
    accepted = sum("derived_path" in row for row in rows)
    feature_totals, boundary_type_totals = Counter(), Counter()
    for row in rows:
        feature_totals.update(row["map_feature_counts"])
        boundary_type_totals.update(row["boundary_types"])
    data = {
        "version": VERSION, "parsed": len(rows), "parse_errors": len(errors), "skipped_historical_ordinals": skipped_history,
        "map_and_vehicle_tracks_complete": sum(r["map_and_vehicle_tracks_complete"] for r in rows),
        "passes_duplicate_window_check": sum(r["passes_duplicate_window_check"] for r in rows),
        "boundary_ready_unique_exported": accepted,
        "shards": [{**registered[p.name], "local_path": str(p)} for p in shards],
        "map_feature_totals": dict(feature_totals), "boundary_type_totals": dict(boundary_type_totals),
        "map_groups": dict(index.maps), "parent_log_independence": "unverified",
        "status": "stopped_on_first_error" if terminated_early else "ready_for_manual_map_review" if accepted >= 64 else "fewer_than_64",
        "records": rows, "errors": errors,
    }
    write_new(evidence / "RECORD_MANIFEST.json", data)
    print(json.dumps({k: data[k] for k in ("parsed", "parse_errors", "boundary_ready_unique_exported", "status")}))
    if terminated_early:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("plan")
    a.add_argument("--listing", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--already-downloaded", action="append", default=[])
    b = commands.add_parser("ingest")
    b.add_argument("--shards", type=Path, nargs="+", required=True)
    origins = b.add_mutually_exclusive_group(required=True)
    origins.add_argument("--plan", type=Path)
    origins.add_argument("--browser-source")
    b.add_argument("--run-id", required=True)
    b.add_argument("--limit", type=int, choices=range(1, 129), default=128, metavar="[1-128]")
    b.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    {"plan": plan, "ingest": ingest}[args.command](args)


if __name__ == "__main__":
    main()
