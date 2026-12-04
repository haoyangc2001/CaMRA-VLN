"""Replay a registered batch through the NC-015 adapter and score saved replies."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from .actions import parse_action
from .navila_inference import (
    FRAME_COUNT, MODEL_ID, MODEL_REVISION, UPSTREAM_REVISION,
    NaVILA, assess_reply, load_window, verify_weights,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def motion(action):
    return action["action"], action["distance_m"], action["angle_rad"]


def score(case, reply):
    from dataclasses import asdict

    options = [
        motion(asdict(parse_action(raw, task_id="NC-016", request_id=case["id"])))
        for raw in case["allowed"]
    ]
    valid = reply["status"] == "valid"
    actual = motion(reply["parsed_action"]) if valid else None
    direction = valid and actual[0] in {option[0] for option in options}
    magnitude = actual in options if direction and actual[0] != "stop" else None
    stop = valid and ((actual[0] == "stop") == (case["state"] == "arrived"))
    return {
        "valid": valid, "direction": direction, "magnitude_given_direction": magnitude,
        "stop_decision": stop, "allowed": actual in options,
    }


def summarize(rows, gate):
    groups = defaultdict(list)
    for row in rows:
        groups[row["language"]].append(row)
    summaries = {}
    for language, group in groups.items():
        direction = {
            state: sum(row["score"]["direction"] for row in group if row["state"] == state)
            for state in ("visible", "temporarily_hidden", "arrived")
        }
        durations = [row["inference"]["seconds"] for row in group if "inference" in row]
        counts = {
            key: sum(row["score"][key] is True for row in group)
            for key in ("valid", "direction", "magnitude_given_direction", "stop_decision", "allowed")
        }
        summaries[language] = {
            "total": len(group), "counts": counts, "direction_by_state": direction,
            "magnitude_denominator": sum(row["score"]["magnitude_given_direction"] is not None for row in group),
            "valid_rate": counts["valid"] / len(group),
            "median_inference_s": statistics.median(durations) if durations else None,
            "max_inference_s": max(durations, default=None),
        }
    primary = summaries[gate["language"]]
    checks = {
        "format": primary["valid_rate"] >= gate["required_format_rate"],
        "stop": primary["counts"]["stop_decision"] / primary["total"] >= gate["required_stop_rate"],
        "visible_direction": primary["direction_by_state"]["visible"] >= gate["min_visible_direction"],
        "hidden_direction": primary["direction_by_state"]["temporarily_hidden"] >= gate["min_hidden_direction"],
        "allowed_total": primary["counts"]["allowed"] >= gate["min_allowed_total"],
    }
    return {"by_language": summaries, "gate_checks": checks, "passed": all(checks.values())}


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    data = json.loads(args.registry.read_text())
    if data["schema"] != "navila-offline-v1":
        parser.error("expected navila-offline-v1")
    manifest_hashes = {key: sha256(Path(path)) for key, path in data["manifests"].items()}
    verify_weights(args.weights)
    model = NaVILA(args.weights.resolve())

    rows = []
    for case in data["samples"]:
        row = dict(case)
        try:
            manifest = Path(data["manifests"][case["source"]])
            frames = load_window(manifest, case["frame_id"])
            images = []
            for frame in frames:
                with Image.open(frame.path) as image:
                    if image.mode != "RGB" or image.size != (512, 512):
                        raise ValueError(f"unexpected Isaac RGB image: {frame.path}")
                    images.append(image.copy())
            row["frame_ids"] = [None] * (FRAME_COUNT - len(frames)) + [item.frame_id for item in frames]
            row["frame_sha256"] = [sha256(frame.path) for frame in frames]
            raw, answer, stats = model.infer(images, case["instruction"])
            row["raw_decoded_text"] = raw
            row["inference"] = stats
            row["reply"] = assess_reply(
                answer, task_id="NC-016", request_id=case["id"], frame_id=case["frame_id"],
                finished_s=stats["finished_monotonic_s"], deadline_s=None,
            )
        except Exception as error:
            row["reply"] = {"status": "infrastructure_error", "reason": f"{type(error).__name__}: {error}"}
        row["score"] = score(case, row["reply"])
        (args.output / f'{case["id"]}.json').write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        rows.append(row)
        print(case["id"], row["reply"], flush=True)
    report = {
        "model": MODEL_ID, "revision": MODEL_REVISION, "upstream": UPSTREAM_REVISION,
        "registry_sha256": sha256(args.registry), "manifest_sha256": manifest_hashes,
        "load": model.load_stats,
        **summarize(rows, data["gate"]),
        "samples": rows,
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
