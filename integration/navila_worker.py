"""Serve live navigation requests using the isolated NaVILA environment."""

import argparse
import json
from pathlib import Path
import sys
import time

from PIL import Image

from .navila_inference import (
    FRAME_COUNT, MAX_NEW_TOKENS, MODEL_ID, MODEL_REVISION, UPSTREAM_REVISION,
    WEIGHT_SHA256, NaVILA, assess_reply, load_window, verify_weights,
)
from .navila_lora import load_verified_adapter


def publish(path, payload):
    """Make a complete JSON message visible to the other process."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def serve(weights, exchange, gpu_count=1, *, lora=None):
    verify_weights(weights)
    model = NaVILA(weights, gpu_count=gpu_count)
    adapter = load_verified_adapter(model, lora) if lora is not None else None
    publish(exchange / "ready.json", {
        "repo": MODEL_ID, "revision": MODEL_REVISION, "upstream": UPSTREAM_REVISION,
        "weights": str(weights), "weight_sha256": WEIGHT_SHA256, "template": "llama_3",
        "max_new_tokens": MAX_NEW_TOKENS, "python": sys.executable,
        "gpu": model.torch.cuda.get_device_name(model.device),
        "cuda": model.torch.version.cuda, "load": model.load_stats,
        **({"lora": adapter} if adapter else {}),
    })
    sequence = 1
    while True:
        path = exchange / f"{sequence:04d}-request.json"
        if not path.is_file():
            time.sleep(0.01)
            continue
        item = json.loads(path.read_text(encoding="utf-8"))
        request = item["request"]
        frames = load_window(Path(item["manifest"]), request["frame_id"])
        images = []
        for frame in frames:
            with Image.open(frame.path) as image:
                images.append(image.convert("RGB"))
        raw, answer, stats = model.infer(images, request["instruction"])
        reply = assess_reply(
            answer, task_id=request["task_id"], request_id=request["request_id"],
            frame_id=request["frame_id"], finished_s=stats["finished_monotonic_s"],
            deadline_s=request["deadline_s"],
        )
        publish(exchange / f"{sequence:04d}-reply.json", {
            "task_id": request["task_id"], "request_id": request["request_id"],
            "frame_id": request["frame_id"],
            "frame_ids": [None] * (FRAME_COUNT - len(frames)) + [frame.frame_id for frame in frames],
            "raw_decoded_text": raw, "reply": reply, "inference": stats,
        })
        sequence += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("exchange", type=Path)
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--lora", type=Path)
    args = parser.parse_args()
    serve(args.weights, args.exchange, gpu_count=args.gpu_count, lora=args.lora)
