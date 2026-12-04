"""Run the official NaVILA navigation prompt in an isolated process."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

from .actions import ActionRejection, parse_action


MODEL_ID = "a8cheng/navila-llama3-8b-8f"
MODEL_REVISION = "b2294e96581454468d6b94f38201f4f965ef48b7"
UPSTREAM_REVISION = "76b98f233dd0fff05dfcd69435eec6740febff9d"
FRAME_COUNT = 8
MAX_NEW_TOKENS = 32
WEIGHT_SHA256 = {
    "llm/model-00001-of-00004.safetensors": "d4df84977665ab9be02f987a4eccd56abb0ac7273f12f6906f50c13bc7110371",
    "llm/model-00002-of-00004.safetensors": "42c210a04fc723675f858b383d546d2d5e0d4aa857d4fb321d3e57da241796f9",
    "llm/model-00003-of-00004.safetensors": "d53f6cab87861720f85f22af13e756cd7cccf569c2f8c096a7ec38d513be43e4",
    "llm/model-00004-of-00004.safetensors": "f35c5720effc40db734ac67b232e0b97389f802251d5d4d2480987f91f6dc937",
    "mm_projector/model.safetensors": "0921455072f43bfe67637a6d69faa7248b830c15dc67a6e9798b50e2aed6d376",
    "vision_tower/model.safetensors": "1ff7d080a98a3f014b057dca741d7be358b700565493a15dfd82cb98903b0c4b",
}


def verify_weights(weights: Path) -> None:
    for name, expected in WEIGHT_SHA256.items():
        digest = hashlib.sha256()
        with (weights / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"NaVILA weight differs from the registered revision: {name}")


@dataclass(frozen=True)
class SavedFrame:
    frame_id: int
    sim_tick: int
    captured_monotonic_s: float
    path: Path


def load_window(manifest: Path, frame_id: int | None) -> tuple[SavedFrame, ...]:
    """Read the exact history selected by the Isaac RGB recorder."""
    records = json.loads(manifest.read_text())
    if not records:
        raise ValueError("the RGB manifest is empty")
    by_id = {row["frame_id"]: row for row in records}
    current = records[-1] if frame_id is None else by_id[frame_id]
    ids = current["history_frame_ids"]
    if (len(by_id) != len(records) or len(ids) != FRAME_COUNT
            or ids[-1] is None or ids[-1] != current["frame_id"]):
        raise ValueError("invalid RGB history window")
    frames = []
    for position, identifier in enumerate(ids):
        if identifier is None:
            if frames:
                raise ValueError("RGB history padding must precede captured frames")
            continue
        row = by_id[identifier]
        frame = SavedFrame(identifier, row["sim_tick"], row["captured_monotonic_s"],
                           (manifest.parent / row["path"]).resolve())
        if (type(frame.frame_id) is not int or frame.frame_id < 0
                or type(frame.sim_tick) is not int or frame.sim_tick < 0
                or not math.isfinite(frame.captured_monotonic_s)):
            raise ValueError(f"invalid RGB frame at window position {position}")
        if frames and (frame.frame_id <= frames[-1].frame_id
                       or frame.sim_tick <= frames[-1].sim_tick
                       or frame.captured_monotonic_s <= frames[-1].captured_monotonic_s):
            raise ValueError("RGB frame identity and clocks must increase")
        frames.append(frame)
    return tuple(frames)


def assess_reply(raw_text, *, task_id, request_id, frame_id, finished_s, deadline_s):
    """Apply the existing action contract and the caller's monotonic deadline."""
    try:
        action = asdict(parse_action(
            raw_text, task_id=task_id, request_id=request_id, frame_id=frame_id
        ))
        status, reason = "valid", None
    except ActionRejection as error:
        action = None
        status, reason = "invalid", error.reason
    if deadline_s is not None and finished_s >= deadline_s:
        status = "stale"
        reason = "deadline_elapsed"
    return {"raw_text": raw_text, "parsed_action": action, "status": status, "reason": reason}


def language_device_map(weights: Path, gpu_count: int) -> dict[str, int]:
    if gpu_count == 1:
        return {"": 0}
    config = json.loads((weights / "llm" / "config.json").read_text())
    layer_count = config["num_hidden_layers"]
    if config["model_type"] != "llama" or not 1 < gpu_count <= layer_count:
        raise ValueError("unsupported NaVILA language model or GPU count for sharding")

    # GPU 0 also holds the image encoder, both token matrices and generation logits.
    first_gpu_layers = max(1, round((layer_count + 4) / gpu_count) - 4)
    layers_per_gpu, extra = divmod(layer_count - first_gpu_layers, gpu_count - 1)
    device_map = {"model.embed_tokens": 0, "model.norm": 0, "lm_head": 0}
    layer = 0
    for gpu in range(gpu_count):
        count = first_gpu_layers if gpu == 0 else layers_per_gpu + (gpu <= extra)
        for _ in range(count):
            device_map[f"model.layers.{layer}"] = gpu
            layer += 1
    return device_map


def stage_cross_device_inputs(model, device_map):
    """Stage cross-card inputs on the host before Accelerate places them."""
    import torch
    from accelerate.utils import recursively_apply

    def stage_inputs(device, _module, args, kwargs):
        def stage(tensor):
            return tensor.cpu() if tensor.is_cuda and tensor.device != device else tensor

        return recursively_apply(stage, args), recursively_apply(stage, kwargs)

    for name, gpu in device_map.items():
        module = model.get_submodule(name)
        module.register_forward_pre_hook(
            partial(stage_inputs, torch.device("cuda", gpu)), with_kwargs=True,
        )


class NaVILA:
    def __init__(self, weights: Path, gpu_count: int = 1):
        import torch
        from llava.mm_utils import get_model_name_from_path
        from llava.model.builder import load_pretrained_model

        self.torch = torch
        self.device = torch.device("cuda:0")
        if not 1 <= gpu_count <= torch.cuda.device_count():
            raise ValueError(f"requested {gpu_count} NaVILA GPUs, found {torch.cuda.device_count()}")
        self.devices = tuple(torch.device("cuda", index) for index in range(gpu_count))
        for device in self.devices:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        path = str(weights)
        self.tokenizer, self.model, self.processor, _ = load_pretrained_model(
            path, get_model_name_from_path(path), device_map=language_device_map(weights, gpu_count)
        )
        if gpu_count > 1:
            stage_cross_device_inputs(self.model.llm, self.model.llm.hf_device_map)
        self.model.eval()
        if self.model.config.num_video_frames != FRAME_COUNT:
            raise ValueError("model and RGB recorder disagree on the number of frames")
        for device in self.devices:
            torch.cuda.synchronize(device)
        self.load_stats = self._memory() | {
            "seconds": time.monotonic() - started,
            "language_device_map": self.model.llm.hf_device_map,
            "cross_device_transfer": "host_staged" if gpu_count > 1 else None,
        }

    def _device_memory(self, device):
        cuda = self.torch.cuda
        return {
            "allocated_bytes": cuda.memory_allocated(device),
            "peak_allocated_bytes": cuda.max_memory_allocated(device),
            "peak_reserved_bytes": cuda.max_memory_reserved(device),
        }

    def _memory(self):
        return self._device_memory(self.device) | {
            "by_device": {str(device): self._device_memory(device) for device in self.devices},
        }

    def infer(self, images, instruction):
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import KeywordsStoppingCriteria, process_images, tokenizer_image_token
        from PIL import Image

        if not 1 <= len(images) <= FRAME_COUNT:
            raise ValueError("expected up to seven history images followed by the current image")
        if not instruction.strip() or "<image>" in instruction:
            raise ValueError("expected a nonempty plain-text instruction")
        torch = self.torch
        for device in self.devices:
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        images = [image.convert("RGB") for image in images]
        padding = [Image.new("RGB", images[-1].size) for _ in range(FRAME_COUNT - len(images))]
        history_tokens = "<image>\n" * (FRAME_COUNT - 1)
        # Match the prompt and decoding settings in NaVILA's navigation evaluator.
        question = (
            "Imagine you are a robot programmed for navigation tasks. You have been given a video "
            f'of historical observations {history_tokens}, and current observation <image>\n. Your assigned task is: "{instruction}" '
            "Analyze this series of images to decide your next action, which could be turning left or right by a specific "
            "degree, moving forward a certain distance, or stop if the task is completed."
        )
        conv = conv_templates["llama_3"].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        input_ids = tokenizer_image_token(
            conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.device)
        stop = conv.sep2 if conv.sep_style == SeparatorStyle.TWO else conv.sep
        with torch.inference_mode():
            tensor = process_images(padding + images, self.processor, self.model.config)
            tensor = tensor.to(self.device, dtype=torch.float16)
            output = self.model.generate(
                input_ids, images=tensor, do_sample=False, temperature=0.0,
                max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                stopping_criteria=[KeywordsStoppingCriteria([stop], self.tokenizer, input_ids)],
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0]
        finished = time.monotonic()
        stats = self._memory() | {
            "started_monotonic_s": started,
            "finished_monotonic_s": finished,
            "seconds": finished - started,
            "image_tensor_shape": list(tensor.shape),
            "image_tensor_dtype": str(tensor.dtype),
            "image_aspect_ratio": self.model.config.image_aspect_ratio,
        }
        return raw, raw.strip().removesuffix(stop).strip(), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True, help="Isaac RGB frames.json")
    parser.add_argument("--frame-id", type=int, help="current frame ID, defaults to the last entry")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--max-frame-age-s", type=float, help="age limit for live captures on the same monotonic clock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    if args.max_frame_age_s is not None and (
        not math.isfinite(args.max_frame_age_s) or args.max_frame_age_s <= 0
    ):
        parser.error("frame age limit must be positive and finite")
    frames = load_window(args.frames, args.frame_id)
    current = frames[-1]
    deadline = None if args.max_frame_age_s is None else current.captured_monotonic_s + args.max_frame_age_s

    from importlib.metadata import version
    from PIL import Image

    images = []
    for frame in frames:
        with Image.open(frame.path) as image:
            images.append(image.convert("RGB"))
    weights = args.weights.resolve()
    verify_weights(weights)
    model = NaVILA(weights)
    raw, answer, stats = model.infer(images, args.instruction)
    reply = assess_reply(
        answer, task_id=args.task_id, request_id=args.request_id, frame_id=current.frame_id,
        finished_s=stats["finished_monotonic_s"], deadline_s=deadline,
    )
    result = {
        "task_id": args.task_id, "request_id": args.request_id, "instruction": args.instruction,
        "manifest": str(args.frames.resolve()), "current_frame_id": current.frame_id,
        "frame_ids": [None] * (FRAME_COUNT - len(frames)) + [frame.frame_id for frame in frames],
        "frames": [asdict(frame) | {"path": str(frame.path)} for frame in frames],
        "deadline_monotonic_s": deadline, "reply": reply, "raw_decoded_text": raw,
        "model": {"repo": MODEL_ID, "revision": MODEL_REVISION, "upstream": UPSTREAM_REVISION,
                  "weights": str(weights), "weight_sha256": WEIGHT_SHA256, "template": "llama_3",
                  "max_new_tokens": MAX_NEW_TOKENS},
        "runtime": {"host": platform.node(), "python": sys.executable, "python_version": platform.python_version(),
                    "packages": {name: version(name) for name in (
                        "torch", "torchvision", "transformers", "tokenizers", "accelerate",
                        "flash-attn", "deepspeed", "Pillow",
                    )},
                    "gpu": model.torch.cuda.get_device_name(model.device), "cuda": model.torch.version.cuda},
        "load": model.load_stats, "inference": stats,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
