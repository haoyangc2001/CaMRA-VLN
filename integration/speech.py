"""Offline English speech input for the Isaac navigation runner."""

from dataclasses import dataclass
import math
from pathlib import Path
import re
import time
import wave

import numpy as np


MODEL_ID = "openai/whisper-tiny.en"
MODEL_REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
RATE = 16000
STOP_PHRASES = {"stop", "stop now", "please stop", "stop please"}
NAVIGATION_VOCABULARY = (
    "Navigation vocabulary: corridor, toward, marker, landmark, stop, before, short of, half a meter."
)
RED_MARKER_PARKING = re.compile(
    r"(?:walk straight along|follow) the corridor towards? the red marker and stop "
    r"(?:half a met(?:er|re)|0\.5 met(?:er|re)s?|(?:fifty|50) centimet(?:er|re)s?) "
    r"(?:before|short of) it"
)


def matches_red_marker_parking(text):
    """Validate the supported voice command for the configured half-meter stop."""
    normalized = " ".join(text.casefold().replace(",", " ").strip(" .!?").split())
    return RED_MARKER_PARKING.fullmatch(normalized) is not None


@dataclass(frozen=True)
class Transcript:
    audio_path: str
    started_s: float
    finished_s: float
    text: str
    reason: str | None = None
    mean_log_probability: float | None = None

    @property
    def is_stop(self):
        normalized = " ".join(self.text.casefold().split()).strip(" .!?")
        return self.reason is None and normalized in STOP_PHRASES


class WhisperTranscriber:
    """Decode a complete mono 16-bit, 16 kHz PCM WAV in the local CPU environment."""

    def __init__(self, weights: Path):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.processor = WhisperProcessor.from_pretrained(weights, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            weights, local_files_only=True, use_safetensors=True,
        ).eval()

    def __call__(self, path, *, navigation_vocabulary=False):
        started = time.monotonic()
        try:
            with wave.open(str(path), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, RATE):
                    return Transcript(str(path), started, time.monotonic(), "", "unsupported_audio")
                count = audio.getnframes()
                if not RATE // 5 <= count <= 15 * RATE:
                    return Transcript(str(path), started, time.monotonic(), "", "invalid_duration")
                samples = np.frombuffer(audio.readframes(count), dtype="<i2").astype(np.float32) / 32768
        except (OSError, EOFError, ValueError, wave.Error):
            return Transcript(str(path), started, time.monotonic(), "", "unreadable_audio")
        if len(samples) != count:
            return Transcript(str(path), started, time.monotonic(), "", "truncated_audio")
        if float(np.sqrt(np.mean(np.square(samples)))) < 0.003:
            return Transcript(str(path), started, time.monotonic(), "", "insufficient_audio")

        try:
            features = self.processor(samples, sampling_rate=RATE, return_tensors="pt",
                                      return_attention_mask=True)
            prompt = {}
            if navigation_vocabulary:
                prompt["prompt_ids"] = self.processor.get_prompt_ids(NAVIGATION_VOCABULARY, return_tensors="pt")
            with self.torch.inference_mode():
                output = self.model.generate(
                    **features, do_sample=False, max_new_tokens=64, return_dict_in_generate=True,
                    output_scores=True, **prompt,
                )
                log_probs = self.model.compute_transition_scores(
                    output.sequences, output.scores, normalize_logits=True,
                )[0]
            sequence = output.sequences[0]
            prompt_ids = prompt.get("prompt_ids")
            if prompt_ids is not None and self.torch.equal(sequence[:len(prompt_ids)], prompt_ids):
                sequence = sequence[len(prompt_ids):]
            text = self.processor.decode(sequence, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            confidence = float(log_probs.mean())
        except (ValueError, RuntimeError):
            return Transcript(str(path), started, time.monotonic(), "", "transcription_failed")
        eos_token = self.model.generation_config.eos_token_id
        accepted = (text and "<image>" not in text.casefold() and
                    int(output.sequences[0, -1]) == eos_token and math.isfinite(confidence) and confidence >= -1.0)
        return Transcript(str(path), started, time.monotonic(), text,
                          None if accepted else "uncertain_transcript",
                          confidence if math.isfinite(confidence) else None)
