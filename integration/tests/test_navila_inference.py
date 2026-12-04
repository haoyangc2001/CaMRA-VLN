import json

import pytest

from NaVILA_CaMRA.integration.navila_inference import assess_reply, load_window, verify_weights


def test_replay_uses_recorded_window_and_keeps_current_frame_last(tmp_path):
    manifest = tmp_path / "frames.json"
    rows = [
        {
            "frame_id": index,
            "sim_tick": index * 100,
            "captured_monotonic_s": index + 10,
            "path": f"rgb/{index:04d}.png",
            "history_frame_ids": [None] * max(0, 7 - index) + list(range(max(0, index - 7), index + 1)),
        }
        for index in range(10)
    ]
    manifest.write_text(json.dumps(rows))
    assert [frame.frame_id for frame in load_window(manifest, None)] == list(range(2, 10))
    assert [frame.frame_id for frame in load_window(manifest, 1)] == [0, 1]
    rows[-1]["history_frame_ids"][:2] = [3, 2]
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="must increase"):
        load_window(manifest, None)


@pytest.mark.parametrize(
    ("raw", "deadline", "status", "reason", "distance"),
    [
        ("The next action is move forward 75 cm.", None, "valid", None, 0.75),
        ("Move forward.", None, "invalid", "missing_parameter", None),
        ("Move forward 75 cm.", 10.0, "stale", "deadline_elapsed", 0.75),
    ],
)
def test_reply_status_and_action(raw, deadline, status, reason, distance):
    reply = assess_reply(
        raw, task_id="task", request_id="request", frame_id=8, finished_s=10.0, deadline_s=deadline
    )
    assert (reply["raw_text"], reply["status"], reply["reason"]) == (raw, status, reason)
    if distance is None:
        assert reply["parsed_action"] is None
    else:
        assert reply["parsed_action"]["distance_m"] == distance
        assert reply["parsed_action"]["frame_id"] == 8


def test_verify_weights_rejects_modified_shard(tmp_path):
    (tmp_path / "llm").mkdir()
    (tmp_path / "llm/model-00001-of-00004.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="differs from the registered revision"):
        verify_weights(tmp_path)
