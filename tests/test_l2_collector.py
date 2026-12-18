"""Deterministic tests for the guided L2 trial schedule and capture gates."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gesture.l2_collector import (
    L2GuidedCollector,
    PHYSICAL_HANDS,
    physical_handedness,
)
from gesture.l2_records import LABELS


def landmarks():
    points = [
        (0.0, 0.0, 0.0),
        (-0.5, 1.0, 0.0),
        (-0.8, 1.5, 0.0),
        (-1.0, 2.0, 0.0),
        (-1.2, 2.0, 0.0),
        (-1.0, 2.0, 0.0),
        (-1.0, 3.0, 0.0),
        (-1.0, 4.0, 0.0),
        (-1.0, 5.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, 3.0, 0.0),
        (0.0, 4.0, 0.0),
        (0.0, 5.0, 0.0),
        (1.0, 2.0, 0.0),
        (1.0, 3.0, 0.0),
        (1.0, 4.0, 0.0),
        (1.0, 5.0, 0.0),
        (2.0, 2.0, 0.0),
        (2.0, 3.0, 0.0),
        (2.0, 4.0, 0.0),
        (2.0, 5.0, 0.0),
    ]
    return points


def result_for_physical_side(side):
    return SimpleNamespace(
        hand_landmarks=[landmarks()],
        hand_world_landmarks=[landmarks()],
        handedness=[[SimpleNamespace(category_name=side)]],
    )


@pytest.mark.parametrize(
    ("mediapipe_side", "physical_side"),
    [("Left", "Left"), ("Right", "Right")],
)
def test_unmirrored_camera_handedness_uses_direct_category(
    mediapipe_side,
    physical_side,
):
    result = SimpleNamespace(
        hand_landmarks=[landmarks()],
        handedness=[[SimpleNamespace(category_name=mediapipe_side)]],
    )

    assert physical_handedness(result) == physical_side


def test_schedule_contains_randomized_three_repeats_for_both_hands(tmp_path):
    collector = L2GuidedCollector(
        participant_id="P01",
        session_id="S01",
        output_path=str(tmp_path / "records.jsonl"),
        seed=17,
    )
    expected = {
        (label, hand, repetition)
        for label in LABELS
        for hand in PHYSICAL_HANDS
        for repetition in range(1, 4)
    }

    assert len(collector.trials) == 18
    assert {
        (trial.label, trial.handedness, trial.repetition)
        for trial in collector.trials
    } == expected
    assert len({trial.trial_id for trial in collector.trials}) == 18
    assert [
        (trial.label, trial.handedness, trial.repetition)
        for trial in collector.trials
    ] != sorted(expected)


def test_capture_rejects_wrong_side_and_missing_world_without_advancing(tmp_path):
    collector = L2GuidedCollector(
        participant_id="P01",
        session_id="S01",
        output_path=str(tmp_path / "records.jsonl"),
        seed=4,
    )
    requested = collector.current_trial.handedness
    wrong = "Right" if requested == "Left" else "Left"

    record, message = collector.capture(result_for_physical_side(wrong), 640, 480)

    assert record is None
    assert "show your physical" in message
    assert collector.progress == "0/18"

    missing_world = result_for_physical_side(requested)
    missing_world.hand_world_landmarks = []
    record, message = collector.capture(missing_world, 640, 480)

    assert record is None
    assert "world landmarks" in message
    assert collector.progress == "0/18"
    assert not Path(collector.output_path).exists()


def test_successful_capture_saves_one_sample_then_advances(tmp_path):
    output = tmp_path / "records.jsonl"
    collector = L2GuidedCollector(
        participant_id="P01",
        session_id="S01",
        output_path=str(output),
        seed=4,
    )
    trial = collector.current_trial

    record, message = collector.capture(
        result_for_physical_side(trial.handedness),
        640,
        480,
    )

    saved = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert record is not None
    assert record.label == trial.label
    assert record.handedness == trial.handedness
    assert record.participant_id == "P01"
    assert record.session_id == "S01"
    assert record.trial_id == trial.trial_id
    assert saved["sample_id"] == record.sample_id
    assert collector.progress == "1/18"
    assert "Saved 1/18" in message


def test_failed_append_does_not_advance_schedule(tmp_path, monkeypatch):
    import gesture.l2_collector as l2_collector

    collector = L2GuidedCollector(
        participant_id="P01",
        session_id="S01",
        output_path=str(tmp_path / "records.jsonl"),
        seed=4,
    )
    trial = collector.current_trial

    def fail_append(*_args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(l2_collector, "append_record", fail_append)
    with pytest.raises(OSError, match="disk unavailable"):
        collector.capture(result_for_physical_side(trial.handedness), 640, 480)

    assert collector.progress == "0/18"


def test_finishes_after_all_randomized_trials_are_saved(tmp_path):
    collector = L2GuidedCollector(
        participant_id="P01",
        session_id="S01",
        output_path=str(tmp_path / "records.jsonl"),
        seed=9,
    )

    while not collector.complete:
        trial = collector.current_trial
        record, _ = collector.capture(
            result_for_physical_side(trial.handedness),
            640,
            480,
        )
        assert record is not None

    assert collector.progress == "18/18"
    assert collector.current_trial is None
    record, message = collector.capture(
        result_for_physical_side("Left"),
        640,
        480,
    )
    assert record is None
    assert "complete" in message
