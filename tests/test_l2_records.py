"""Tests for the L2 record model and JSONL persistence."""

import json

import pytest

from gesture.l2_records import L2Record, append_record


@pytest.fixture
def landmarks():
    return [(index / 100, index / 200, index / 300) for index in range(21)]


@pytest.fixture
def record(landmarks):
    return L2Record.create(
        label="Extended",
        orientation="Front",
        image_landmarks=landmarks,
        world_landmarks=landmarks,
        handedness="Right",
        frame_width=640,
        frame_height=480,
    )


def test_create_record_preserves_landmarks_and_metadata(landmarks):
    record = L2Record.create(
        label="Partially Flexed",
        orientation="Rotated",
        image_landmarks=landmarks,
        world_landmarks=landmarks,
        handedness="Left",
        frame_width=1280,
        frame_height=720,
    )

    assert record.label == "Partially Flexed"
    assert record.orientation == "Rotated"
    assert record.handedness == "Left"
    assert record.frame_width == 1280
    assert record.frame_height == 720
    assert record.image_landmarks == tuple(tuple(point) for point in landmarks)
    assert record.world_landmarks == tuple(tuple(point) for point in landmarks)
    assert record.sample_id
    assert record.timestamp_utc.endswith("Z")


def test_sample_ids_are_unique(landmarks):
    kwargs = dict(
        label="Curled",
        orientation="Side",
        image_landmarks=landmarks,
        world_landmarks=landmarks,
        frame_width=640,
        frame_height=480,
    )
    first = L2Record.create(**kwargs)
    second = L2Record.create(**kwargs)

    assert first.sample_id != second.sample_id


@pytest.mark.parametrize("label", ["open palm", "extended", "", None])
def test_rejects_unknown_label(label, landmarks):
    with pytest.raises(ValueError, match="label"):
        L2Record.create(
            label=label,
            orientation="Front",
            image_landmarks=landmarks,
            world_landmarks=landmarks,
            frame_width=640,
            frame_height=480,
        )


@pytest.mark.parametrize("orientation", ["front", "Tilted", "", None])
def test_rejects_unknown_orientation(orientation, landmarks):
    with pytest.raises(ValueError, match="orientation"):
        L2Record.create(
            label="Extended",
            orientation=orientation,
            image_landmarks=landmarks,
            world_landmarks=landmarks,
            frame_width=640,
            frame_height=480,
        )


def test_rejects_invalid_handedness(landmarks):
    with pytest.raises(ValueError, match="handedness"):
        L2Record.create(
            label="Extended",
            orientation="Front",
            handedness="Both",
            image_landmarks=landmarks,
            world_landmarks=landmarks,
            frame_width=640,
            frame_height=480,
        )


@pytest.mark.parametrize("count", [0, 20, 22])
def test_rejects_wrong_landmark_count(landmarks, count):
    # The fixture contains 21 points, so explicitly add one for the 22-point case.
    bad_points = landmarks + landmarks[:1] if count == 22 else landmarks[:count]
    with pytest.raises(ValueError, match="exactly 21"):
        L2Record.create(
            label="Extended",
            orientation="Front",
            image_landmarks=bad_points,
            world_landmarks=landmarks,
            frame_width=640,
            frame_height=480,
        )


@pytest.mark.parametrize("bad_point", [(0.1, 0.2), (0.1, 0.2, float("nan")),
                                       (0.1, 0.2, float("inf")), ("x", 0.2, 0.3)])
def test_rejects_invalid_coordinates(landmarks, bad_point):
    points = list(landmarks)
    points[4] = bad_point

    with pytest.raises(ValueError):
        L2Record.create(
            label="Extended",
            orientation="Front",
            image_landmarks=points,
            world_landmarks=landmarks,
            frame_width=640,
            frame_height=480,
        )


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 480), (640, 0), (-1, 480), (640, -1), (True, 480), (640, 480.0)],
)
def test_rejects_invalid_frame_dimensions(landmarks, width, height):
    with pytest.raises(ValueError):
        L2Record.create(
            label="Extended",
            orientation="Front",
            image_landmarks=landmarks,
            world_landmarks=landmarks,
            frame_width=width,
            frame_height=height,
        )


def test_rejects_naive_timestamp(landmarks):
    with pytest.raises(ValueError, match="timezone"):
        L2Record.create(
            label="Extended",
            orientation="Front",
            image_landmarks=landmarks,
            world_landmarks=landmarks,
            frame_width=640,
            frame_height=480,
            timestamp_utc="2026-12-16T17:24:17",
        )


def test_to_dict_is_json_serializable(record):
    data = record.to_dict()
    encoded = json.dumps(data, allow_nan=False)

    assert json.loads(encoded)["sample_id"] == record.sample_id
    assert len(data["image_landmarks"]) == 21
    assert len(data["world_landmarks"]) == 21


def test_study_identifiers_round_trip_and_old_records_default_to_none(record):
    identified_data = record.to_dict()
    identified_data.update(
        participant_id="P-03",
        session_id="S-02",
        trial_id="T-11",
    )
    identified = L2Record.from_dict(identified_data)
    restored = L2Record.from_dict(identified.to_dict())
    old_record = L2Record.from_dict(
        {
            key: value
            for key, value in record.to_dict().items()
            if key not in ("participant_id", "session_id", "trial_id")
        }
    )

    assert (restored.participant_id, restored.session_id, restored.trial_id) == (
        "P-03",
        "S-02",
        "T-11",
    )
    assert (old_record.participant_id, old_record.session_id, old_record.trial_id) == (
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("participant_id", ""),
        ("session_id", "  "),
        ("trial_id", 7),
    ],
)
def test_rejects_invalid_study_identifiers(landmarks, field, value):
    with pytest.raises(ValueError, match=field):
        L2Record.create(
            label="Extended",
            orientation="Front",
            image_landmarks=landmarks,
            world_landmarks=landmarks,
            frame_width=640,
            frame_height=480,
            **{field: value},
        )


def test_append_record_creates_parent_and_writes_one_jsonl_line(tmp_path, record):
    destination = tmp_path / "datasets" / "l2" / "samples.jsonl"

    append_record(destination, record)

    lines = destination.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["sample_id"] == record.sample_id
    assert saved["label"] == "Extended"


def test_append_record_appends_without_overwriting(tmp_path, record):
    destination = tmp_path / "samples.jsonl"

    append_record(destination, record)
    append_record(destination, record)

    lines = destination.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
