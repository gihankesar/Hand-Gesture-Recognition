"""Controlled geometry checks for the analysis-only L2 index target."""

import pytest

from gesture.l2_analysis import (
    L2_COORDINATE_SPACES,
    load_l2_records,
    measure_l2_record,
    measure_l2_record_all_spaces,
    measure_l2_records,
)
from gesture.geometry import extract
from gesture.l2_records import L2Record, append_record


def straight_index_landmarks():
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
    return tuple(points)


def curled_index_landmarks():
    points = list(straight_index_landmarks())
    points[6] = (-1.0, 3.0, 0.0)
    points[7] = (0.0, 3.0, 0.0)
    points[8] = (0.0, 4.0, 0.0)
    return tuple(points)


def make_record(label, landmarks):
    return L2Record.create(
        label=label,
        orientation="Front",
        image_landmarks=landmarks,
        world_landmarks=landmarks,
        handedness="Right",
        frame_width=640,
        frame_height=480,
    )


@pytest.mark.parametrize("coordinate_space", L2_COORDINATE_SPACES)
def test_l2_measurement_targets_index_pip_and_dip(coordinate_space):
    record = make_record("Extended", straight_index_landmarks())

    measurement = measure_l2_record(record, coordinate_space)

    assert measurement.status == "ok"
    assert measurement.reason is None
    assert measurement.coordinate_space == coordinate_space
    assert measurement.pip_degrees == pytest.approx(180.0)
    assert measurement.dip_degrees == pytest.approx(180.0)


def test_curled_synthetic_landmarks_change_index_joint_angles():
    straight = measure_l2_record(
        make_record("Extended", straight_index_landmarks()),
        "world_3d",
    )
    curled = measure_l2_record(
        make_record("Curled", curled_index_landmarks()),
        "world_3d",
    )

    assert straight is not None
    assert curled is not None
    assert straight.pip_degrees == pytest.approx(180.0)
    assert curled.pip_degrees == pytest.approx(90.0)
    assert straight.dip_degrees == pytest.approx(180.0)
    assert curled.dip_degrees == pytest.approx(90.0)


def test_label_is_reference_metadata_not_a_measured_class():
    record = make_record("Partially Flexed", straight_index_landmarks())

    measurement = measure_l2_record(record, "world_3d")

    assert measurement is not None
    assert measurement.label == "Partially Flexed"


def test_jsonl_records_round_trip_and_measure(tmp_path):
    destination = tmp_path / "l2.jsonl"
    record = make_record("Extended", straight_index_landmarks())
    append_record(destination, record)

    records = load_l2_records(destination)
    measurements = measure_l2_records(records, "world_3d")

    assert len(records) == 1
    assert records[0].sample_id == record.sample_id
    assert len(measurements) == 1
    assert measurements[0].pip_degrees == pytest.approx(180.0)
    assert measurements[0].dip_degrees == pytest.approx(180.0)


@pytest.mark.parametrize(
    ("frame_width", "frame_height", "coordinate_space"),
    [
        (640, 480, "image_2d"),
        (1280, 720, "image_2d"),
        (640, 480, "image_3d"),
        (1280, 720, "image_3d"),
    ],
)
def test_image_coordinate_scaling_matches_live_app(
    frame_width,
    frame_height,
    coordinate_space,
):
    normalized = straight_index_landmarks()
    record = L2Record.create(
        label="Extended",
        orientation="Front",
        image_landmarks=normalized,
        world_landmarks=normalized,
        handedness="Right",
        frame_width=frame_width,
        frame_height=frame_height,
    )

    measurement = measure_l2_record(record, coordinate_space)
    if coordinate_space == "image_2d":
        live_points = tuple(
            (point[0] * frame_width, point[1] * frame_height)
            for point in normalized
        )
    else:
        live_points = tuple(
            (
                point[0] * frame_width,
                point[1] * frame_height,
                point[2] * frame_width,
            )
            for point in normalized
        )
    live_features = extract(live_points)

    assert live_features is not None
    assert measurement is not None
    assert measurement.pip_degrees == pytest.approx(live_features.pip[0])
    assert measurement.dip_degrees == pytest.approx(live_features.dip[0])


@pytest.mark.parametrize("coordinate_space", ("image_2d", "image_3d"))
def test_non_square_image_scaling_changes_angle_from_raw_normalized(
    coordinate_space,
):
    normalized = [(0.5, 0.5, 0.0) for _ in range(21)]
    normalized[0] = (0.5, 0.8, 0.0)
    normalized[1] = (0.42, 0.72, 0.0)
    normalized[2] = (0.36, 0.64, 0.0)
    normalized[3] = (0.32, 0.58, 0.0)
    normalized[4] = (0.28, 0.52, 0.0)
    normalized[5] = (0.20, 0.50, 0.0)
    normalized[6] = (0.20, 0.40, 0.0)
    normalized[7] = (0.30, 0.45, 0.0)
    normalized[8] = (0.40, 0.45, 0.0)
    normalized[9] = (0.50, 0.50, 0.0)
    normalized[10] = (0.50, 0.40, 0.0)
    normalized[11] = (0.50, 0.30, 0.0)
    normalized[12] = (0.50, 0.20, 0.0)
    normalized[13] = (0.65, 0.50, 0.0)
    normalized[14] = (0.65, 0.40, 0.0)
    normalized[15] = (0.65, 0.30, 0.0)
    normalized[16] = (0.65, 0.20, 0.0)
    normalized[17] = (0.80, 0.50, 0.0)
    normalized[18] = (0.80, 0.42, 0.0)
    normalized[19] = (0.80, 0.34, 0.0)
    normalized[20] = (0.80, 0.26, 0.0)
    record = make_record("Partially Flexed", tuple(normalized))
    record = L2Record.create(
        label=record.label,
        orientation=record.orientation,
        image_landmarks=record.image_landmarks,
        world_landmarks=record.world_landmarks,
        handedness=record.handedness,
        frame_width=1280,
        frame_height=720,
    )

    measurement = measure_l2_record(record, coordinate_space)
    raw_features = extract(tuple(point[:2] for point in normalized))
    if coordinate_space == "image_2d":
        scaled_points = tuple(
            (point[0] * 1280, point[1] * 720)
            for point in normalized
        )
    else:
        scaled_points = tuple(
            (point[0] * 1280, point[1] * 720, point[2] * 1280)
            for point in normalized
        )
    scaled_features = extract(scaled_points)

    assert raw_features is not None
    assert scaled_features is not None
    assert measurement is not None
    assert measurement.pip_degrees == pytest.approx(scaled_features.pip[0])
    assert measurement.pip_degrees != pytest.approx(raw_features.pip[0])


def test_measure_l2_records_preserves_sample_and_status_for_unusable_geometry():
    usable = make_record("Extended", straight_index_landmarks())
    unusable = L2Record.create(
        label="Curled",
        orientation="Front",
        image_landmarks=[(0.0, 0.0, 0.0) for _ in range(21)],
        world_landmarks=[(0.0, 0.0, 0.0) for _ in range(21)],
        handedness="Right",
        frame_width=640,
        frame_height=480,
    )

    measurements = measure_l2_records(
        (usable, unusable, usable),
        "world_3d",
    )

    assert len(measurements) == 3
    assert measurements[0].status == "ok"
    assert measurements[1].sample_id == unusable.sample_id
    assert measurements[1].coordinate_space == "world_3d"
    assert measurements[1].status == "unusable_geometry"
    assert measurements[1].reason
    assert measurements[1].pip_degrees is None
    assert measurements[1].dip_degrees is None
    assert measurements[2].status == "ok"


def test_paired_measurements_cover_each_space_and_keep_study_identifiers():
    record = L2Record.create(
        label="Extended",
        orientation="Front",
        image_landmarks=straight_index_landmarks(),
        world_landmarks=straight_index_landmarks(),
        handedness="Right",
        frame_width=640,
        frame_height=480,
        participant_id="P-02",
        session_id="S-01",
        trial_id="T-04",
    )

    measurements = measure_l2_record_all_spaces(record)

    assert tuple(item.coordinate_space for item in measurements) == L2_COORDINATE_SPACES
    assert all(item.sample_id == record.sample_id for item in measurements)
    assert all(item.status == "ok" for item in measurements)
    assert all(
        (item.participant_id, item.session_id, item.trial_id)
        == ("P-02", "S-01", "T-04")
        for item in measurements
    )


def test_rejects_unknown_coordinate_space():
    record = make_record("Extended", straight_index_landmarks())

    with pytest.raises(ValueError, match="coordinate_space"):
        measure_l2_record(record, "camera_4d")
