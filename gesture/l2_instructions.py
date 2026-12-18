"""Simple camera-preview diagrams for the provisional L2 trial cues."""

from __future__ import annotations

from typing import Sequence

import numpy as np


_STATES = (
    ("Extended", "EXTENDED / STRAIGHT", "Straight index"),
    ("Partially Flexed", "PARTIALLY FLEXED / HOOK", "Hook; tip off palm"),
    ("Curled", "CURLED / TOWARD PALM", "Not the relaxed pose"),
)


def draw_l2_instruction_panel(
    frame,
    cv2,
    active_label: str | None,
    status_lines: Sequence[str] = (),
):
    """Return a preview with three labeled index diagrams and trial status."""
    if active_label is not None and active_label not in {
        state[0] for state in _STATES
    }:
        raise ValueError(f"Unknown L2 instruction label: {active_label!r}.")

    frame_height, frame_width = frame.shape[:2]
    panel_width = max(frame_width, 720)
    card_width = (panel_width - 32) // 3
    card_height = 166
    status_height = 24 * max(1, len(status_lines)) + 8
    panel_height = card_height + status_height + 12
    preview = cv2.copyMakeBorder(
        frame,
        0,
        panel_height,
        0,
        panel_width - frame_width,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )

    for index, (label, title, caption) in enumerate(_STATES):
        x = 8 + index * (card_width + 8)
        y = frame_height + 8
        x2 = x + card_width
        y2 = y + card_height
        active = label == active_label
        color = (80, 190, 110) if active else (100, 110, 120)
        background = (38, 55, 45) if active else (34, 38, 42)
        cv2.rectangle(preview, (x, y), (x2, y2), background, -1)
        cv2.rectangle(preview, (x, y), (x2, y2), color, 2 if active else 1)
        cv2.putText(
            preview,
            title,
            (x + 7, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            color,
            1,
            cv2.LINE_AA,
        )

        palm = [
            (x + 105, y + 91),
            (x + 96, y + 78),
            (x + 98, y + 60),
            (x + 151, y + 60),
            (x + 159, y + 80),
            (x + 153, y + 119),
            (x + 106, y + 119),
        ]
        palm_shape = np.array(palm, dtype=np.int32)
        cv2.fillPoly(preview, [palm_shape], (68, 75, 80))
        cv2.polylines(
            preview,
            [palm_shape],
            True,
            (155, 165, 170),
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            preview, (x + 119, y + 116), (x + 119, y + 139),
            (155, 165, 170), 5, cv2.LINE_AA,
        )

        muted = (125, 135, 140)
        for finger_x in (x + 128, x + 139, x + 150):
            cv2.line(
                preview, (finger_x, y + 65), (finger_x, y + 43),
                muted, 3, cv2.LINE_AA,
            )
        cv2.line(
            preview, (x + 100, y + 78), (x + 84, y + 67),
            muted, 4, cv2.LINE_AA,
        )

        index_color = (60, 235, 255) if active else (195, 205, 210)
        base = (x + 106, y + 83)
        pip = (x + 106, y + 64)
        if label == "Extended":
            joints = [base, pip, (x + 106, y + 48), (x + 106, y + 35)]
        elif label == "Partially Flexed":
            joints = [base, pip, (x + 124, y + 64), (x + 128, y + 80)]
        else:
            joints = [base, pip, (x + 122, y + 73), (x + 112, y + 89)]
        for start, end in zip(joints, joints[1:]):
            cv2.line(preview, start, end, index_color, 5, cv2.LINE_AA)
        for point in joints[1:-1]:
            cv2.circle(preview, point, 3, index_color, -1, cv2.LINE_AA)

        cv2.putText(
            preview, caption, (x + 7, y + 157), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (225, 225, 225), 1, cv2.LINE_AA,
        )

    for index, line in enumerate(status_lines):
        cv2.putText(
            preview,
            line,
            (10, frame_height + card_height + 34 + index * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return preview
