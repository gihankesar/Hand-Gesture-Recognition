"""Tests for the graphical L2 trial instruction panel."""

import cv2
import numpy as np
import pytest

from gesture.l2_instructions import draw_l2_instruction_panel


@pytest.mark.parametrize(
    "label",
    ("Extended", "Partially Flexed", "Curled"),
)
def test_instruction_panel_renders_all_diagrams_and_highlights_target(label):
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    preview = draw_l2_instruction_panel(frame, cv2, label, ("Trial 1/18",))
    unselected = draw_l2_instruction_panel(frame, cv2, None, ("Hand preflight",))

    assert preview.shape[0] > frame.shape[0]
    assert preview.shape[1] >= 720
    assert not np.array_equal(preview, unselected)


def test_instruction_panel_rejects_unknown_trial_label():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Unknown L2 instruction label"):
        draw_l2_instruction_panel(frame, cv2, "Relaxed")
