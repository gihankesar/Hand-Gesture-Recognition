"""Guided, analysis-oriented L2 collection without camera dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import random
import re

from gesture.l2_records import LABELS, L2Record, append_record


PHYSICAL_HANDS = ("Left", "Right")
_PSEUDONYMOUS_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


@dataclass(frozen=True)
class L2Trial:
    trial_id: str
    label: str
    handedness: str
    repetition: int


def validate_pseudonymous_id(value: str, field_name: str) -> str:
    """Require a short, path-safe pseudonym rather than a personal identifier."""
    if not isinstance(value, str) or not _PSEUDONYMOUS_ID.fullmatch(value):
        raise ValueError(
            f"{field_name} must be 1-64 letters, numbers, '.', '_' or '-'; "
            "do not use a name or contact information."
        )
    return value


def physical_handedness(result: object) -> str | None:
    """Read MediaPipe's category for the unmirrored camera frame.

    The image is not horizontally flipped before inference, so no side is
    swapped here. The two-side preflight is still required to verify the
    actual device's convention before trials begin.
    """
    hands = getattr(result, "hand_landmarks", ()) or ()
    categories = getattr(result, "handedness", ()) or ()
    if len(hands) != 1 or len(categories) != 1:
        return None
    try:
        if len(categories[0]) != 1:
            return None
    except TypeError:
        return None

    category_name = getattr(categories[0][0], "category_name", None)
    return category_name if category_name in PHYSICAL_HANDS else None


class L2GuidedCollector:
    """Randomized one-session schedule; advances only after a successful append."""

    def __init__(
        self,
        *,
        participant_id: str,
        session_id: str,
        output_path: str,
        seed: int | None = None,
        repetitions: int = 3,
    ) -> None:
        self.participant_id = validate_pseudonymous_id(
            participant_id, "participant_id"
        )
        self.session_id = validate_pseudonymous_id(session_id, "session_id")
        if repetitions < 1:
            raise ValueError("repetitions must be positive.")
        self.output_path = output_path
        scheduled_trials = [
            (label, hand, repetition)
            for repetition in range(1, repetitions + 1)
            for label, hand in product(LABELS, PHYSICAL_HANDS)
        ]
        self.trials = [
            L2Trial(
                trial_id=f"T{index + 1:02d}",
                label=label,
                handedness=hand,
                repetition=repetition,
            )
            for index, (label, hand, repetition) in enumerate(scheduled_trials)
        ]
        random.Random(seed).shuffle(self.trials)
        self.index = 0

    @property
    def complete(self) -> bool:
        return self.index >= len(self.trials)

    @property
    def current_trial(self) -> L2Trial | None:
        return None if self.complete else self.trials[self.index]

    @property
    def progress(self) -> str:
        return f"{self.index}/{len(self.trials)}"

    def capture(
        self,
        result: object,
        frame_width: int,
        frame_height: int,
    ) -> tuple[L2Record | None, str]:
        """Save exactly one valid observation or report why it was rejected."""
        trial = self.current_trial
        if trial is None:
            return None, "All L2 trials are complete."

        hands = getattr(result, "hand_landmarks", ())
        world_hands = getattr(result, "hand_world_landmarks", ())
        if len(hands) != 1:
            return None, "Not saved: show exactly one hand."
        if len(world_hands) != 1:
            return None, "Not saved: world landmarks are unavailable."
        if len(hands[0]) != 21 or len(world_hands[0]) != 21:
            return None, "Not saved: both landmark sets must contain 21 points."

        detected_hand = physical_handedness(result)
        if detected_hand is None:
            return None, "Not saved: handedness is unavailable or ambiguous."
        if detected_hand != trial.handedness:
            return None, f"Not saved: show your physical {trial.handedness} hand."

        try:
            record = L2Record.create(
                label=trial.label,
                orientation="Front",
                image_landmarks=hands[0],
                world_landmarks=world_hands[0],
                handedness=trial.handedness,
                frame_width=frame_width,
                frame_height=frame_height,
                participant_id=self.participant_id,
                session_id=self.session_id,
                trial_id=trial.trial_id,
            )
        except ValueError as error:
            return None, f"Not saved: invalid landmarks ({error})."

        append_record(self.output_path, record)
        self.index += 1
        return record, f"Saved {self.progress}/{len(self.trials)}."
