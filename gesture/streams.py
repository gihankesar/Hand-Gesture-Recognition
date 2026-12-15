"""Opt-in temporal observations, never a source of communication labels."""

from dataclasses import dataclass

from .movement import Segmenter, Motion
from .tracking import Association, Pair


@dataclass(frozen=True)
class Observation:
    track_ids: tuple
    pair: Pair | None
    moving: bool
    motion: Motion | None
    ambiguous: bool
    suppress_static: bool


class Streams:
    def __init__(self, *, arbitrate=False):
        self.arbitrate = arbitrate
        self.tracker = Association()
        self.segmenter = Segmenter()

    def reset(self):
        self.tracker.reset()
        self.segmenter.reset()

    def update(self, hands, tick, views=None):
        pair = self.tracker.update(hands, tick, [views] if views else None)
        segmenter = self.segmenter
        motion = None
        if len(hands) == 1 and not self.tracker.ambiguous:
            motion = segmenter.update(hands[0], views.image3d, tick)
        else:
            segmenter.reset()
        suppressed = self.arbitrate and (
            segmenter.moving
            or tick < segmenter.rest_until
            or len(self.tracker.tracks) > 1
        )
        return Observation(
            self.tracker.visible,
            pair,
            segmenter.moving,
            motion,
            self.tracker.ambiguous,
            suppressed,
        )
