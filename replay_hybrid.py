"""Offline experimental replay for constant-rate videos. No audio or preview."""

import argparse
import json
import sys
from time import perf_counter

import cv2
import numpy as np

from gesture.camera import frames
from gesture.config import add_options, configure
from gesture.interface import load_phrases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument(
        "--research",
        action="store_true",
        help="Include motion and hand association diagnostics and suppress moving poses",
    )
    add_options(parser)
    args = parser.parse_args(argv)
    try:
        engine, description = configure(args)
        phrases = engine.phrases(load_phrases(args.phrases))
        if args.research:
            from gesture.streams import Streams

            engine.streams = Streams(arbitrate=True)
        timings = []
        start = perf_counter()
        for frame in frames(args.video, video=True):
            update = engine.update(frame.hands, frame.time_ms)
            timings.append((frame.detection_ms, update.elapsed_ms))
            extra = {}
            if obs := update.observation:
                extra = dict(
                    tracks=obs.track_ids,
                    moving=obs.moving,
                    ambiguous=obs.ambiguous,
                    pair=obs.pair.hypothesis if obs.pair else None,
                    motion=obs.motion.label if obs.motion else None,
                    duration_ms=obs.motion.ticks[-1] - obs.motion.ticks[0]
                    if obs.motion
                    else None,
                )
            print(
                json.dumps(
                    dict(
                        time_ms=frame.time_ms,
                        hands=len(frame.hands),
                        geometry=update.geometry,
                        label=update.decision.label,
                        score=update.decision.score,
                        reason=update.decision.reason,
                        status=update.status,
                        event=update.event,
                        phrase=phrases.get(update.event),
                        **extra,
                    )
                )
            )
        elapsed = perf_counter() - start
        median, p95 = np.percentile(timings, [50, 95], axis=0)
        print(
            f"{description} | {len(timings)} frames | {len(timings) / elapsed:.1f} decoded FPS including startup"
            f" | detector median/p95 {median[0]:.2f}/{p95[0]:.2f} ms"
            f" | engine median/p95 {median[1]:.2f}/{p95[1]:.2f} ms",
            file=sys.stderr,
        )
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
