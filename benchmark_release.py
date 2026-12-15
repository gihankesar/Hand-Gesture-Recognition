"""Serial replay with real Tk drawing. Silent and independent of webcam access."""

# ruff: noqa: E402  (time imports as part of startup)
from time import perf_counter

import argparse
import json
from pathlib import Path
import sys

START = perf_counter()

import numpy as np
import psutil

from gesture.camera import frames
from gesture.config import add_options, configure
from gesture.interface import load_phrases
from gesture.preferences import atomic_text
from gui_hybrid import App


def stats(values):
    return dict(
        zip(
            ("mean", "median", "p95", "p99"),
            map(float, [np.mean(values), *np.percentile(values, [50, 95, 99])]),
        )
    )


def run(args):
    process = psutil.Process()
    load = perf_counter()
    engine, description = configure(args)
    load_ms = (perf_counter() - load) * 1000
    app = App(engine, description, load_phrases(args.phrases))
    app.geometry("1024x700")
    app.update()
    ready = perf_counter()

    def rss():
        return process.memory_info().rss / 2**20

    initial = rss()
    stages = {
        key: []
        for key in (
            "read",
            "detector",
            "geometry",
            "classifier",
            "temporal",
            "render",
            "engine",
        )
    }
    events = []
    memory = []
    first = None
    start = perf_counter()
    try:
        for frame in frames(str(args.video), video=True):
            update = engine.update(frame.hands, frame.time_ms)
            paint = perf_counter()
            if update.event:
                events.append(frame.time_ms)
                app.receive(update.event)
            app.render(frame, update, 0)
            app.update()
            finish = perf_counter()
            first = first or finish
            for column, x in zip(
                stages.values(),
                (
                    frame.camera_ms,
                    frame.detection_ms,
                    update.geometry_ms,
                    update.classifier_ms,
                    update.temporal_ms,
                    1000 * (finish - paint),
                    update.elapsed_ms,
                ),
            ):
                column.append(x)
            memory.append(rss())
        elapsed = perf_counter() - start
        return dict(
            source="silent serial replay, including Tk",
            strategy=description,
            python=sys.version.split()[0],
            frames=len(memory),
            processing_fps=len(memory) / elapsed,
            event_times_ms=events,
            configure_ms=load_ms,
            window_ready_ms=(ready - START) * 1000,
            first_frame_after_ready_ms=(first - ready) * 1000,
            rss_mib=dict(
                window=initial,
                first=memory[0],
                middle=memory[len(memory) // 2],
                last=memory[-1],
                peak=max(memory),
            ),
            stages_ms={k: stats(v) for k, v in stages.items()},
        )
    finally:
        if not app.closing:
            app.close()
            app.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--report", type=Path, default=Path("private/pipeline.json"))
    add_options(parser)
    args = parser.parse_args()
    if args.report.suffix.lower() != ".json" or any(
        p and args.report.resolve() == p.resolve()
        for p in [args.video, args.profile, args.model, args.phrases]
    ):
        parser.error("Use a separate .json output path")
    result = json.dumps(run(args), indent=2, allow_nan=False)
    atomic_text(args.report, result + "\n")
    print(result)


if __name__ == "__main__":
    main()
