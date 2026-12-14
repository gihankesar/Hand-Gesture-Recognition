"""Long recognition soak on cached local detections, without Tk, audio or labels on disk."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from contextlib import closing
import numpy as np
import psutil

from gesture.camera import frames
from gesture.config import add_options, configure
from gesture.preferences import atomic_text
from gesture.streams import Streams


def soak(engine, batch, cycles):
    if not batch or not 1 <= cycles <= 2000 or len(batch) * cycles > 2_000_000:
        raise ValueError("Supply 1–2000 cycles and up to two million observations")
    times = np.array([t for t, h in batch])
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Need increasing observations")
    period = int(times[-1] - times[0] + np.median(np.diff(times)))
    process = psutil.Process()
    rss = []
    samples = []
    counts = []
    invalid = 0
    begin = perf_counter()
    for cycle in range(cycles):
        count = 0
        for tick, hands in batch:
            u = engine.update(hands, tick + period * cycle)
            count += int(bool(u.event))
            invalid += int(bool(u.event) and len(hands) != 1)
            if len(samples) < 50000:
                samples.append(u.elapsed_ms)
        counts.append(count)
        rss.append(process.memory_info().rss / 2**20)
    elapsed = perf_counter() - begin
    return dict(
        source="cached detections only",
        cycles=cycles,
        observations=len(batch) * cycles,
        media_seconds=period * cycles / 1000,
        wall_seconds=elapsed,
        events=sum(counts),
        events_per_cycle_range=[min(counts), max(counts)],
        events_without_single_hand=invalid,
        latency_sample_count=len(samples),
        median_p95_p99_ms=np.percentile(samples, [50, 95, 99]).tolist(),
        rss_mib=dict(
            first=rss[0], middle=rss[len(rss) // 2], last=rss[-1], maximum=max(rss)
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--cycles", type=int, default=180)
    parser.add_argument("--research", action="store_true")
    parser.add_argument("--report", type=Path, default=Path("private/stress.json"))
    add_options(parser)
    args = parser.parse_args()
    if args.report.exists() or args.report.suffix != ".json":
        parser.error("Use a new JSON report path")
    engine, description = configure(args)
    if args.research:
        engine.diagnostics = True
        engine.streams = Streams()
    batch = []
    with closing(frames(str(args.video), video=True)) as stream:
        for frame in stream:
            batch.append((frame.time_ms, frame.hands))
            if len(batch) == 3000:
                break
    report = soak(engine, batch, args.cycles)
    report.update(strategy=description, research=args.research)
    result = json.dumps(report, indent=2, allow_nan=False)
    atomic_text(args.report, result)
    print(result)


if __name__ == "__main__":
    main()
