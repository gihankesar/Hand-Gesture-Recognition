"""Studio-only projections and local performance counters."""

from collections import deque
import csv
from io import StringIO
import time

import numpy as np
from PIL import Image, ImageDraw

from gesture.preferences import atomic_text
from gesture.views import coordinates

EDGES = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (17, 0)] + [
    (i, i + 1) for base in (1, 5, 9, 13, 17) for i in range(base, base + 3)
]
AXES = ("#ff967e", "#74fac8", "#80bdff")


def skeleton(draw, points, indices):
    for i, j in EDGES:
        draw.line((tuple(points[i]), tuple(points[j])), fill="#14dfb3", width=3)
    for i, (x, y) in enumerate(points):
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#fff2aa", outline="#0f3444")
        if indices:
            draw.text(
                (x + 4, y - 10),
                str(i),
                fill="white",
                stroke_width=1,
                stroke_fill="#0c2631",
            )


def overlay(frame, indices):
    image = Image.fromarray(frame.rgb)
    draw = ImageDraw.Draw(image)
    for hand in frame.hands:
        points = coordinates(hand.image)
        if points is not None:
            skeleton(draw, points[:, :2] * image.size, indices)
    return image


def projection(hand, view, mode, local, indices, size=(260, 175), rotation=(0.0, 0.0)):
    """Oblique projection. Basis axes and points use the same transform."""
    image = Image.new("RGB", size, "#0d2130")
    draw = ImageDraw.Draw(image)
    draw.text((8, 5), mode + (" / local" if local else " / camera"), fill="#aae7df")
    if not view.valid:
        draw.text((8, 40), view.status, fill="#ff967e")
        return image
    basis = view.local
    if local:
        points = basis.coordinates
        axes = np.eye(3)
    else:
        raw = (
            hand.world
            if mode == "world3d"
            else hand.image * (hand.width, hand.height, hand.width)
        )
        points = (raw - basis.origin) / basis.scale
        axes = basis.basis.T
    transform = np.array([[1, 0], [0, -1 if local else 1], [0.52, -0.42]])
    yaw, pitch = np.radians(rotation)
    sy, cy = np.sin(yaw), np.cos(yaw)
    sx, cx = np.sin(pitch), np.cos(pitch)
    rotate = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array(
        [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    )
    projected = np.vstack([points, axes * 0.6]) @ rotate @ transform
    extent = np.maximum(np.ptp(projected, axis=0), 0.01)
    scale = min((size[0] - 44) / extent[0], (size[1] - 55) / extent[1])
    xy = (projected - projected.min(axis=0) - extent / 2) * scale + np.array(
        [size[0] / 2, size[1] / 2 + 9]
    )
    skeleton(draw, xy[:21], indices)
    for name, color, tip in zip("XYZ", AXES, xy[21:]):
        draw.line((tuple(xy[0]), tuple(tip)), fill=color, width=3)
        draw.text(tuple(tip), name, fill=color, stroke_width=1, stroke_fill="#0d2130")
    return image


def details(update):
    d = update.decision
    trace = update.diagnostics or {}
    ml = trace.get("model")
    margin = trace.get("margin")
    model = ml.label if ml else "inactive"
    disagreement = d.conflict
    if "thumb" in trace:
        s = trace["thumb"]
        disagreement = s is not None and s < -margin
        model = (
            "unavailable"
            if s is None
            else "Open Palm"
            if s > margin
            else "Four Fingers"
            if s < -margin
            else "uncertain"
        )
    score = "—" if d.score is None else f"{d.score:.3f}"
    lines = [
        f"{update.geometry}    |    Rule {trace.get('rule', '—')}    |    Model {model}",
        f"Final {d.label}    |    Score {score}    |    Threshold {margin if margin is not None else '—'}",
        f"{'Disagreement  ·  ' if disagreement else ''}{d.reason}",
        f"Candidate {update.candidate or '—'}    |    Confirmed {update.confirmed or '—'}",
    ]
    if observation := update.observation:
        if pair := observation.pair:
            lines.extend(
                [
                    f"Tracks {pair.ids}   {pair.sides}",
                    f"Poses {pair.labels}",
                    f"Separation {pair.distance:.2f} widths    angle {pair.angle:.1f}°",
                    f"Normals {pair.normal_angle:.0f}°   synchrony {pair.synchrony:.2f}",
                    f"Research only · {pair.hypothesis}",
                ]
            )
        if observation.moving:
            lines.append("Movement in progress")
        if observation.ambiguous:
            lines.append("Ambiguous tracks")
    if quality := trace.get("quality"):
        lines.append(
            f"Span {quality.span:.0%}    Speed {quality.speed:.1f} widths/s    Bone change {quality.drift:.0%}"
        )
        lines.append("Quality · " + (", ".join(quality.warnings) or "passes checks"))
        if trace["candidate_pose"] != "Unknown":
            lines.append(f"Research only · {trace['candidate_pose']}")
    views = trace.get("views")
    if views:
        for name, label in trace.get("rules", {}).items():
            view = getattr(views, name)
            lines.append(f"{name}   /   {view.status}   /   rules → {label}")
            if view.valid:
                f = view.features
                normal = ", ".join(f"{x:+.2f}" for x in view.local.basis[:, 2])
                lines.extend(
                    [
                        f"Normal ({normal})   Tilt {view.local.palm_orientation:.1f}°",
                        "PIP  "
                        + "  ".join(f"{x:.0f}°" for x in f.pip)
                        + "    DIP  "
                        + "  ".join(f"{x:.0f}°" for x in f.dip),
                        f"Thumb IP {f.thumb_ip:.0f}°    Pinch {f.thumb_index_gap:.2f}    Spread {f.spread:.2f}",
                    ]
                )
    return "\n".join(lines)


class Monitor:
    FIELDS = (
        "fps",
        "camera_ms",
        "detector_ms",
        "geometry_ms",
        "classifier_ms",
        "temporal_ms",
        "render_ms",
        "engine_ms",
    )

    def __init__(self):
        self.history = deque(maxlen=180)
        self.recording = False
        self.rows = []
        self.cpu = self.memory = None
        self.last_poll = 0.0
        try:
            import psutil

            self.process = psutil.Process()
            self.process.cpu_percent()
        except (ImportError, OSError):
            self.process = None

    def sample(self, worker, frame, update, fps, render_ms, voice):
        now = time.monotonic()
        if self.process and now - self.last_poll > 1:
            self.last_poll = now
            try:
                self.cpu = self.process.cpu_percent()
                self.memory = self.process.memory_info().rss / 2**20
            except Exception:
                self.process = None
        values = (
            fps,
            frame.camera_ms,
            frame.detection_ms,
            update.geometry_ms,
            update.classifier_ms,
            update.temporal_ms,
            render_ms,
            update.elapsed_ms,
        )
        self.history.append(values)
        row = dict(
            time_ms=frame.time_ms,
            **dict(zip(self.FIELDS, values)),
            processed=worker.processed,
            dropped_previews=worker.dropped,
            event_queue=worker.events.qsize(),
            speech_queue=voice.requests.qsize(),
            speech_wait_ms=voice.wait_ms,
            speech_dispatch_ms=voice.dispatch_ms,
            speech_playback_ms=voice.playback_ms,
            cpu_pct=self.cpu,
            rss_mib=self.memory,
        )
        if self.recording:
            self.rows.append(row)
            if len(self.rows) >= 18000:
                self.recording = False
        return row

    def summary(self):
        if not self.history:
            return []
        a = np.array(self.history)
        return list(
            zip(self.FIELDS, a.mean(axis=0), *np.percentile(a, [50, 95, 99], axis=0))
        )

    @staticmethod
    def export(path, rows):
        if not rows:
            raise ValueError("No recorded samples")
        file = StringIO()
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(path, file.getvalue())
