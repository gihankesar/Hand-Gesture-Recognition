"""Studio-only capture controls. File loading and validation run outside Tk."""

from collections import Counter
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, ttk

from gesture.motion import MAX_FRAMES, MotionGuide
from gesture.preferences import private_dir
from gesture.records import Guide, identifier, save
from gesture.vocabulary import ACTIVE, MOTIONS


class Segment:
    """Access only under the camera worker lock until detached."""

    def __init__(self):
        self.frames = []
        self.error = ""

    def __call__(self, frame, update):
        if self.error:
            return
        if len(frame.hands) != 1:
            self.error = "Keep exactly one hand visible. Start a new clip."
        elif len(self.frames) >= MAX_FRAMES:
            self.error = "Clip too long. Try a shorter movement."
        else:
            self.frames.append((frame.time_ms, frame.hands[0]))


def coverage(guide):
    counts = Counter()
    missing = Counter(guide.plan)
    invalid = skipped = 0
    for row in guide.rows:
        if row["skipped"]:
            skipped += 1
        elif guide.complete_pair(row):
            counts[row["label"]] += 1
            missing[(row["label"], row["target_deg"], row["distance"])] -= 1
        else:
            invalid += 1
    pending = [f"{g} {a}° {d} ×{n}" for (g, a, d), n in missing.items() if n]
    return (
        counts,
        f"{sum(counts.values())} complete  ·  {invalid} invalid  ·  {skipped} skipped\nMissing conditions  ·  "
        + (", ".join(pending) or "None"),
    )


class Dataset:
    def __init__(self, app):
        self.app = app
        self.tab = tab = app.tab("Dataset")
        self.guide = None
        self.busy = False
        self.last = None
        self.segment = None
        app.label(tab, "Private dataset", 18, bold=True).pack(anchor="w")
        app.label(
            tab,
            "Use anonymous codes only. Save landmarks only with consent.",
            13,
            "muted",
            wraplength=420,
        ).pack(anchor="w", pady=4)
        form = app.panel(tab)
        form.pack(fill="x")
        self.fields = []
        for i, (name, default) in enumerate(
            [
                ("Participant", ""),
                ("Session", ""),
                ("Lighting", "indoor"),
                ("Type", ("Static", "Dynamic")),
            ]
        ):
            app.label(form, name, 13).grid(row=0, column=i, sticky="w")
            form.columnconfigure(i, weight=1)
            if isinstance(default, tuple):
                entry = ttk.Combobox(form, values=default, width=9, state="readonly")
                entry.current(0)
            else:
                entry = ttk.Entry(form, width=9)
                entry.insert(0, default)
            entry.grid(row=1, column=i, sticky="ew", padx=(0, 5))
            self.fields.append(entry)
        bar = app.panel(tab)
        bar.pack(fill="x", pady=7)
        app.button(bar, "Open / resume", self.open, compact=True).pack(side="left")
        app.button(bar, "Private export", self.export, compact=True).pack(side="right")
        self.prompt = app.label(
            tab,
            "Enter codes and open a session.",
            15,
            "accent_ink",
            True,
            wraplength=430,
        )
        self.prompt.pack(anchor="w")
        self.hint = app.label(
            tab,
            "Use the same codes to validate and resume a session.",
            14,
            "muted",
            wraplength=415,
        )
        self.hint.pack(anchor="w", pady=4)
        buttons = app.panel(tab)
        buttons.pack(fill="x", pady=4)
        self.take = app.button(buttons, "Capture", self.capture, True, True)
        self.take.pack(side="left")
        for name, action in [
            ("Undo", self.undo),
            ("Skip", self.skip),
            ("Cancel", self.cancel),
        ]:
            app.button(buttons, name, action, compact=True).pack(side="left", padx=3)
        self.chart = tk.Canvas(
            tab, height=121, highlightthickness=0, bg=app.colors["stage"]
        )
        self.chart.pack(fill="x", pady=4)
        self.report = app.text(tab)
        self.report.pack(fill="both", expand=True)

    def run(self, task):
        self.busy = True
        self.app.message("Checking and saving local data…")

        def done(result):
            self.busy = False
            if result is not None:
                self.guide = result
            self.refresh()
            self.app.message("Local data checked.")

        def failed(error):
            self.busy = False
            self.app.message(error, True)

        self.app.run_io(task, done, failed)

    def open(self):
        if self.busy or self.segment:
            return self.app.message("Finish or cancel the current operation first.")
        try:
            p, s, light, kind = [identifier(e.get().strip()) for e in self.fields]
        except ValueError as exc:
            return self.app.message(exc, True)
        cls = MotionGuide if kind == "Dynamic" else Guide
        path = (
            private_dir()
            / "captures"
            / ("participant-" + p)
            / ("session-" + s + "-" + kind + ".jsonl")
        )
        self.run(
            lambda: cls(path, p, s, repeats=1, resume=path.exists(), lighting=light)
        )

    def refresh(self):
        g = self.guide
        if not g:
            return
        prefix = (
            f"{g.participant} / {g.session} · {g.lighting} · {g.index}/{len(g.plan)}"
        )
        self.prompt.configure(text=prefix)
        if g.condition:
            label, angle, distance = g.condition
            entry = ACTIVE.get(label) or MOTIONS.get(label)
            self.hint.configure(
                text=f"{label} · {angle}° · {distance}\n"
                + (
                    entry.description
                    if entry
                    else "Show an unsupported pose or movement."
                )
            )
        else:
            self.hint.configure(
                text="Session complete. Undo to retake the last prompt."
            )
        self.take.configure(
            text="Start clip" if isinstance(g, MotionGuide) else "Capture"
        )
        counts, summary = coverage(g)
        chart = self.chart
        chart.delete("all")
        for i, label in enumerate(g.labels):
            y = 11 + 20 * i
            chart.create_text(10, y, text=label, fill="white", anchor="w")
            chart.create_rectangle(
                130, y - 5, 130 + counts[label] * 33, y + 5, fill="#71dec9", outline=""
            )
            chart.create_text(350, y, text=str(counts[label]), fill="white")
        self.app.show(self.report, summary)

    def ready(self):
        if not self.guide or self.busy or self.segment:
            self.app.message("Open a session and finish or cancel any current capture.")
            return False
        return True

    def capture(self):
        if self.segment:
            clip = self.segment
            self.cancel()
            if clip.error:
                return self.app.message(clip.error, True)

            def store_clip():
                self.guide.capture(clip.frames)

            self.run(store_clip)
            return
        if not self.ready() or not self.guide.condition:
            return
        worker = self.app.worker
        if (
            not worker
            or worker.paused
            or not self.last
            or time.monotonic() - self.last[0] > 0.4
        ):
            return self.app.message("Start the camera and show one hand.")
        if isinstance(self.guide, MotionGuide):
            self.segment = Segment()
            with worker.lock:
                worker.on_frame = self.segment
            self.take.configure(text="End clip")
            self.app.message("Recording movement in memory. End the clip to save.")
        else:
            hands = self.last[1]
            self.last = None

            def store():
                self.guide.capture(hands)

            self.run(store)

    def cancel(self):
        if self.segment:
            worker = self.app.worker
            if worker:
                with worker.lock:
                    worker.on_frame = None
            self.segment = None
            self.take.configure(text="Start clip")
            self.refresh()
            self.app.message("Recording stopped.")

    def observe(self, frame):
        self.last = (time.monotonic(), frame.hands)
        if self.segment:
            if self.segment.error:
                error = self.segment.error
                self.cancel()
                self.app.message(error, True)
            else:
                self.prompt.configure(
                    text=f"Recording   ·   {len(self.segment.frames)} / {MAX_FRAMES} frames"
                )

    def skip(self):
        if self.ready() and self.guide.condition:
            self.run(lambda: self.guide.skip(640, 480))

    def undo(self):
        if self.ready():
            self.run(self.guide.undo)

    def export(self):
        if not self.ready():
            return
        path = filedialog.asksaveasfilename(
            parent=self.app,
            title="Export sensitive landmarks locally",
            defaultextension=".jsonl",
        )
        if path:
            target = Path(path)
            if target.exists() or target.suffix.lower() != ".jsonl":
                return self.app.message("Choose a new .jsonl file.", True)
            self.run(lambda: save(target, self.guide.rows))
