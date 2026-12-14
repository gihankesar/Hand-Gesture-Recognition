"""A short, voluntary calibration check with a separate repetition pass."""

from collections import deque
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

from gesture.fitting import PLAN, Reading, check, suggest
from gesture.vocabulary import ACTIVE


class Wizard(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app, bg=app.colors["card"])
        self.app = app
        self.title("Comfort and camera setup")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda e: self.close())
        self.window = deque(maxlen=8)
        self.samples = []
        self.last = 0
        self.prompt = app.label(self, "", 20, bold=True)
        self.prompt.pack(anchor="w", padx=18, pady=12)
        self.guide = app.label(self, "", 15, wraplength=380)
        self.guide.pack(anchor="w", padx=18)
        self.feedback = app.label(
            self, "Start the camera in Studio.", 14, "accent_ink", wraplength=380
        )
        self.feedback.pack(anchor="w", padx=18, pady=10)
        app.label(
            self, "Preferred hold in ms · more time may help with jitter", 14, "muted"
        ).pack(anchor="w", padx=18)
        self.hold = ttk.Combobox(self, values=(450, 600, 800), state="readonly")
        self.hold.set(
            str(app.engine.gate.hold_ms)
            if app.engine.gate.hold_ms in (450, 600, 800)
            else "600"
        )
        self.hold.pack(fill="x", padx=18, pady=6)
        bar = app.panel(self)
        bar.pack(fill="x", padx=14, pady=10)
        self.next = app.button(bar, "Sample", self.capture, True, True)
        self.next.pack(side="left")
        app.button(bar, "Back", self.back, compact=True).pack(side="left", padx=4)
        app.button(bar, "Cancel", self.close, compact=True).pack(side="left")
        self.refresh()

    def refresh(self):
        self.window.clear()
        i = len(self.samples)
        if i == len(PLAN):
            self.prompt.configure(text="Review proposal")
            self.guide.configure(
                text="Check all poses and an unsupported pose. Review only fills the Studio form. Stop the camera before Apply."
            )
            self.next.configure(text="Review")
            return
        name = PLAN[i]
        self.next.configure(text="Sample")
        self.prompt.configure(
            text=f"{i + 1}/{len(PLAN)}    {'Set up' if i < 4 else 'Check'}   ·   {name}"
        )
        self.guide.configure(
            text=ACTIVE[name].description
            if name in ACTIVE
            else "Show an unsupported pose such as three fingers. Avoid any discomfort."
        )

    def observe(self, frame, update):
        trace = update.diagnostics or {}
        v = trace.get("views")
        q = trace.get("quality")
        if time.monotonic() - self.last > 0.25:
            self.window.clear()
        self.last = time.monotonic()
        if not v or not v.image3d.valid or len(self.samples) == len(PLAN):
            self.window.clear()
            return
        light = float(np.mean(frame.rgb[::20, ::20]))
        sample = Reading(
            v.handedness, v.image3d.features, q.span, q.tilt, light, q.speed, q.drift
        )
        self.window.append(sample)

    def back(self):
        if self.samples:
            self.samples.pop()
        self.refresh()

    def capture(self):
        try:
            if len(self.samples) == len(PLAN):
                settings = suggest(self.samples, int(self.hold.get()))
                self.app.fill(settings)
                self.app.message(
                    "Proposal ready. Stop camera and review thresholds before Apply."
                )
                self.close()
                return
            if (
                time.monotonic() - self.last > 0.35
                or not self.app.worker
                or self.app.worker.paused
            ):
                raise ValueError("Start or resume the camera first.")
            r = check(self.window, self.samples[0].side if self.samples else None)
            self.samples.append(r)
            self.feedback.configure(
                text=f"Saved in memory · {r.side} · span {r.span:.0%} · light {r.brightness:.0f}/255"
            )
            self.refresh()
        except ValueError as exc:
            self.feedback.configure(text=str(exc))

    def close(self):
        self.app.wizard = None
        self.app.collection_boundary()
        self.destroy()
