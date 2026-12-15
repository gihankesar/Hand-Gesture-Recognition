"""Studio review window. Only one projection job may be in flight."""

from collections import deque
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from gesture.inspection import inspect
from gesture.rules import GESTURES
from .monitor import projection


def draw(hands, mode, rotation, indices, trace, position, labels, distribution):
    image = Image.new("RGB", (864, 368), "#08151f")
    pen = ImageDraw.Draw(image)
    w = 286
    h = 253 if len(hands) <= 1 else 125
    for i, hand in enumerate(hands[:2]):
        view = getattr(hand.views(), mode)
        for j, local in enumerate((False, True)):
            tile = projection(
                hand, view, mode, local, indices, (w, h), rotation=rotation
            )
            image.paste(tile, (j * (w + 3), i * (h + 3)))
    pen.text((593, 8), "Motion path · screen coordinates", fill="#9cf4d6")
    if trace is not None and len(trace) > 1:
        xy = np.asarray(trace)
        xy = (xy - xy.min(axis=0) - np.ptp(xy, axis=0) / 2) * min(
            240 / max(0.1, np.ptp(xy[:, 0])), 110 / max(0.1, np.ptp(xy[:, 1]))
        ) + (720, 88)
        pen.line([tuple(x) for x in xy], fill="#5686a4", width=2)
        x, y = xy[position]
        pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ffbd73")
    pen.text((593, 162), "Image tilt · 10 degree bins", fill="#9cf4d6")
    for i, v in enumerate(distribution):
        x = 594 + i * 28
        pen.rectangle(
            (x, 241 - 52 * v / max(1, max(distribution)), x + 22, 241), fill="#5ddcc2"
        )
    pen.text(
        (594, 245),
        "0°                                                             90°",
        fill="white",
    )
    pen.text(
        (8, 274),
        "Prediction timeline · grey indicates a missing or unsupported pose",
        fill="white",
    )
    colors = dict(
        zip(GESTURES, ["#6ce3bf", "#e2c270", "#fa8e98", "#9ba6ff", "#60c8fa"])
    )
    for i, label in enumerate(labels):
        pen.rectangle(
            (8 + 848 * i / len(labels), 298, 8 + 848 * (i + 1) / len(labels), 318),
            fill=colors.get(
                label, "#feac77" if label.startswith("Sweep") else "#446277"
            ),
        )
    for i, (key, value) in enumerate([*colors.items(), ("Motion", "#feac77")]):
        pen.text((10 + 137 * i, 332), key, fill=value)
    return image


class Explorer(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app, bg=app.colors["bg"])
        self.app = app
        self.title("Gesture Studio · Explore")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.cancel = Event()
        self.session = None
        self.pending = self.loading = self.playing = False
        self.live = ()
        self.path = deque(maxlen=100)
        self.timeline = deque(maxlen=180)
        self.angles = (0, 0)
        self.dirty = True
        bar = app.panel(self, "bg")
        bar.pack(fill="x", padx=10, pady=6)
        for title, action in [
            ("Open session", self.open),
            ("Live", self.use_live),
            ("Play / pause", self.play),
            ("Reset view", self.reset),
        ]:
            app.button(bar, title, action, title == "Open session", True).pack(
                side="left", padx=3
            )
        self.mode = ttk.Combobox(
            bar, state="readonly", values=["image3d", "world3d"], width=10
        )
        self.mode.set("image3d")
        self.mode.bind("<<ComboboxSelected>>", self.changed)
        self.mode.pack(side="left", padx=6)
        self.indices = tk.BooleanVar(self)
        app.check(bar, "Joint IDs", self.indices, self.changed).pack(side="left")
        self.status = app.label(
            self,
            "Live · drag to rotate camera and local views together",
            15,
            "accent_ink",
            True,
        )
        self.status.pack(fill="x", padx=16)
        self.canvas = tk.Canvas(
            self, width=864, height=368, bg=app.colors["stage"], highlightthickness=0
        )
        self.canvas.pack(padx=10, pady=6)
        self.canvas.bind("<ButtonPress-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.rotate)
        self.slider = tk.Scale(
            self,
            from_=0,
            to=0,
            orient="horizontal",
            showvalue=False,
            command=self.changed,
            bg=app.colors["card"],
            highlightthickness=0,
        )
        self.slider.pack(fill="x", padx=12)
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("<Right>", lambda e: self.step(1))
        self.bind("<Escape>", lambda e: self.close())
        correction = app.panel(self, "bg")
        correction.pack(fill="x", padx=12, pady=4)
        app.label(correction, "Drag to rotate   ·   ← / → step", 14, "muted").pack(
            side="left"
        )
        self.new_label = ttk.Combobox(correction, width=15, state="readonly")
        app.button(correction, "Save corrected copy", self.correct, compact=True).pack(
            side="right"
        )
        self.new_label.pack(side="right", padx=10)
        self.note = app.label(
            self,
            "Open a private static or motion session to inspect frames.",
            14,
            "muted",
            wraplength=850,
        )
        self.note.pack(fill="x", padx=12, pady=(0, 8))
        self.after(50, self.refresh)

    def changed(self, *args):
        self.dirty = True

    def reset(self):
        self.angles = (0, 0)
        self.changed()

    def start_drag(self, event):
        self.drag = (event.x, event.y, *self.angles)

    def rotate(self, event):
        x, y, a, b = self.drag
        self.angles = (a + event.x - x, b + event.y - y)
        self.changed()

    def use_live(self):
        self.playing = False
        self.session = None
        self.slider.configure(to=0)
        self.note.configure(text="Camera and hand-local views · Drag to rotate")
        self.changed()

    def observe(self, hands, update):
        if self.session:
            return
        self.live = tuple(hands)
        self.timeline.append(update.decision.label)
        if len(hands) == 1 and hands[0].image is not None:
            self.path.append(
                np.mean(hands[0].image[[0, 5, 9, 13, 17], :2], axis=0)
                * (hands[0].width, hands[0].height)
            )
        else:
            self.path.clear()
        obs = update.observation
        if obs and obs.motion:
            self.note.configure(
                text=f"Motion estimate · {obs.motion.label} · {len(obs.motion.ticks)} observations"
            )
        self.changed()

    def failed(self, exc):
        self.loading = self.pending = False
        if not self.cancel.is_set():
            self.note.configure(text=str(exc)[:130])

    def open(self):
        if self.loading:
            return
        name = filedialog.askopenfilename(
            parent=self, filetypes=[("Landmark sessions", "*.jsonl")]
        )
        if name:
            self.loading = True
            self.playing = False
            cancel = self.cancel
            self.note.configure(text="Validating local session…")
            self.app.run_io(lambda: inspect(name, cancel), self.loaded, self.failed)

    def loaded(self, session):
        if self.cancel.is_set():
            return
        self.loading = False
        self.session = session
        self.slider.configure(to=len(session.steps) - 1)
        self.slider.set(0)
        self.new_label.configure(values=session.labels)
        self.new_label.set("")
        self.note.configure(text=session.summary)
        self.changed()

    def correct(self):
        session = self.session
        if not session or self.new_label.get() not in session.labels:
            self.note.configure(
                text="Open a session and choose a replacement label first."
            )
            return
        index = session.steps[self.slider.get()].index
        label = self.new_label.get()
        name = filedialog.asksaveasfilename(
            parent=self,
            title="Export corrected evaluation copy",
            defaultextension=".jsonl",
        )
        if name:

            def done(_):
                if not self.cancel.is_set():
                    self.note.configure(
                        text="New evaluation copy saved. Reopen this copy to make further corrections."
                    )

            self.app.run_io(
                lambda: session.corrected(index, label, Path(name)), done, self.failed
            )

    def step(self, delta):
        if self.session:
            self.slider.set(
                max(0, min(len(self.session.steps) - 1, self.slider.get() + delta))
            )
            self.changed()

    def play(self):
        if not self.session:
            return
        self.playing = not self.playing
        if self.playing and self.slider.get() == len(self.session.steps) - 1:
            self.slider.set(0)
        self.changed()

    def refresh(self):
        if self.cancel.is_set():
            return
        if not self.pending and self.dirty:
            self.pending = True
            self.dirty = False
            if self.session:
                i = self.slider.get()
                step = self.session.steps[i]
                row = self.session.rows[step.index]
                batch = (step.hand,)
                timeline = [
                    s.label for s in self.session.steps[max(0, i - 179) : i + 1]
                ]
                trace = step.trace
                pos = step.position
                hist = self.session.distribution
                self.status.configure(
                    text=f"Frame {i + 1}/{len(self.session.steps)}    {step.elapsed} ms    Target {row['label']}    Estimate {step.label}    {row['handedness']} · {row['target_deg']}° · {row['distance']}"
                )
            else:
                batch = self.live
                timeline = list(self.timeline)
                trace = list(self.path)
                pos = -1
                hist = []
                self.status.configure(
                    text="Live   ·   "
                    + (" + ".join(h.handedness for h in batch) or "Waiting for a hand")
                )
            args = (
                batch,
                self.mode.get(),
                self.angles,
                self.indices.get(),
                trace,
                pos,
                timeline,
                hist,
            )
            self.app.run_io(lambda: draw(*args), self.display, self.failed)
        self.after(75, self.refresh)

    def display(self, image):
        self.pending = False
        if self.cancel.is_set():
            return
        self.photo = ImageTk.PhotoImage(image, master=self)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        if self.playing and self.session:
            if self.slider.get() == len(self.session.steps) - 1:
                self.playing = False
            else:
                self.step(1)

    def close(self):
        self.cancel.set()
        self.session = None
        self.live = ()
        self.app.explorer = None
        self.destroy()
