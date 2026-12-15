"""Shared, single-owner camera session and Tk delivery loop."""

from queue import Empty
import time
import tkinter as tk
from tkinter import font, ttk, filedialog
from pathlib import Path

from PIL import Image, ImageTk, ImageOps

from gesture.engine import Output
from gesture.support import Journal
from gesture.workers import CameraWorker, Voice

LIGHT = dict(
    bg="#edf2f4",
    card="#ffffff",
    ink="#122f3b",
    muted="#456172",
    button="#dce9ee",
    accent="#00675d",
    accent_ink="#00675d",
    alert="#9a3412",
    stage="#142d3b",
    highlight="#8af0ce",
)
DARK = dict(
    bg="#0a1923",
    card="#142d3b",
    ink="#f0f7fa",
    muted="#bbd2de",
    button="#2b4859",
    accent="#09695e",
    accent_ink="#89ecd4",
    alert="#ffb596",
    stage="#07141e",
    highlight="#9af5da",
)


class Window(tk.Tk):
    def __init__(self, engine, description, phrases, camera, dark=False):
        super().__init__()
        self.colors = DARK if dark else LIGHT
        self.configure(bg=self.colors["bg"])
        self.family = next(
            (f for f in ("Segoe UI", "DejaVu Sans") if f in font.families(self)),
            "Helvetica",
        )
        self.engine = engine
        self.journal = Journal()
        self.bind("<F4>", lambda e: self.support())
        self.description = description
        self.output = Output(engine.phrases(phrases), Voice())
        self.worker = self.photo = None
        self.closing = False
        self.error = ""
        self.camera_id = tk.IntVar(value=camera)
        self.voice = tk.BooleanVar(value=False)
        self.render_ms = 0.0
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda e: self.stop())
        self.bind(
            "<Control-Return>",
            lambda e: self.start() if not self.worker else self.pause(),
        )
        self.bind_class("Button", "<Return>", lambda e: e.widget.invoke())
        self.after(20, self.tick)

    def support(self):
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save device versions and event codes locally",
            initialfile="gesture-support.json",
            defaultextension=".json",
        )
        if path:
            try:
                if Path(path).exists() or Path(path).suffix.lower() != ".json":
                    raise ValueError
                self.journal.export(path, self.worker)
                self.notice.configure(
                    text="Support report saved locally. No messages, files or landmarks included."
                )
            except (ValueError, OSError):
                self.notice.configure(
                    text="Choose a new JSON file in a writable folder."
                )

    def face(self, size, bold=False):
        return self.family, -size, "bold" if bold else "normal"

    def label(self, parent, text, size=15, color="ink", bold=False, **kwargs):
        return tk.Label(
            parent,
            text=text,
            font=self.face(size, bold),
            fg=self.colors.get(color, color),
            bg=parent["bg"],
            anchor="w",
            justify="left",
            padx=0,
            pady=0,
            **kwargs,
        )

    def button(self, parent, text, command, primary=False, compact=False):
        c = self.colors
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=self.face(14 if compact else 15, True),
            cursor="hand2",
            fg="white" if primary else c["ink"],
            bg=c["accent"] if primary else c["button"],
            activebackground="#18475d",
            activeforeground="white",
            disabledforeground=c["muted"],
            relief="flat",
            borderwidth=0,
            padx=10 if compact else 16,
            pady=7 if compact else 10,
            highlightbackground=parent["bg"],
            highlightcolor=c["accent_ink"],
            highlightthickness=2,
        )

    def check(self, parent, text, var, command=None):
        return tk.Checkbutton(
            parent,
            text=text,
            variable=var,
            command=command,
            font=self.face(14),
            fg=self.colors["ink"],
            bg=parent["bg"],
            activebackground=self.colors["button"],
            activeforeground=self.colors["ink"],
            selectcolor=self.colors["card"],
            highlightcolor=self.colors["accent_ink"],
            cursor="hand2",
        )

    def stage(self, left):
        left.grid_propagate(False)
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        self.preview = tk.Canvas(left, bg=self.colors["stage"], highlightthickness=0)
        self.preview.grid(row=0, column=0, sticky="nsew")
        self.preview.bind(
            "<Configure>", lambda e: self.placeholder() if self.photo is None else None
        )
        self.pose = self.label(left, "Ready", 22, bold=True)
        self.pose.grid(row=1, column=0, sticky="ew", padx=16, pady=(10, 0))
        self.status = self.label(
            left, "Hold a pose, then change to the next one.", 15, "muted"
        )
        self.status.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 12))
        self.status.bind(
            "<Configure>",
            lambda e: self.status.configure(wraplength=max(1, e.width - 5)),
        )
        bar = tk.Frame(left, bg=self.colors["button"], height=6)
        bar.grid(row=3, column=0, sticky="ew")
        self.progress = tk.Frame(bar, bg=self.colors["accent_ink"])
        self.progress.place(relheight=1, relwidth=0)

    def controls(self, parent):
        self.start_button = self.button(
            parent, "Start camera", self.start, primary=True
        )
        self.pause_button = self.button(parent, "Pause", self.pause)
        self.stop_button = self.button(parent, "Stop", self.stop)
        for button in (self.start_button, self.pause_button, self.stop_button):
            button.pack(side="left", padx=(0, 7))
        self.camera = ttk.Combobox(
            parent,
            values=list(range(10)),
            textvariable=self.camera_id,
            width=3,
            state="readonly",
            font=self.face(16),
        )
        self.camera.pack(side="right", ipady=4)
        self.label(parent, "Camera", 15, "muted").pack(side="right", padx=9)
        self.buttons(False)

    def placeholder(self):
        canvas = self.preview
        canvas.delete("all")
        x, y = canvas.winfo_width() / 2, canvas.winfo_height() / 2
        mint = self.colors["highlight"]
        canvas.create_rectangle(x - 29, y - 41, x + 13, y - 10, width=2, outline=mint)
        canvas.create_polygon(
            x + 13,
            y - 31,
            x + 30,
            y - 39,
            x + 30,
            y - 12,
            x + 13,
            y - 20,
            outline=mint,
            fill="",
            width=2,
        )
        text = "Camera off"
        if self.worker:
            text = "Paused" if self.worker.paused else "Opening camera…"
        canvas.create_text(x, y + 18, text=text, fill="white", font=self.face(19, True))

    def buttons(self, running):
        self.start_button.configure(
            state="disabled" if running or self.closing else "normal",
            bg=self.colors["button" if running else "accent"],
        )
        self.camera.configure(state="disabled" if running else "readonly")
        for b in (self.pause_button, self.stop_button):
            b.configure(state="normal" if running else "disabled")

    def start(self):
        if self.worker or self.closing:
            return
        self.error = ""
        self.engine.interrupt()
        self.worker = CameraWorker(self.camera_id.get(), self.engine)
        self.buttons(True)
        self.placeholder()
        self.pose.configure(text="Starting…", fg=self.colors["ink"])
        self.status.configure(text="Keep one hand in view.")
        self.journal.add("start")
        try:
            self.worker.start()
        except RuntimeError:
            self.error = (
                "Could not start camera worker. Close other applications and try again."
            )
            self.finish()

    def flush_confirmed(self):
        """A session boundary cancels speech and partial holds, never committed text."""
        enabled = self.output.enabled
        self.output.enabled = False
        try:
            while True:
                try:
                    kind, _, value = self.worker.events.get_nowait()
                except Empty:
                    break
                if kind == "error":
                    self.error = value
                    self.worker.stop_event.set()
                else:
                    self.receive(value)
        finally:
            self.output.enabled = enabled

    def pause(self):
        if not self.worker or self.worker.stop_event.is_set():
            return
        paused = not self.worker.paused
        self.worker.pause(paused)
        self.journal.add("pause" if paused else "resume")
        self.output.speech.stop()
        self.flush_confirmed()
        self.pause_button.configure(text="Resume" if paused else "Pause")
        self.pose.configure(
            text="Paused" if paused else "Resuming…", fg=self.colors["ink"]
        )
        self.status.configure(
            text="Choose Resume to continue." if paused else "Hold one pose."
        )
        self.progress.place_configure(relwidth=0)
        self.photo = None
        self.placeholder()

    def stop(self):
        self.output.speech.stop()
        if self.worker:
            with self.worker.lock:
                self.worker.stop_event.set()
            self.flush_confirmed()
            self.status.configure(text="Stopping camera…")
            self.pause_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")

    def finish(self):
        self.journal.finish(self.worker, self.error)
        self.worker = None
        self.photo = None
        self.buttons(False)
        self.pause_button.configure(text="Pause")
        self.placeholder()
        self.pose.configure(
            text="Camera unavailable" if self.error else "Ready",
            fg=self.colors["alert" if self.error else "ink"],
        )
        self.status.configure(
            text=self.error or "Hold a pose, then change to the next one."
        )
        self.progress.place_configure(relwidth=0)

    def preview_image(self, frame, update):
        return Image.fromarray(frame.rgb)

    def render(self, frame, update, fps):
        canvas = self.preview
        w, h = max(4, canvas.winfo_width()), max(4, canvas.winfo_height())
        image = ImageOps.contain(
            self.preview_image(frame, update), (w, h), Image.Resampling.BILINEAR
        )
        if (
            self.photo is None
            or (self.photo.width(), self.photo.height()) != image.size
        ):
            self.photo = ImageTk.PhotoImage(image, master=self)
            canvas.delete("all")
            canvas.create_image(w / 2, h / 2, image=self.photo, tags="frame")
        else:
            self.photo.paste(image)
            canvas.coords("frame", w / 2, h / 2)
        d = update.decision
        uncertain = d.label == "Unknown"
        label = (
            "Try again"
            if uncertain
            else "Show one hand"
            if d.label == "No hand"
            else d.label
        )
        if self.pose["text"] != label:
            self.pose.configure(
                text=label, fg=self.colors["alert" if uncertain else "ink"]
            )
        if self.status["text"] != update.status:
            self.status.configure(text=update.status)
        self.progress.place_configure(relwidth=update.progress)

    def receive(self, label):
        self.output.confirm(label)

    def poll(self):
        """Optional workspace-specific completions."""

    def tick(self):
        worker = self.worker
        try:
            self.poll()
            if not self.output.speech.errors.empty():
                self.journal.add("speech_warning")
                error = self.output.speech.errors.get_nowait()
                self.voice.set(False)
                self.output.set_voice(False)
                self.notice.configure(text=error, fg=self.colors["alert"])
            if worker:
                while True:
                    try:
                        kind, epoch, value = worker.events.get_nowait()
                    except Empty:
                        break
                    if worker.stop_event.is_set():
                        continue
                    if kind == "error":
                        self.error = value
                        self.stop()
                    elif worker.epoch == epoch and not worker.paused:
                        self.receive(value)
                if not worker.stop_event.is_set() and not worker.is_alive():
                    self.journal.add("worker_exit")
                    self.error = (
                        "Camera stopped unexpectedly. Choose Start camera to retry."
                    )
                    self.stop()
                if worker.stop_event.is_set():
                    if not worker.is_alive():
                        self.finish()
                elif not worker.paused and (latest := worker.take()) is not None:
                    start = time.perf_counter()
                    self.render(*latest)
                    self.render_ms = (time.perf_counter() - start) * 1000
        except Exception as error:
            self.journal.add("preview_failure")
            self.error = str(error)
            self.notice.configure(
                text="Preview interrupted. Stop and restart the camera.",
                fg=self.colors["alert"],
            )
            self.stop()
        if self.closing and (
            (not self.worker and not self.output.speech.is_alive())
            or time.monotonic() > self.deadline
        ):
            self.destroy()
            return
        self.after(20, self.tick)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.deadline = time.monotonic() + 2
        self.stop()
        self.output.speech.close()
        self.start_button.configure(state="disabled")
