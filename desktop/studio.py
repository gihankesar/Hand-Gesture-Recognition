"""Gesture Studio, an explicit local engineering workspace."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import time
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import ImageTk

from .teach import Teach
from .dataset import Dataset
from .laboratory import Laboratory
from .monitor import Monitor, details, overlay, projection
from .window import Window
from gesture.calibration import Calibration
from gesture.streams import Streams
from gesture.rules import Thresholds


class Studio(Window):
    def __init__(self, engine, description, phrases, camera=0):
        engine.diagnostics = True
        if not engine.streams:
            engine.streams = Streams()
        super().__init__(engine, description, phrases, camera, dark=True)
        self.title("Gesture Studio")
        self.geometry(
            f"{min(1220, self.winfo_screenwidth() - 40)}x{min(800, self.winfo_screenheight() - 75)}"
        )
        self.minsize(1010, 650)
        self.monitor = Monitor()
        self.previous = None
        self.transitions = deque(maxlen=12)
        self.repaint = 0.0
        self.jobs = []
        self.io = ThreadPoolExecutor(max_workers=2, thread_name_prefix="studio-files")
        self.columnconfigure(0, weight=1, uniform="halves")
        self.columnconfigure(1, weight=1, uniform="halves")
        self.rowconfigure(1, weight=1)
        header = self.panel(self, "bg")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=12)
        self.label(header, "Gesture Studio", 23, bold=True).pack(side="left")
        self.explorer = None
        self.wizard = None
        self.previous_profile = None
        self.button(header, "Explore 3D", self.explore, compact=True).pack(
            side="left", padx=20
        )
        self.source = self.label(header, description, 15, "accent_ink", True)
        self.source.pack(side="right")
        left = self.panel(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(16, 6))
        self.stage(left)
        bar = self.panel(self, "bg")
        bar.grid(row=2, column=0, sticky="ew", padx=(16, 6), pady=8)
        self.draw_hand = tk.BooleanVar(value=True)
        self.indices = tk.BooleanVar(value=False)
        self.local = tk.BooleanVar(value=True)
        for name, v in (
            ("Skeleton", self.draw_hand),
            ("Indices", self.indices),
            ("Local axes", self.local),
        ):
            self.check(bar, name, v).pack(side="left", padx=3)
        self.check(
            bar, "Speech", self.voice, lambda: self.output.set_voice(self.voice.get())
        ).pack(side="right")
        controls = self.panel(self, "bg")
        controls.grid(row=3, column=0, sticky="ew", padx=(16, 6), pady=(0, 7))
        self.controls(controls)
        self.notice = self.label(
            self, "Local workspace   ·   No automatic uploads", 14, "muted"
        )
        self.notice.grid(
            row=4, column=0, columnspan=2, sticky="ew", padx=16, pady=(2, 10)
        )
        self.book = ttk.Notebook(self)
        self.book.grid(row=1, column=1, rowspan=3, sticky="nsew", padx=(6, 16))
        self.live = self.tab("Live")
        self.live.columnconfigure(0, weight=1)
        self.live.rowconfigure(1, weight=1)
        pair = self.panel(self.live)
        pair.grid(row=0, column=0, sticky="ew")
        self.images = [self.label(pair, "Image3D"), self.label(pair, "World3D")]
        for label in self.images:
            label.pack(side="left", expand=True, fill="both", padx=2)
        info = self.panel(self.live)
        info.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.readout = self.text(info)
        scroll = ttk.Scrollbar(info, command=self.readout.yview)
        self.readout.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.readout.pack(side="left", fill="both", expand=True)
        self.show(
            self.readout,
            "Start the camera to inspect a hand.\nX red    Y green    Z blue (palm normal)",
        )
        self.transition = self.label(
            self.live, "No transitions yet", 14, "accent_ink", wraplength=430
        )
        self.transition.grid(row=2, column=0, sticky="ew", pady=5)
        self.performance = self.tab("Performance")
        self.build_performance()
        self.calibration = self.tab("Calibration")
        self.build_calibration()
        self.dataset = Dataset(self)
        self.lab = Laboratory(self)
        self.teach = Teach(self)
        self.muted_capture = False
        self.book.bind("<<NotebookTabChanged>>", self.switch)

    def explore(self):
        if self.explorer:
            self.explorer.lift()
        else:
            from .explorer import Explorer

            self.explorer = Explorer(self)

    def switch(self, event):
        if self.book.select() != str(self.dataset.tab):
            self.dataset.cancel()
        self.teach.latest = None
        self.collection_boundary()

    def collection_boundary(self):
        current = self.collecting()
        if self.muted_capture != current:
            if self.worker and not self.worker.paused:
                self.worker.pause(True)
                self.flush_confirmed()
                self.worker.pause(False)
            self.muted_capture = current
        if current:
            self.voice.set(False)
            self.output.set_voice(False)

    def collecting(self):
        return self.wizard is not None or self.book.select() in (
            str(self.dataset.tab),
            str(self.teach.tab),
        )

    def pause(self):
        self.dataset.cancel()
        self.teach.latest = None
        if self.explorer and not self.explorer.session:
            self.explorer.live = ()
            self.explorer.path.clear()
            self.explorer.changed()
        self.dataset.last = None
        super().pause()
        for label in self.images:
            label.configure(image="")
        self.show(
            self.readout,
            "Paused." if self.worker and self.worker.paused else "Waiting for a hand.",
        )

    def stop(self):
        self.dataset.cancel()
        self.teach.latest = None
        if self.explorer and not self.explorer.session:
            self.explorer.live = ()
            self.explorer.path.clear()
            self.explorer.changed()
        self.dataset.last = None
        super().stop()

    def panel(self, parent, color="card"):
        return tk.Frame(parent, bg=self.colors[color])

    def tab(self, title):
        frame = tk.Frame(self.book, bg=self.colors["card"], padx=12, pady=10)
        self.book.add(frame, text=" " + title + " ")
        return frame

    def text(self, parent):
        return tk.Text(
            parent,
            height=5,
            width=12,
            wrap="word",
            fg=self.colors["ink"],
            bg=parent["bg"],
            highlightthickness=0,
            relief="flat",
            font=self.face(14),
            spacing3=4,
            state="disabled",
        )

    @staticmethod
    def show(widget, value):
        top = widget.yview()[0]
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")
        widget.yview_moveto(top)

    def message(self, value, error=False):
        self.notice.configure(
            text=str(value)[:115], fg=self.colors["alert" if error else "muted"]
        )

    def run_io(self, task, done, failed=None):
        self.jobs.append((self.io.submit(task), done, failed))

    def poll(self):
        for job, done, failed in self.jobs.copy():
            if job.done():
                self.jobs.remove((job, done, failed))
                try:
                    done(job.result())
                except Exception as exc:
                    self.journal.add("analysis_failure")
                    failed(exc) if failed else self.message(exc, True)

    def preview_image(self, frame, update):
        return (
            overlay(frame, self.indices.get())
            if self.draw_hand.get()
            else super().preview_image(frame, update)
        )

    def receive(self, label):
        if self.muted_capture or self.collecting():
            return
        super().receive(label)
        self.message("Confirmed   ·   " + self.output.transcript.messages[-1])

    def render(self, frame, update, fps):
        self.dataset.observe(frame)
        if self.wizard:
            self.wizard.observe(frame, update)
        if self.explorer:
            self.explorer.observe(frame.hands, update)
        if self.book.select() == str(self.teach.tab):
            self.teach.observe(update)
        start = time.perf_counter()
        super().render(frame, update, fps)
        label = update.decision.label
        if label != self.previous:
            self.transitions.append(label)
            self.previous = label
        row = self.monitor.sample(
            self.worker,
            frame,
            update,
            fps,
            (time.perf_counter() - start) * 1000,
            self.output.speech,
        )
        now = time.monotonic()
        if now - self.repaint < 0.15:
            return
        self.repaint = now
        active = self.book.select()
        if active == str(self.live):
            self.show(self.readout, details(update))
            self.transition.configure(text=" → ".join(list(self.transitions)[-6:]))
            views = (update.diagnostics or {}).get("views")
            for name, label in zip(("image3d", "world3d"), self.images):
                if views:
                    size = (
                        max(160, self.live.winfo_width() // 2 - 20),
                        min(200, self.live.winfo_height() // 3),
                    )
                    image = projection(
                        frame.hands[0],
                        getattr(views, name),
                        name,
                        self.local.get(),
                        self.indices.get(),
                        size,
                    )
                    label.photo = ImageTk.PhotoImage(image, master=self)
                    label.configure(image=label.photo)
                else:
                    label.configure(image="")
        elif active == str(self.performance):
            self.update_performance(row)

    def finish(self):
        super().finish()
        for label in self.images:
            label.configure(image="")
            label.photo = None
        self.show(self.readout, "Camera stopped.")
        if self.monitor.recording:
            self.toggle_record()

    def build_performance(self):
        parent = self.performance
        self.label(parent, "Last 180 displayed frames", 18, bold=True).pack(anchor="w")
        self.graph = tk.Canvas(
            parent, bg=self.colors["stage"], height=100, highlightthickness=0
        )
        self.graph.pack(fill="x", pady=6)
        self.label(
            parent,
            "FPS · mint      Detector ms · blue      Engine ms · amber",
            13,
            "muted",
        ).pack(anchor="w")
        self.table = ttk.Treeview(
            parent,
            columns=("Stage", "Mean", "Median", "p95", "p99"),
            show="headings",
            height=8,
        )
        for i, key in enumerate(self.table["columns"]):
            self.table.heading(key, text=key)
            self.table.column(
                key, width=125 if not i else 65, anchor="w" if not i else "center"
            )
        self.table.pack(fill="x", pady=8)
        self.counters = self.label(parent, "Waiting for camera", 14, wraplength=440)
        self.counters.pack(anchor="w")
        bar = self.panel(parent)
        bar.pack(fill="x", side="bottom")
        self.record = self.button(
            bar, "Record benchmark", self.toggle_record, True, True
        )
        self.record.pack(side="left")
        self.button(bar, "Export CSV", self.save_csv, compact=True).pack(side="right")

    def toggle_record(self):
        if not self.monitor.recording:
            self.monitor.rows = []
        self.monitor.recording = not self.monitor.recording
        self.record.configure(
            text="End recording" if self.monitor.recording else "Record benchmark"
        )

    def save_csv(self):
        rows = self.monitor.rows.copy()
        if not rows:
            return self.message("Record some frames first.")
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if path:
            self.run_io(
                lambda: Monitor.export(path, rows),
                lambda _: self.message(f"Saved {len(rows)} samples."),
            )

    def update_performance(self, row):
        self.table.delete(*self.table.get_children())
        for name, *values in self.monitor.summary():
            self.table.insert("", "end", values=[name] + [f"{x:.2f}" for x in values])
        graph = self.graph
        graph.delete("all")
        w, h = graph.winfo_width(), graph.winfo_height()
        history = self.monitor.history
        if len(history) > 1:
            scale = max(30, max(max(r[0], r[2], r[7]) for r in history))
            for col, color in [(0, "#74fac8"), (2, "#80bdff"), (7, "#ffbf69")]:
                graph.create_line(
                    *[
                        (
                            i * (w - 4) / (len(history) - 1) + 2,
                            h - 5 - r[col] * (h - 10) / scale,
                        )
                        for i, r in enumerate(history)
                    ],
                    fill=color,
                    width=2,
                )
        cpu = (
            f"CPU {self.monitor.cpu:.0f}%    RSS {self.monitor.memory:.1f} MiB"
            if self.monitor.memory
            else "Process counters unavailable"
        )
        self.counters.configure(
            text=f"{cpu}\nFrames {row['processed']}    Replaced previews {row['dropped_previews']}\n"
            f"Event queue {row['event_queue']}    Speech queue {row['speech_queue']}    Recorded {len(self.monitor.rows)}"
        )
        if not self.monitor.recording:
            self.record.configure(text="Record benchmark")

    def guided(self):
        if self.wizard:
            self.wizard.lift()
            return
        from .wizard import Wizard

        self.voice.set(False)
        self.output.set_voice(False)
        self.wizard = Wizard(self)
        self.collection_boundary()

    def rollback(self):
        if self.previous_profile:
            self.fill(self.previous_profile)
            self.message("Previous settings restored to form. Apply to activate.")
        else:
            self.message("No previous profile in this session.")

    def build_calibration(self):
        frame = self.calibration
        frame.columnconfigure(1, weight=1)
        self.label(frame, "Calibration", 18, bold=True).grid(
            row=0, column=0, sticky="w"
        )
        tools = self.panel(frame)
        tools.grid(row=0, column=1, sticky="e")
        self.button(tools, "Guided setup", self.guided, compact=True).pack(
            side="left", padx=3
        )
        self.button(tools, "Roll back", self.rollback, compact=True).pack(side="left")
        self.fields = {}
        items = [
            "mode",
            "hold_ms",
            "release_ms",
            "max_gap_ms",
            "switch_deg",
            *asdict(Thresholds()),
        ]
        for i, name in enumerate(items, 1):
            self.label(frame, name.replace("_", " ").capitalize(), 15).grid(
                row=i, column=0, sticky="w", pady=5
            )
            widget = (
                ttk.Combobox(
                    frame, values=("image3d", "world3d", "auto"), state="readonly"
                )
                if name == "mode"
                else ttk.Entry(frame)
            )
            widget.grid(row=i, column=1, sticky="ew", padx=8)
            self.fields[name] = widget
        self.fill(Calibration.current(self.engine))
        bar = self.panel(frame)
        bar.grid(row=12, column=0, columnspan=2, sticky="ew", pady=10)
        for title, action in [
            ("Apply", self.apply_profile),
            ("Save", self.save_profile),
            ("Load", self.load_profile),
            ("Reset", lambda: self.fill(Calibration())),
        ]:
            self.button(bar, title, action, title == "Apply", True).pack(
                side="left", padx=2
            )
        self.label(
            frame,
            "Stop the camera before applying changes. Reset fills the defaults. Apply activates them.",
            14,
            "muted",
            wraplength=420,
        ).grid(row=13, column=0, columnspan=2, sticky="w")

    def fill(self, settings):
        data = asdict(settings)
        data.update(data.pop("limits"))
        for name, widget in self.fields.items():
            if name == "mode":
                widget.set(data[name])
            else:
                widget.delete(0, "end")
                widget.insert(0, str(data[name]))

    def profile(self):
        values = {key: widget.get() for key, widget in self.fields.items()}
        limits = Thresholds(**{k: float(values[k]) for k in asdict(Thresholds())})
        return Calibration(
            values["mode"],
            int(values["hold_ms"]),
            int(values["release_ms"]),
            int(values["max_gap_ms"]),
            float(values["switch_deg"]),
            limits,
        )

    def apply_profile(self):
        if self.worker:
            return self.message("Stop the camera before applying changes.")
        try:
            profile = self.profile()
            self.previous_profile = Calibration.current(self.engine)
            profile.apply(self.engine)
            self.message("Calibration applied.")
        except ValueError as exc:
            self.message(exc, True)

    def save_profile(self):
        try:
            settings = self.profile()
            path = filedialog.asksaveasfilename(parent=self, defaultextension=".json")
            if path:
                settings.save(path)
                self.message("Profile saved.")
        except (ValueError, OSError) as exc:
            self.message(exc, True)

    def load_profile(self):
        path = filedialog.askopenfilename(
            parent=self, filetypes=[("Profile", "*.json")]
        )
        if path:
            try:
                self.fill(Calibration.read(path))
                self.message("Review and apply the loaded profile.")
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.message(exc, True)

    def close(self):
        self.lab.cancel.set()
        if self.wizard:
            self.wizard.close()
        if self.explorer:
            self.explorer.close()
        self.io.shutdown(wait=False, cancel_futures=True)
        super().close()
