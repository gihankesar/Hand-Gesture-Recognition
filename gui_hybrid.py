"""Experimental desktop communicator. All Tk work stays on the main thread."""

import argparse
from queue import Empty
import sys
import time
import tkinter as tk
from tkinter import font, ttk

from PIL import Image, ImageTk, ImageOps

from gesture.config import add_options, configure
from gesture.engine import Output
from gesture.interface import load_phrases
from gesture.workers import CameraWorker, Voice

BG = "#eef3f5"
INK = "#122f3b"
MUTED = "#4b6673"
TEAL = "#006d62"
MINT = "#90f2d0"
LIGHT = "#dcebe9"
STAGE = "#152f3c"
WHITE = "#ffffff"
ALERT = "#a4381f"


class App(tk.Tk):
    def __init__(self, engine, description, phrases, camera=0, developer=False):
        super().__init__()
        self.title("Gesture Communicator · Experimental")
        self.configure(bg=BG)
        self.minsize(820, 600)
        self.geometry(
            f"{min(1080, self.winfo_screenwidth() - 40)}x{min(760, self.winfo_screenheight() - 90)}"
        )
        self.family = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
        if self.family not in font.families(self):
            self.family = "Helvetica"
        self.engine = engine
        self.description = description
        self.output = Output(phrases, Voice())
        self.worker = None
        self.photo = None
        self.closing = False
        self.error = ""
        self.voice = tk.BooleanVar(value=False)
        self.diagnostics = tk.BooleanVar(value=developer)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = tk.Frame(self, bg=BG)
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(15, 12))
        mark = tk.Canvas(header, width=42, height=42, bg=BG, highlightthickness=0)
        mark.pack(side="left", padx=(0, 10))
        mark.create_oval(1, 1, 41, 41, fill=TEAL, outline="")
        mark.create_polygon(9, 36, 12, 25, 21, 31, fill=TEAL, outline="")
        for x, h in [(12, 4), (18, 9), (24, 6), (30, 3)]:
            mark.create_line(
                x, 21 - h, x, 21 + h, width=3, capstyle="round", fill=WHITE
            )
        self.label(header, "Gesture Communicator", 20, bold=True).pack(side="left")
        for name, var, command in [
            ("Diagnostics", self.diagnostics, self.toggle_debug),
            ("Speak messages", self.voice, self.toggle_voice),
        ]:
            tk.Checkbutton(
                header,
                text=name,
                variable=var,
                command=command,
                font=self.face(14),
                fg=INK,
                bg=BG,
                activebackground=LIGHT,
                selectcolor=WHITE,
                highlightcolor=TEAL,
                cursor="hand2",
            ).pack(side="right", padx=5)

        subtitle = tk.Frame(self, bg=TEAL, height=118)
        subtitle.grid(row=1, column=0, sticky="ew", padx=22, pady=(0, 14))
        subtitle.pack_propagate(False)
        self.label(subtitle, "LATEST MESSAGE", 12, MINT, True).pack(
            anchor="w", padx=20, pady=(10, 0)
        )
        self.caption = self.label(subtitle, "", 36, WHITE, True)
        self.caption.pack(fill="both", expand=True, padx=19, pady=(0, 7))
        self.caption.bind("<Configure>", lambda e: self.size_caption())

        body = tk.Frame(self, bg=BG)
        body.grid(row=2, column=0, sticky="nsew", padx=22)
        body.grid_columnconfigure(0, weight=3, uniform="panes")
        body.grid_columnconfigure(1, weight=2, uniform="panes")
        body.grid_rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=WHITE)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.grid_propagate(False)
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        self.preview = tk.Canvas(left, bg=STAGE, highlightthickness=0)
        self.preview.grid(row=0, column=0, sticky="nsew")
        self.preview.bind(
            "<Configure>", lambda e: self.placeholder() if self.photo is None else None
        )
        self.pose = self.label(left, "Ready", 23, INK, True)
        self.pose.grid(row=1, column=0, sticky="ew", padx=16, pady=(10, 0))
        self.status = self.label(
            left, "Hold one pose, then lower your hand.", 14, MUTED
        )
        self.status.grid(row=2, column=0, sticky="ew", padx=16, pady=(3, 9))
        self.status.bind(
            "<Configure>",
            lambda e: self.status.configure(wraplength=max(1, e.width - 5)),
        )
        bar = tk.Frame(left, bg=LIGHT, height=6)
        bar.grid(row=3, column=0, sticky="ew")
        self.progress = tk.Frame(bar, bg=TEAL)
        self.progress.place(relheight=1, relwidth=0)

        right = tk.Frame(body, bg=WHITE)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        right.grid_propagate(False)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        self.history_title = self.label(right, "Transcript", 20, INK, True)
        self.history_title.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        box = tk.Frame(right, bg=WHITE)
        box.grid(row=1, column=0, sticky="nsew", padx=(16, 8))
        scroll = ttk.Scrollbar(box)
        self.history = tk.Text(
            box,
            wrap="word",
            font=self.face(18),
            foreground=INK,
            background=WHITE,
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            spacing3=9,
            pady=6,
            yscrollcommand=scroll.set,
            takefocus=True,
        )
        scroll.configure(command=self.history.yview)
        scroll.pack(side="right", fill="y")
        self.history.pack(side="left", fill="both", expand=True)
        self.history.tag_configure(
            "hint", font=self.face(14), foreground=MUTED, spacing3=6
        )
        self.history.tag_configure("latest", foreground=TEAL, font=self.face(18, True))
        edits = tk.Frame(right, bg=WHITE)
        edits.grid(row=2, column=0, sticky="ew", padx=14, pady=12)
        self.undo_button = self.button(
            edits, "Undo", lambda: self.edit(self.output.undo)
        )
        self.clear_button = self.button(
            edits, "Clear", lambda: self.edit(self.output.clear)
        )
        for button in (self.undo_button, self.clear_button):
            button.pack(side="left", padx=3, expand=True, fill="x")

        self.debug = self.label(self, "", 13, MUTED)
        self.debug.grid(row=3, column=0, sticky="ew", padx=22, pady=(8, 0))
        self.toggle_debug()
        controls = tk.Frame(self, bg=BG)
        controls.grid(row=4, column=0, sticky="ew", padx=22, pady=(14, 6))
        self.start_button = self.button(
            controls, "Start camera", self.start, primary=True
        )
        self.pause_button = self.button(controls, "Pause", self.pause)
        self.stop_button = self.button(controls, "Stop", self.stop)
        for b in (self.start_button, self.pause_button, self.stop_button):
            b.pack(side="left", padx=(0, 9))
        self.camera = ttk.Combobox(
            controls,
            values=list(range(10)),
            width=3,
            state="readonly",
            font=self.face(16),
        )
        self.camera.set(camera)
        self.camera.pack(side="right", ipady=4)
        self.label(controls, "Camera", 15, MUTED).pack(side="right", padx=9)
        self.notice = self.label(self, "", 13, MUTED)
        self.notice.grid(row=5, column=0, sticky="ew", padx=22, pady=(2, 10))
        self.buttons(False)
        self.refresh()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda e: self.stop())
        self.bind("<Control-z>", lambda e: self.edit(self.output.undo))
        self.after(20, self.tick)

    def face(self, size, bold=False):
        # Tk negative sizes are pixels, independent of OS point-to-pixel scaling.
        return (self.family, -size, "bold" if bold else "normal")

    def label(self, parent, text, size, color=INK, bold=False):
        return tk.Label(
            parent,
            text=text,
            font=self.face(size, bold),
            anchor="w",
            justify="left",
            bg=parent["bg"],
            fg=color,
            padx=0,
            pady=0,
        )

    def button(self, parent, text, command, primary=False):
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=self.face(15, True),
            cursor="hand2",
            fg=WHITE if primary else INK,
            bg=TEAL if primary else "#dae6eb",
            activebackground=INK,
            activeforeground=WHITE,
            disabledforeground="#617884",
            relief="flat",
            borderwidth=0,
            padx=18,
            pady=10,
            highlightbackground=parent["bg"],
            highlightcolor=TEAL,
            highlightthickness=2,
        )

    def placeholder(self):
        self.preview.delete("all")
        x, y = self.preview.winfo_width() / 2, self.preview.winfo_height() / 2
        self.preview.create_rectangle(
            x - 29, y - 37, x + 13, y - 6, width=2, outline=MINT
        )
        self.preview.create_polygon(
            x + 13,
            y - 27,
            x + 30,
            y - 35,
            x + 30,
            y - 8,
            x + 13,
            y - 16,
            outline=MINT,
            fill="",
            width=2,
        )
        text = "Camera off"
        if self.worker:
            text = "Paused" if self.worker.paused else "Opening camera…"
        self.preview.create_text(
            x, y + 21, text=text, fill=WHITE, font=self.face(19, True)
        )

    def size_caption(self):
        width = max(100, self.caption.winfo_width() - 6)
        text = self.caption["text"]
        for size in (36, 30, 24, 20, 17, 14):
            f = font.Font(self, font=self.face(size, True))
            if f.measure(text) <= width or (
                f.measure(text) < width * 1.8
                and f.metrics("linespace") * 2 <= self.caption.winfo_height()
            ):
                break
        self.caption.configure(font=self.face(size, True), wraplength=width)

    def refresh(self):
        transcript = self.output.transcript
        messages = transcript.messages
        self.caption.configure(
            text=messages[-1] if messages else "Your message will appear here"
        )
        self.size_caption()
        self.history_title.configure(text=f"Transcript   ·   {len(messages)}")
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        if messages:
            for i, message in enumerate(messages):
                self.history.insert(
                    "end", message + "\n", "latest" if i == len(messages) - 1 else ""
                )
            self.history.see("end")
        else:
            self.history.insert("end", "Custom pose shortcuts\n", "hint")
            for label, phrase in transcript.phrases.items():
                self.history.insert("end", label + "   ", "hint")
                self.history.insert("end", phrase + "\n")
            self.history.yview_moveto(0)
        self.history.configure(state="disabled")
        for button in (self.undo_button, self.clear_button):
            button.configure(state="normal" if messages else "disabled")

    def edit(self, action):
        action()
        self.refresh()

    def toggle_voice(self):
        self.output.set_voice(self.voice.get())
        self.notice.configure(
            text=self.description + "  ·  " + self.engine.mode, fg=MUTED
        )

    def toggle_debug(self):
        if self.diagnostics.get():
            self.debug.grid()
            self.debug.configure(text="Waiting for camera diagnostics")
        else:
            self.debug.grid_remove()

    def buttons(self, running):
        self.start_button.configure(
            state="disabled" if running or self.closing else "normal",
            bg=LIGHT if running else TEAL,
        )
        self.camera.configure(state="disabled" if running else "readonly")
        for button in (self.pause_button, self.stop_button):
            button.configure(state="normal" if running else "disabled")
        self.notice.configure(
            text=self.description + "  ·  " + self.engine.mode, fg=MUTED
        )

    def start(self):
        if self.worker:
            return
        self.error = ""
        self.engine.interrupt()
        self.worker = CameraWorker(int(self.camera.get()), self.engine)
        self.buttons(True)
        self.placeholder()
        self.pose.configure(text="Starting…", fg=INK)
        self.status.configure(text="Keep your hand in view.")
        self.worker.start()

    def pause(self):
        if not self.worker:
            return
        paused = not self.worker.paused
        self.worker.pause(paused)
        self.output.speech.stop()
        self.pause_button.configure(text="Resume" if paused else "Pause")
        self.pose.configure(text="Paused" if paused else "Resuming…", fg=INK)
        self.status.configure(
            text="Recognition suspended" if paused else "Hold one pose."
        )
        self.progress.place_configure(relwidth=0)
        self.photo = None
        self.placeholder()

    def stop(self):
        self.output.speech.stop()
        if self.worker:
            self.worker.stop_event.set()
            self.status.configure(text="Stopping camera…")
            self.pause_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")

    def finish(self):
        self.worker = None
        self.photo = None
        self.buttons(False)
        self.pause_button.configure(text="Pause")
        self.placeholder()
        self.pose.configure(
            text="Camera unavailable" if self.error else "Ready",
            fg=ALERT if self.error else INK,
        )
        self.status.configure(text=self.error or "Hold one pose, then lower your hand.")
        self.progress.place_configure(relwidth=0)
        self.toggle_debug()

    def render(self, frame, update, fps):
        canvas = self.preview
        w, h = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        image = ImageOps.contain(
            Image.fromarray(frame.rgb),
            (max(w, 4), max(h, 4)),
            Image.Resampling.BILINEAR,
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
        self.pose.configure(text=d.label, fg=ALERT if d.label == "Unknown" else INK)
        self.status.configure(text=update.status)
        self.progress.place_configure(relwidth=update.progress)
        if self.diagnostics.get():
            score = "—" if d.score is None else f"{d.score:.3f}"
            self.debug.configure(
                text=f"{fps:.1f} FPS   ·   {update.geometry}   ·   detector {frame.detection_ms:.1f} ms"
                f"   ·   engine {update.elapsed_ms:.2f} ms   ·   score {score}\n{d.reason}"
            )

    def tick(self):
        worker = self.worker
        try:
            error = self.output.speech.errors.get_nowait()
        except Empty:
            pass
        else:
            self.voice.set(False)
            self.output.set_voice(False)
            self.notice.configure(text=error, fg=ALERT)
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
                    self.output.confirm(value)
                    self.refresh()
            if worker.stop_event.is_set():
                if not worker.is_alive():
                    self.finish()
            elif not worker.paused and (latest := worker.take()) is not None:
                self.render(*latest)
        if self.closing and (
            (not self.worker and not self.output.speech.is_alive())
            or time.monotonic() > self.deadline
        ):
            self.destroy()
            return
        self.after(20, self.tick)

    def close(self):
        self.closing = True
        self.deadline = time.monotonic() + 2
        self.stop()
        self.output.speech.close()
        self.start_button.configure(state="disabled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, choices=range(10), default=0)
    parser.add_argument("--developer", action="store_true")
    add_options(parser)
    args = parser.parse_args()
    try:
        engine, description = configure(args)
        app = App(
            engine, description, load_phrases(args.phrases), args.camera, args.developer
        )
    except Exception as error:
        parser.error(
            f"{error}. Check the display, phrase file and model, or try --rules-only"
        )
    app.mainloop()


if __name__ == "__main__":
    main()
