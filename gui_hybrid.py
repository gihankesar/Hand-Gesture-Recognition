"""Gesture Communicator is the everyday interface. --developer opens Studio."""

import argparse
import sys
import tkinter as tk
from tkinter import filedialog, font, ttk

from desktop.board import Board
from desktop.window import DARK, LIGHT, Window
from gesture.config import add_options, configure
from gesture.interface import load_phrases
from gesture.preferences import Preferences, private_dir, atomic_text
from gesture.vocabulary import ACTIVE, SHORTCUTS, validate_mapping


class App(Window):
    def __init__(
        self,
        engine,
        description,
        phrases,
        camera=0,
        developer=False,
        *,
        dark=False,
        volume=90,
        language="",
        settings=None,
    ):
        super().__init__(engine, description, phrases, camera, dark)
        self.title("Gesture Communicator")
        self.minsize(820, 600)
        self.geometry(
            f"{min(1080, self.winfo_screenwidth() - 40)}x{min(760, self.winfo_screenheight() - 90)}"
        )
        self.settings = settings
        self.output.speech.volume = volume
        self.output.speech.language = language
        self.active = dict(ACTIVE)
        if engine.personal:
            self.active.update({e.label: e for e in engine.personal.entries})
        self.composing = False
        self.large = False
        self.practice = False
        self.target = tk.StringVar(value=next(iter(ACTIVE)))
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.bind("<Control-z>", lambda e: self.edit(self.output.undo))
        self.bind("<Control-s>", lambda e: self.export())
        self.bind("<F1>", lambda e: self.toggle_practice())
        self.bind("<F2>", lambda e: self.toggle_board())
        self.bind(
            "<F11>",
            lambda e: self.attributes(
                "-fullscreen", not self.attributes("-fullscreen")
            ),
        )
        self.bind("<Control-l>", lambda e: self.large_text())
        self.bind("<F3>", lambda e: self.guide())
        self.build()
        # The old App constructor is still used by embedding and smoke tests.
        self.diagnostics = tk.BooleanVar(value=developer)

    def build(self):
        c = self.colors
        self.configure(bg=c["bg"])
        header = tk.Frame(self, bg=c["bg"])
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(14, 12))
        mark = tk.Canvas(header, width=42, height=42, bg=c["bg"], highlightthickness=0)
        mark.pack(side="left", padx=(0, 10))
        mark.create_oval(1, 1, 41, 41, fill=c["accent"], outline="")
        mark.create_polygon(9, 36, 12, 25, 21, 31, fill=c["accent"], outline="")
        for x, h in [(12, 4), (18, 9), (24, 6), (30, 3)]:
            mark.create_line(
                x, 21 - h, x, 21 + h, width=3, capstyle="round", fill="white"
            )
        self.label(header, "Gesture Communicator", 20, bold=True).pack(side="left")
        self.button(header, "Settings", self.options, compact=True).pack(side="right")
        self.practice_button = self.button(
            header,
            "Conversation" if self.practice else "Practice",
            self.toggle_practice,
            compact=True,
        )
        self.practice_button.pack(side="right", padx=8)
        self.speak_button = self.check(
            header,
            "Speak messages",
            self.voice,
            lambda: self.output.set_voice(self.voice.get()),
        )
        self.speak_button.pack(side="right", padx=5)
        self.subtitle = subtitle = tk.Frame(self, bg=c["accent"], height=118)
        subtitle.grid(row=1, column=0, sticky="ew", padx=22, pady=(0, 14))
        subtitle.pack_propagate(False)
        self.label(subtitle, "LATEST MESSAGE", 13, "highlight", True).pack(
            anchor="w", padx=20, pady=(10, 0)
        )
        self.caption = self.label(subtitle, "", 36, "white", True)
        self.caption.pack(fill="both", expand=True, padx=19, pady=(0, 7))
        self.caption.bind("<Configure>", lambda e: self.size_caption())
        body = tk.Frame(self, bg=c["bg"])
        body.grid(row=2, column=0, sticky="nsew", padx=22)
        for i, weight in enumerate((3, 2)):
            body.grid_columnconfigure(i, weight=weight, uniform="panes")
        body.grid_rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=c["card"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.stage(left)
        self.right = tk.Frame(body, bg=c["card"])
        self.right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.right.grid_propagate(False)
        self.right.grid_columnconfigure(0, weight=1)
        self.right.grid_rowconfigure(1, weight=1)
        self.history_title = self.label(self.right, "Conversation", 20, bold=True)
        self.history_title.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        box = tk.Frame(self.right, bg=c["card"])
        box.grid(row=1, column=0, sticky="nsew", padx=(16, 8))
        scroll = ttk.Scrollbar(box)
        self.history = tk.Text(
            box,
            wrap="word",
            font=self.face(18),
            foreground=c["ink"],
            background=c["card"],
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            spacing3=10,
            pady=6,
            yscrollcommand=scroll.set,
            takefocus=True,
            tabs=("106", "left"),
        )
        scroll.configure(command=self.history.yview)
        scroll.pack(side="right", fill="y")
        self.history.pack(side="left", fill="both", expand=True)
        self.history.tag_configure(
            "hint", font=self.face(15), foreground=c["muted"], spacing3=8
        )
        self.history.tag_configure(
            "latest", foreground=c["accent_ink"], font=self.face(18, True)
        )
        self.edits = tk.Frame(self.right, bg=c["card"])
        self.edits.grid(row=2, column=0, sticky="ew", padx=10, pady=10)
        self.undo_button = self.button(
            self.edits, "Undo", lambda: self.edit(self.output.undo), compact=True
        )
        self.clear_button = self.button(
            self.edits, "Clear", lambda: self.edit(self.output.clear), compact=True
        )
        self.export_button = self.button(
            self.edits, "Save text", self.export, compact=True
        )
        for button in (self.undo_button, self.clear_button, self.export_button):
            button.pack(side="left", padx=2, expand=True, fill="x")
        self.lesson = tk.Frame(self.right, bg=c["card"])
        self.choices = ttk.Combobox(
            self.lesson,
            values=list(self.active),
            textvariable=self.target,
            state="readonly",
            font=self.face(15),
            width=12,
        )
        self.choices.pack(side="left", expand=True, fill="x", padx=(0, 8))
        self.choices.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self.button(self.lesson, "Next", self.next_pose, True, True).pack(side="right")
        controls = tk.Frame(self, bg=c["bg"])
        controls.grid(row=4, column=0, sticky="ew", padx=22, pady=(14, 6))
        self.controls(controls)
        self.mode_button = self.button(
            controls, "Compose", self.toggle_board, compact=True
        )
        self.mode_button.pack(side="left", padx=4)
        self.button(controls, "Guide", self.guide, compact=True).pack(side="left")
        self.notice = self.label(
            self,
            "Ctrl + Enter to start or pause   ·   Esc to stop   ·   F1 practice   ·   F2 compose   ·   F11 full screen",
            14,
            "muted",
        )
        self.notice.grid(row=5, column=0, sticky="ew", padx=22, pady=(2, 10))
        self.board = Board(
            self, self.settings.with_name("board.json") if self.settings else None
        )
        self.debug = self.label(self, "")
        self.buttons(self.worker is not None)
        if self.worker and self.worker.paused:
            self.pause_button.configure(text="Resume")
        self.refresh()

    def size_caption(self):
        width = max(100, self.caption.winfo_width() - 6)
        for size in ((60, 52, 44) if self.large else ()) + (38, 32, 26, 22, 18, 16, 14):
            f = font.Font(self, font=self.face(size, True))
            if f.measure(self.caption["text"]) <= width or (
                f.measure(self.caption["text"]) < width * 1.8
                and f.metrics("linespace") * 2 <= self.caption.winfo_height()
            ):
                break
        self.caption.configure(font=self.face(size, True), wraplength=width)

    def refresh(self):
        transcript = self.output.transcript
        messages = transcript.messages
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        self.speak_button.configure(state="disabled" if self.practice else "normal")
        if self.practice:
            self.edits.grid_remove()
            self.lesson.grid(row=2, column=0, sticky="ew", padx=12, pady=10)
            label = self.target.get()
            self.history_title.configure(text="Practice")
            self.caption.configure(text="Try " + label)
            self.history.insert("end", self.active[label].description + "\n")
            self.history.insert("end", "This gesture says\n", "hint")
            self.history.insert("end", transcript.phrases[label] + "\n", "latest")
            self.history.insert(
                "end", "Practice stays out of your conversation. Speech is off.", "hint"
            )
        else:
            self.lesson.grid_remove()
            self.edits.grid()
            self.caption.configure(
                text=messages[-1] if messages else "Your message will appear here"
            )
            self.history_title.configure(text=f"Conversation   ·   {len(messages)}")
            if messages:
                for i, message in enumerate(messages):
                    self.history.insert(
                        "end",
                        message + "\n",
                        "latest" if i == len(messages) - 1 else "",
                    )
                self.history.see("end")
            else:
                self.history.insert("end", "Your gestures\n", "hint")
                for label, phrase in transcript.phrases.items():
                    self.history.insert("end", label + "\t", "hint")
                    self.history.insert("end", phrase + "\n")
        self.size_caption()
        self.history.configure(state="disabled")
        for b in (self.undo_button, self.clear_button, self.export_button):
            b.configure(state="normal" if messages else "disabled")

        self.mode_button.configure(
            text="Immediate" if self.composing else "Compose",
            state="disabled" if self.practice else "normal",
        )
        self.practice_button.configure(state="disabled" if self.composing else "normal")
        if self.composing:
            self.board.place(x=0, y=0, relwidth=1, relheight=1)
            self.board.lift()
        else:
            self.board.place_forget()

    def large_text(self):
        self.large = not self.large
        self.subtitle.configure(height=145 if self.large else 118)
        self.size_caption()

    def guide(self):
        if self.worker and not self.worker.paused:
            self.pause()
        box = tk.Toplevel(self, bg=self.colors["card"])
        box.title("Using Gesture Communicator")
        box.transient(self)
        self.label(box, "Start a conversation", 22, bold=True).pack(
            anchor="w", padx=22, pady=14
        )
        for line in [
            "1   Start the camera. Show one hand with your wrist visible. Choose Practice (F1) to learn each pose.",
            "2   Hold steady until your message appears. Change pose for the next message or lower your hand to repeat.",
            "3   Choose Compose (F2) to draft a message. Add gestures, type or pick phrases. Only Send commits a draft. Speak messages reads it aloud when enabled.",
            "4   Settings changes your five phrases, voice and theme. Ctrl+L toggles larger subtitles. F11 switches full screen.",
            "5   Esc stops the camera. Ctrl+Z undoes a message. Ctrl+S saves text locally. F4 exports a local support report. Nothing is uploaded.",
        ]:
            self.label(box, line, 16, wraplength=475).pack(anchor="w", padx=22, pady=7)
        b = self.button(box, "Got it", box.destroy, True)
        b.pack(pady=14)
        box.grab_set()
        b.focus_set()
        box.bind("<Escape>", lambda e: box.destroy())

    def toggle_board(self):
        if self.practice:
            return
        if self.worker and not self.worker.paused:
            self.worker.pause(True)
            self.flush_confirmed()
            self.worker.pause(False)
        self.composing = not self.composing
        self.board.reload()
        self.refresh()
        self.notice.configure(
            text="Draft only. Send commits your words. Speech follows Speak messages."
            if self.composing
            else "Immediate mode. Each confirmed gesture sends one message."
        )

    def next_pose(self):
        names = list(self.active)
        self.target.set(names[(names.index(self.target.get()) + 1) % len(names)])
        self.refresh()

    def toggle_practice(self):
        if self.composing:
            return
        if self.worker and not self.worker.paused:
            self.worker.pause(True)
            self.flush_confirmed()
            self.worker.pause(False)
        self.output.speech.stop()
        self.practice = not self.practice
        self.practice_button.configure(
            text="Conversation" if self.practice else "Practice"
        )
        self.refresh()

    def receive(self, label):
        if self.composing:
            self.board.append(self.output.transcript.phrases[label])
        elif self.practice:
            self.caption.configure(
                text="Well done!"
                if label == self.target.get()
                else "Try " + self.target.get() + " again"
            )
            self.size_caption()
        else:
            super().receive(label)
            self.refresh()

    def render(self, frame, update, fps):
        super().render(frame, update, fps)
        if self.diagnostics.get():
            self.debug.configure(text=f"{fps:.1f} FPS")

    def edit(self, action):
        if self.composing:
            self.board.undo()
        elif not self.practice:
            action()
            self.refresh()

    def export(self):
        if self.practice or not self.output.transcript.messages:
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save conversation privately",
            defaultextension=".txt",
            filetypes=[("Text", "*.txt")],
        )
        if path:
            try:
                atomic_text(path, "\n".join(self.output.transcript.messages) + "\n")
                self.notice.configure(text="Conversation saved.")
            except OSError:
                self.notice.configure(text="Cannot save there. Choose another folder.")

    def options(self):
        if self.worker and not self.worker.paused:
            self.pause()
        c = self.colors
        box = tk.Toplevel(self, bg=c["card"])
        box.title("Settings")
        box.transient(self)
        box.grab_set()
        box.grid_columnconfigure(1, weight=1)
        dark = tk.BooleanVar(box, self.colors is DARK)
        self.check(box, "Dark theme", dark).grid(
            row=0, column=0, sticky="w", padx=16, pady=12
        )
        volume = tk.IntVar(box, self.output.speech.volume)
        tk.Scale(
            box,
            label="Voice volume",
            from_=0,
            to=100,
            variable=volume,
            orient="horizontal",
            bg=c["card"],
            fg=c["ink"],
            highlightthickness=0,
            length=260,
        ).grid(row=0, column=1, padx=16, sticky="ew")
        fields = {}
        self.label(box, "Choose a shortcut or type your own phrase.", 15, "muted").grid(
            row=1, column=0, columnspan=2, padx=16, pady=8, sticky="w"
        )
        for i, (name, value) in enumerate(self.output.transcript.phrases.items(), 2):
            if name not in ACTIVE:
                continue
            self.label(box, name).grid(row=i, column=0, sticky="w", padx=16)
            field = ttk.Combobox(box, values=SHORTCUTS, width=32, font=self.face(16))
            field.set(value)
            field.grid(row=i, column=1, padx=16, pady=6, sticky="ew")
            fields[name] = field
        row = len(fields) + 2
        self.label(box, "Voice language").grid(row=row, column=0, sticky="w", padx=16)
        language = ttk.Combobox(
            box,
            values=(
                "Default",
                "en",
                "en-GB",
                "en-US",
                "es",
                "fr",
                "de",
                "it",
                "hi",
                "si",
                "ta",
                "ja",
                "pt",
                "zh",
            ),
            font=self.face(16),
        )
        language.set(self.output.speech.language or "Default")
        language.grid(row=row, column=1, sticky="ew", padx=16, pady=4)
        row += 1
        warning = self.label(box, "", 14, "alert")
        warning.grid(row=row, column=0, columnspan=2, padx=10, pady=4)

        def apply():
            try:
                phrases = validate_mapping({k: v.get() for k, v in fields.items()})
                code = language.get().strip()
                code = "" if code == "Default" else code
                try:
                    Preferences(language=code)
                except ValueError:
                    raise ValueError(
                        "Choose Default or a language code such as en-US"
                    ) from None
            except ValueError as error:
                warning.configure(text=str(error))
                return
            self.output.transcript.phrases = self.engine.phrases(phrases)
            self.output.speech.volume = volume.get()
            self.output.speech.language = code
            self.colors = DARK if dark.get() else LIGHT
            box.destroy()
            self.photo = None
            draft = self.board.value()
            cards = self.board.cards
            for widget in self.winfo_children():
                widget.destroy()
            self.build()
            self.board.cards = cards
            self.board.append(draft)
            if self.large:
                self.subtitle.configure(height=145)
            if self.worker:
                self.pose.configure(text="Paused")
                self.status.configure(text="Choose Resume to continue.")
            self.persist()

        self.button(box, "Cancel", box.destroy).grid(row=row + 1, column=0, pady=12)
        self.button(box, "Save settings", apply, True).grid(
            row=row + 1, column=1, pady=12, padx=16, sticky="e"
        )
        box.bind("<Escape>", lambda e: box.destroy())

    def persist(self):
        if self.settings:
            try:
                Preferences(
                    self.camera_id.get(),
                    self.colors is DARK,
                    self.output.speech.volume,
                    {k: self.output.transcript.phrases[k] for k in ACTIVE},
                    language=self.output.speech.language,
                ).save(self.settings)
            except OSError:
                self.notice.configure(
                    text="Settings could not be saved. Check folder permissions."
                )

    def close(self):
        self.persist()
        super().close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, choices=range(10))
    parser.add_argument("--developer", action="store_true")
    add_options(parser)
    args = parser.parse_args(argv)
    settings = private_dir() / "preferences.json"
    prefs, warning = Preferences.read(settings)
    camera = prefs.camera if args.camera is None else args.camera
    try:
        phrases = load_phrases(args.phrases) if args.phrases else prefs.phrases
        engine, description = configure(args)
        if args.developer:
            from desktop.studio import Studio

            app = Studio(engine, description, phrases, camera)
        else:
            app = App(
                engine,
                description,
                phrases,
                camera,
                dark=prefs.dark,
                volume=prefs.volume,
                language=prefs.language,
                settings=None if warning or args.phrases else settings,
            )
        if warning or description.startswith("Fallback"):
            app.notice.configure(
                text=warning
                or "Using basic gestures. The optional recognition file could not be loaded."
            )
    except Exception as error:
        parser.error(f"{error}. Check the display and phrase file, or try --rules-only")
    app.mainloop()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--analysis-child"]:
        sys.argv.pop(1)
        child = sys.argv.pop(1)
        if child == "search":
            from run_experiments import main as analyze
        elif child == "motion":
            from evaluate_motion import main as analyze
        else:
            from evaluate_hybrid import main as analyze
        analyze()
    elif sys.argv[1:2] == ["--sapi-child"]:
        from gesture.sapi import speak

        speak(*sys.argv[2:])
    else:
        main()
