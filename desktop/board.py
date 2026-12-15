"""Explicit composition. The user alone chooses tokens and commits the draft."""

from collections import Counter
import json
import tkinter as tk
from tkinter import ttk
from pathlib import Path

from gesture.preferences import atomic_text

DEFAULT = {
    "Greetings": ["Hello.", "Thank you.", "Goodbye."],
    "Needs": ["Water, please.", "I am hungry.", "I need a break."],
    "Assistance": ["Help, please.", "Call my family.", "Please repeat that."],
    "Responses": ["Yes.", "No.", "I understand.", "Please wait."],
    "My phrases": [],
}


def load_cards(path):
    if path is None or not Path(path).exists():
        return []
    cards = json.loads(Path(path).read_text(encoding="utf8"))
    if (
        not isinstance(cards, list)
        or len(cards) > 60
        or any(
            not isinstance(v, str)
            or not v.strip()
            or len(v) > 160
            or not v.isprintable()
            for v in cards
        )
    ):
        raise ValueError("Invalid phrase board")
    return cards


class Board(tk.Frame):
    def __init__(self, app, path=None):
        super().__init__(app.right, bg=app.colors["card"], padx=11, pady=8)
        self.app = app
        self.path = path
        self.cards = dict(DEFAULT)
        try:
            self.cards["My phrases"] = load_cards(path)
        except (ValueError, OSError, RecursionError):
            self.path = None
            app.notice.configure(text="Board unavailable. Saved file left unchanged.")
        top = tk.Frame(self, bg=self["bg"])
        top.pack(fill="x")
        app.label(top, "Draft", 18, bold=True).pack(side="left")
        app.button(top, "Edit board", self.customize, compact=True).pack(side="right")
        self.draft = tk.Text(
            self,
            wrap="word",
            height=3,
            width=12,
            undo=True,
            maxundo=60,
            font=app.face(17),
            bg=app.colors["bg"],
            fg=app.colors["ink"],
            insertbackground=app.colors["ink"],
            relief="flat",
            padx=6,
            pady=4,
        )
        self.draft.pack(fill="both", expand=True, pady=6)
        self.draft.bind("<Control-z>", self.undo)
        self.draft.bind("<Control-Return>", lambda e: "break")
        self.draft.bind("<Control-Shift-Return>", self.send)
        self.category = ttk.Combobox(
            self,
            state="readonly",
            values=["Frequent", "My gestures", *self.cards],
            font=app.face(15),
        )
        self.category.set("My gestures")
        self.category.pack(fill="x")
        self.category.bind("<<ComboboxSelected>>", lambda e: self.reload())
        line = tk.Frame(self, bg=self["bg"])
        line.pack(fill="x", pady=5)
        self.add_button = app.button(
            line, "Add", lambda: self.append(self.picker.get()), compact=True
        )
        self.add_button.pack(side="right", padx=(6, 0))
        self.picker = ttk.Combobox(line, state="readonly", font=app.face(15), width=12)
        self.picker.pack(side="left", fill="x", expand=True)
        bar = tk.Frame(self, bg=self["bg"])
        bar.pack(fill="x")
        for title, fn in [
            ("Undo", self.undo),
            ("Cancel", self.cancel),
            ("Send", self.send),
        ]:
            app.button(bar, title, fn, title == "Send", True).pack(
                side="left", expand=True, fill="x", padx=2
            )
        self.reload()

    def reload(self):
        transcript = self.app.output.transcript
        name = self.category.get()
        if name == "My gestures":
            choices = list(transcript.phrases.values())
        elif name == "Frequent":
            choices = [
                text for text, count in Counter(transcript.messages).most_common(12)
            ]
        else:
            choices = self.cards[name]
        self.picker.configure(values=choices)
        self.picker.set(choices[0] if choices else "")
        self.add_button.configure(state="normal" if choices else "disabled")

    def value(self):
        return self.draft.get("1.0", "end-1c")

    def append(self, phrase):
        if not phrase:
            return
        self.draft.edit_separator()
        self.draft.insert("end", (" " if self.value() else "") + phrase)
        self.draft.edit_separator()
        self.draft.see("end")

    def undo(self, event=None):
        try:
            self.draft.edit_undo()
        except tk.TclError:
            pass
        return "break"

    def cancel(self):
        self.draft.delete("1.0", "end")
        self.draft.edit_reset()

    def send(self, event=None):
        text = self.value()
        if not text.strip() or not text.isprintable() or len(text) > 160:
            self.app.notice.configure(
                text="Enter one line of 1–160 characters. Your draft is still here."
            )
            return "break"
        self.app.output.commit(text)
        self.cancel()
        self.app.refresh()
        self.reload()
        self.app.notice.configure(
            text="Message sent. Start another draft or return to immediate mode."
        )
        return "break"

    def customize(self):
        app = self.app
        if app.worker and not app.worker.paused:
            app.pause()
        box = tk.Toplevel(app, bg=self["bg"])
        box.title("My phrases")
        box.transient(app)
        app.label(box, "One phrase per line · up to 60", 16, bold=True).pack(
            padx=16, pady=10
        )
        field = tk.Text(
            box, height=10, width=38, wrap="none", font=app.face(17), undo=True
        )
        field.pack(fill="both", expand=True, padx=14)
        field.insert("1.0", "\n".join(self.cards["My phrases"]))
        warning = app.label(
            box,
            "Saved only on this device"
            if self.path
            else "Changes last for this session",
            14,
            "muted",
        )
        warning.pack(pady=8)

        def save():
            cards = [v for v in field.get("1.0", "end-1c").splitlines() if v.strip()]
            if len(cards) > 60 or any(
                len(v) > 160 or not v.isprintable() for v in cards
            ):
                warning.configure(
                    text="Use up to 60 phrases of 1–160 printable characters."
                )
                return
            try:
                if self.path:
                    atomic_text(self.path, json.dumps(cards, ensure_ascii=False))
            except OSError:
                warning.configure(
                    text="Cannot save the board. Check write permissions."
                )
                return
            self.cards["My phrases"] = cards
            self.category.set("My phrases")
            self.reload()
            box.destroy()

        app.button(box, "Save phrases", save, True).pack(pady=(0, 12))
        box.bind("<Escape>", lambda e: box.destroy())
        box.grab_set()
        field.focus_set()
