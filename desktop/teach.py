"""Guided, local personal enrollment. Models are never activated by recording."""

from copy import deepcopy
from pathlib import Path
import time
from tkinter import filedialog, ttk

from gesture.personal import Lesson, validate
from gesture.preferences import private_dir
from gesture.records import identifier


class Teach:
    def __init__(self, app):
        self.app = app
        self.tab = tab = app.tab("Teach")
        self.lesson = None
        self.directory = None
        self.busy = False
        self.latest = None
        app.label(tab, "Teach a personal pose", 18, bold=True).pack(anchor="w")
        app.label(
            tab,
            "Use one hand and an anonymous code. Choose a comfortable pose distinct from all five shortcuts.",
            14,
            "muted",
            wraplength=430,
        ).pack(anchor="w", pady=4)
        form = app.panel(tab)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)
        self.fields = {}
        for i, (name, default) in enumerate(
            [
                ("Profile", ""),
                ("Visit", "S01"),
                ("Light", "indoor"),
                ("Pose name", ""),
                ("Phrase", ""),
            ]
        ):
            app.label(form, name, 14).grid(row=i, column=0, sticky="w", padx=(0, 12))
            field = ttk.Entry(form)
            field.grid(row=i, column=1, sticky="ew", pady=2)
            field.insert(0, default)
            self.fields[name] = field
        for buttons in [
            [
                ("Open", self.open),
                ("Add pose", self.capture),
                ("Near miss", lambda: self.capture(True)),
                ("Undo", self.undo),
            ],
            [
                ("Compare", self.compare),
                ("Save version", self.publish),
                ("Versions", self.versions),
            ],
        ]:
            bar = app.panel(tab)
            bar.pack(fill="x", pady=4)
            for name, fn in buttons:
                app.button(
                    bar, name, fn, name in ("Add pose", "Save version"), True
                ).pack(side="left", padx=1)
        self.prompt = app.label(
            tab, "Open a profile first.", 14, "accent_ink", True, wraplength=420
        )
        self.prompt.pack(anchor="w", pady=4)
        area = app.panel(tab)
        area.pack(fill="both", expand=True)
        self.report = app.text(area)
        scroll = ttk.Scrollbar(area, command=self.report.yview)
        scroll.pack(side="right", fill="y")
        self.report.configure(yscrollcommand=scroll.set)
        self.report.pack(fill="both", expand=True)
        self.show()

    def show(self, detail=""):
        lines = [detail] if detail else []
        if self.lesson:
            lines.extend(
                f"{code}  ·  {label}    {count}/3 minimum"
                for (code, label), count in self.lesson.counts().items()
            )
            self.prompt.configure(
                text=f"{self.lesson.person}   ·   {len(self.lesson.rows)} examples   ·   Private"
            )
        lines.extend(
            [
                "1. Start camera. Capture at least three examples of each new pose. Relax your hand between examples.",
                "2. Choose Near miss for three similar but unsupported poses. These should produce no message.",
                "3. Return another time with the same profile and a new visit code. Repeat, then Compare and Save version.",
                "4. Select a saved version to see launch instructions. Only explicitly selected versions run.",
            ]
        )
        self.app.show(self.report, "\n".join(lines))
        self.report.yview_moveto(0)

    def run(self, fn, done):
        if self.busy:
            return
        self.busy = True

        def finish(value):
            self.busy = False
            done(value)

        def failed(exc):
            self.busy = False
            self.app.message(str(exc), True)

        self.app.run_io(fn, finish, failed)

    def open(self):
        try:
            code = identifier(self.fields["Profile"].get().strip())
        except ValueError as exc:
            return self.app.message(exc, True)
        directory = private_dir() / "lessons" / ("profile-" + code)
        path = directory / "lesson.json"

        def read():
            lesson = Lesson.read(path) if path.exists() else Lesson(code)
            if lesson.person != code:
                raise ValueError("Wrong profile in this folder")
            return lesson

        def opened(lesson):
            self.directory = directory
            self.lesson = lesson
            self.show()
            self.app.message("Profile ready. Avoid names or identifying details.")

        self.run(read, opened)

    def ready(self):
        if (
            not self.lesson
            or self.fields["Profile"].get().strip() != self.lesson.person
            or self.busy
        ):
            self.app.message("Finish the current task and open the selected profile.")
            return False
        return True

    def edit(self, operation):
        lesson = self.lesson
        path = self.directory / "lesson.json"

        def save():
            copy = deepcopy(lesson)
            operation(copy)
            copy.save(path)
            return copy

        def done(result):
            self.lesson = result
            self.show()
            self.app.message("Lesson saved locally.")

        self.run(save, done)

    def capture(self, negative=False):
        if not self.ready():
            return
        if not self.latest or time.monotonic() - self.latest[0] > 0.4:
            return self.app.message("Start the camera and hold one hand still.")
        _, views, quality = self.latest
        self.latest = None
        visit, name, phrase, light = (
            self.fields[key].get().strip()
            for key in ("Visit", "Pose name", "Phrase", "Light")
        )
        self.edit(
            lambda copy: copy.add(
                visit, name, phrase, light, views, quality, negative=negative
            )
        )

    def undo(self):
        if self.ready():
            self.edit(lambda copy: copy.undo())

    def compare(self):
        if not self.ready():
            return

        def show(report):
            lines = [
                "Eligible for manual use"
                if report["eligible"]
                else "Add distinct examples. Check held-out mistakes."
            ]
            for method, folds in report["results"].items():
                for fold in folds:
                    n = sum(fold["support"].values())
                    lines.append(
                        f"{method} {fold['group']} · {fold['correct']}/{n} correct, {fold['false_accepts']} false accepts"
                    )
            self.show("\n".join(lines))

        self.run(lambda: validate([self.lesson]), show)

    def publish(self):
        if self.ready():
            self.run(lambda: self.lesson.publish(self.directory), self.instructions)

    def versions(self):
        if self.ready():
            name = filedialog.askopenfilename(
                parent=self.app,
                initialdir=self.directory,
                title="Select a saved version to review",
                filetypes=[("Version", "personal-*.json")],
            )
            if name:
                self.instructions(Path(name))

    def instructions(self, path):
        self.show(
            f'Launch this version with\n.\\launch.cmd --personal "{path.resolve()}"\nChoose an older version to roll back. Omit --personal to disable.'
        )
        self.app.message("No model changes were made to this running session.")

    def observe(self, update):
        trace = update.diagnostics or {}
        self.latest = (
            (time.monotonic(), trace["views"], trace["quality"])
            if "views" in trace
            else None
        )
