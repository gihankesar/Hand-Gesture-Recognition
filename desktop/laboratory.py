"""Versioned local evaluations in a separate, cancellable Python process."""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from tkinter import filedialog, messagebox, ttk

from gesture.config import TRAINING
from gesture.options import ALGORITHMS, FAMILIES, REPRESENTATIONS
from gesture.preferences import private_dir


def analyze(paths, options, folder, cancel, refit=False):
    """Run from an I/O thread, never importing Tk or fitting in that thread."""
    mode = options["Data"]
    motion = mode == "Motion"
    search = options["Algorithm"] == "Search" and not motion
    legacy = mode == "V2 CSV"
    if not paths:
        raise ValueError("Choose at least two sessions or participants.")
    if refit and (legacy or motion or search or options["Algorithm"] == "Compare"):
        raise ValueError("Refit requires a single static model on raw sessions.")
    if sum(Path(path).stat().st_size for path in paths) > 64 * 1024**2:
        raise ValueError("Use up to 64 MiB of session files per run.")
    if motion and sum(Path(path).stat().st_size for path in paths) > 24 * 1024**2:
        raise ValueError("Use up to 24 MiB of clips per run.")
    if not (motion or search) and not 1 <= int(options["Trees"]) <= 500:
        raise ValueError("Use 1–500 trees per run.")
    folder.mkdir(parents=True, exist_ok=False)
    report = folder / "metrics.json"
    command = [sys.executable]
    if getattr(sys, "frozen", False):
        command.extend(
            [
                "--analysis-child",
                "motion" if motion else "search" if search else "static",
            ]
        )
    else:
        command.append(
            str(
                Path(__file__).resolve().parents[1]
                / (
                    "evaluate_motion.py"
                    if motion
                    else "run_experiments.py"
                    if search
                    else "evaluate_hybrid.py"
                )
            )
        )
    command.extend(str(Path(p).resolve()) for p in paths)
    command.extend(["--report", str(report)])
    if motion:
        command.extend(["--limit", options["DTW limit"]])
    elif search:
        if legacy:
            command.append("--legacy")
    else:
        if legacy:
            command.append("--legacy")
        algorithms = (
            ALGORITHMS if options["Algorithm"] == "Compare" else [options["Algorithm"]]
        )
        command.extend(
            [
                "--algorithms",
                *algorithms,
                "--modes",
                options["View"],
                "--features",
                options["Features"],
                "--plot",
                str(folder / "comparison.png"),
            ]
        )
        for key, flag in [
            ("C", "c"),
            ("Trees", "trees"),
            ("K", "neighbors"),
            ("Margin", "margin"),
            ("Seed", "seed"),
        ]:
            command.extend(["--" + flag, options[key]])
        if refit:
            command.extend(["--save-model", str(folder / "model.joblib")])
    log = folder / "analysis.log"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONIOENCODING="utf-8",
    )
    with log.open("wb") as out:
        with subprocess.Popen(
            command,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        ) as child:
            while child.poll() is None:
                if cancel.wait(0.1):
                    child.terminate()
                    try:
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        child.kill()
                    raise ValueError(
                        "Analysis cancelled. Ignore any partial files in this run."
                    )
    if child.returncode:
        lines = log.read_text(encoding="utf8", errors="replace").strip().splitlines()
        raise ValueError(
            lines[-1]
            if lines
            else "Analysis failed. Check the experimental installation."
        )
    return json.loads(report.read_text(encoding="utf8"))


def summary(report):
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    lines = [
        f"{report['complete']} complete, {report['excluded']} excluded. Held out by {report['grouping']}."
    ]
    for name, result in report["results"].items():
        lines.append(
            f"{name}   Accuracy {fmt(result['accuracy'])}   F1 {fmt(result['f1'])}"
        )
    return "\n".join(lines)


def matrix(result):
    labels = result["labels"]
    lines = [
        "Precision {:.3f}    Recall {:.3f}    F1 {:.3f}".format(
            result["precision"], result["recall"], result["f1"]
        ),
        f"Unknown rejected {round(result['unknown_count'] * result['unknown_recall'])}/{result['unknown_count']}    False accepts {result['false_accepts']}"
        if result["unknown_count"]
        else "Unknown rejection and false acceptance unavailable.",
        "Actual rows · predicted columns   /   " + ", ".join(labels),
    ]
    for label, row in zip(labels, result["confusion"]):
        lines.append(label + "    " + "      ".join(str(v) for v in row))
    lines.extend(["", "Per class · precision / recall / F1"])
    for name, v in result.get("by_class", {}).items():
        lines.append(
            f"{name}   {v['precision']:.2f} / {v['recall']:.2f} / {v['f1']:.2f}"
        )
    for condition, groups in result.get("conditions", {}).items():
        lines.append(
            condition
            + " · "
            + ", ".join(f"{k} {v['accuracy']:.0%}" for k, v in groups.items())
        )
    for fold in result.get("folds", []):
        lines.append(f"Held out {fold['group']}    {fold['correct']}/{fold['test']}")
    if result.get("configuration"):
        lines.append(str(result["configuration"]))
        lines.append(
            f"Prediction p95 {result['p95_ms']:.2f} ms    RSS {result['fit_process_rss_mib']:.0f} MiB"
        )
    return "\n".join(lines)


class Laboratory:
    def __init__(self, app):
        self.app = app
        tab = self.tab = app.tab("Models")
        self.paths = ()
        self.cancel = Event()
        self.running = False
        self.results = {}
        self.initial = (app.engine.model, app.engine.adaptive, app.description)
        self.fields = {}
        bar = app.panel(tab)
        bar.pack(fill="x")
        app.button(bar, "Select files", self.pick, compact=True).pack(side="left")
        self.info = app.label(bar, "V2 uses the bundled CSV", 13, "muted")
        self.info.pack(side="left", padx=8)
        form = app.panel(tab)
        form.pack(fill="x", pady=5)
        for index, (key, values) in enumerate(
            [
                ("Data", ("V2 CSV", "Static", "Motion")),
                ("Algorithm", (*ALGORITHMS, "Compare", "Search")),
                ("View", REPRESENTATIONS),
                ("Features", ("geometry", *(v for v in FAMILIES if v != "geometry"))),
                ("Margin", "0.2"),
                ("Seed", "42"),
                ("C", "1"),
                ("K", "5"),
                ("Trees", "50"),
                ("DTW limit", "0.25"),
            ]
        ):
            i, j = divmod(index, 4)
            app.label(form, key, 13).grid(row=i * 2, column=j, sticky="w")
            form.columnconfigure(j, weight=1)
            if isinstance(values, tuple):
                field = ttk.Combobox(form, state="readonly", values=values, width=10)
                field.current(0)
            else:
                field = ttk.Entry(form, width=8)
                field.insert(0, values)
            field.grid(row=i * 2 + 1, column=j, sticky="ew", padx=(0, 4))
            self.fields[key] = field
        self.run_button = app.button(form, "Validate", self.run, True, True)
        self.run_button.grid(row=4, column=2, rowspan=2, sticky="ew")
        app.button(form, "Cancel", self.cancel.set, compact=True).grid(
            row=4, column=3, rowspan=2
        )
        actions = app.panel(tab)
        actions.pack(fill="x", pady=4)
        for name, fn in [
            ("Refit + save", lambda: self.run(True)),
            ("Import", self.load),
            ("Export", self.export),
            ("Restore", lambda: self.install(*self.initial)),
        ]:
            app.button(actions, name, fn, compact=True).pack(side="left", padx=1)
        self.select = ttk.Combobox(tab, state="readonly")
        self.select.pack(fill="x", pady=2)
        self.select.bind("<<ComboboxSelected>>", self.details)
        output = app.panel(tab)
        output.pack(fill="both", expand=True)
        self.display = app.text(output)
        scroll = ttk.Scrollbar(output, command=self.display.yview)
        scroll.pack(side="right", fill="y")
        self.display.configure(yscrollcommand=scroll.set)
        self.display.pack(side="left", fill="both", expand=True)
        app.show(
            self.display,
            "Choose Compare for one configuration across algorithms. Search uses a preset grid, including feature selection, routing and an eight-unit neural network. Search ignores the individual settings. V2 covers two classes only. Static needs paired landmark files. Motion uses only the DTW limit.\n\nRefit validates before training on all known rows. Import only your own trusted models. Restore returns to the launch strategy.",
        )

    def pick(self):
        paths = filedialog.askopenfilenames(
            parent=self.app,
            title="Select static or motion sessions",
            filetypes=[("Sessions", "*.jsonl")],
        )
        if paths:
            self.paths = paths
            if self.fields["Data"].get() == "V2 CSV":
                self.fields["Data"].set("Static")
            self.info.configure(text=f"{len(paths)} local files · V2 uses bundled CSV")

    def run(self, refit=False):
        if self.running:
            return self.app.message("A validation is already running.")
        options = {k: w.get() for k, w in self.fields.items()}
        paths = [TRAINING] if options["Data"] == "V2 CSV" else self.paths
        folder = private_dir() / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.running = True
        self.cancel.clear()
        self.run_button.configure(text="Running…")

        def finish():
            self.running = False
            self.run_button.configure(text="Validate")

        def failed(exc):
            finish()
            self.app.message(exc, True)

        def done(report):
            finish()
            self.results = report["results"]
            self.select.configure(values=list(self.results))
            self.select.current(0)
            self.overview = summary(report) + f"\n\nLocal files\n{folder.resolve()}"
            self.details()
            self.app.message("Validation complete. Results saved locally.")

        self.app.run_io(
            lambda: analyze(paths, options, folder, self.cancel, refit), done, failed
        )

    def details(self, event=None):
        if self.results:
            self.app.show(
                self.display,
                matrix(self.results[self.select.get()]) + "\n\n" + self.overview,
            )
            self.display.yview_moveto(0)

    def install(self, model, adaptive, description):
        if self.app.worker:
            return self.app.message("Stop the camera before changing models.")
        self.app.engine.model = model
        self.app.engine.adaptive = adaptive
        self.app.engine.interrupt()
        self.app.source.configure(text=description)
        self.app.message("Recognition strategy updated.")

    def load(self):
        if self.app.worker:
            return self.app.message("Stop the camera before loading a model.")
        path = filedialog.askopenfilename(
            parent=self.app, filetypes=[("Trusted model", "*.joblib")]
        )
        if not path or not messagebox.askyesno(
            "Trust this local file?",
            "Joblib files can execute arbitrary code. Only load a model you made and trust.\n\nLoad this model?",
            parent=self.app,
            default="no",
        ):
            return

        def read():
            from gesture.learning import load_model, metadata

            model = load_model(path)
            return model, json.dumps(metadata(model), indent=2)

        def ready(result):
            model, header = result
            self.install(
                model,
                None,
                f"Agreement · {model.settings.algorithm} · {model.settings.mode}",
            )
            self.app.show(self.display, header)

        self.app.run_io(read, ready)

    def export(self):
        model = self.app.engine.model
        if model is None:
            return self.app.message("Import a compatible five-pose model first.")
        path = filedialog.asksaveasfilename(parent=self.app, defaultextension=".joblib")
        if path:

            def save():
                from gesture.learning import save_model

                save_model(model, path)

            self.app.run_io(
                save, lambda _: self.app.message("Saved a new model version.")
            )
