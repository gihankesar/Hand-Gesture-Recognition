"""Standalone desktop interface for the existing gesture communicator."""

from pathlib import Path
import time
import csv
import math
import queue
import threading
import multiprocessing as mproc
import sys
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import deque

import customtkinter as ctk

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "gesture_v2_20261209_155757_864396.csv"


def validate_dataset(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"geometry", "valid", "gesture", "palm_orientation", *FEATURES}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        rows = list(reader)
    counts = {"Open Palm": 0, "Four Fingers": 0}
    for row in rows:
        if (
            row["geometry"] != "image3d"
            or row["valid"] != "1"
            or row["gesture"] not in counts
        ):
            continue
        if not row["palm_orientation"]:
            continue
        try:
            values = [float(row[k]) for k in ("palm_orientation", *FEATURES)]
        except (ValueError, TypeError):
            raise ValueError("Invalid numeric training measurement")
        if not all(map(math.isfinite, values)) or not 0 <= values[0] <= 90:
            raise ValueError("Invalid orientation or non-finite feature")
        counts[row["gesture"]] += 1
    if min(counts.values()) < 10:
        raise ValueError(
            f"Need 10 valid Image3D samples with orientation per gesture. Found: {counts}"
        )
    model = AdaptiveClassifier(path)
    return (
        model,
        f"{len(rows)} rows | {sum(counts.values())} usable\nPalm: {counts['Open Palm']} | Four: {counts['Four Fingers']}",
    )


def speech_process(requests, errors):
    backend = None
    try:
        if sys.platform != "win32":
            from gesture.interface import Speech

            backend = Speech(True)
            if not backend.command:
                raise RuntimeError("Speech backend unavailable")
        while True:
            phrase = requests.get()
            if phrase is None:
                break
            try:
                if sys.platform == "win32":
                    # Fresh SAPI engine for every utterance; no shell interpolation.
                    code = (
                        "import sys, pyttsx3; e=pyttsx3.init(); "
                        "e.say(sys.argv[1]); e.runAndWait()"
                    )
                    subprocess.run(
                        [sys.executable, "-c", code, phrase],
                        check=True,
                        timeout=120,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                else:
                    backend.speak(phrase)
                    while backend.process is not None:
                        backend.check()
                        time.sleep(0.05)
                    if not backend.command:
                        raise RuntimeError("Speech backend failed")
            except Exception as exc:
                errors.put(str(exc))
    except Exception as exc:
        errors.put(str(exc))
    finally:
        if backend is not None:
            backend.stop()


class SpeechWorker:
    def __init__(self):
        ctx = mproc.get_context("spawn")
        self.requests = ctx.Queue(32)
        self.errors = ctx.Queue()
        self.process = ctx.Process(
            target=speech_process, args=(self.requests, self.errors), daemon=True
        )
        self.process.start()

    def speak(self, phrase):
        if not self.process.is_alive():
            return
        try:
            self.requests.put_nowait(phrase)
        except queue.Full:
            pass

    def clear(self):
        while True:
            try:
                self.requests.get_nowait()
            except queue.Empty:
                break

    def close(self):
        self.clear()
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass
        self.process.join(0.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1)
        for q in (self.requests, self.errors):
            q.cancel_join_thread()
            q.close()


class RecognitionWorker(threading.Thread):
    def __init__(self, adaptive):
        super().__init__(daemon=True)
        self.adaptive = adaptive
        self.stop_event = threading.Event()
        self.events = queue.SimpleQueue()
        self.lock = threading.Lock()
        self.latest = None

    def run(self):
        camera = detector = None
        try:
            vision = mp.tasks.vision
            detector = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(ROOT / "hand_landmarker.task")
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                )
            )
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                raise RuntimeError("Cannot open webcam")
            confirmation = Confirmation()
            limits = Thresholds()
            times = deque(maxlen=30)
            stamp = -1
            while not self.stop_event.is_set():
                t = time.perf_counter()
                ok, frame = camera.read()
                capture = (time.perf_counter() - t) * 1000
                if not ok:
                    raise RuntimeError("Camera frame unavailable")
                now = time.monotonic_ns() // 1000000
                stamp = max(now, stamp + 1)
                times.append(time.perf_counter())
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t = time.perf_counter()

                # detect_hands(frame)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp
                )

                detection = (time.perf_counter() - t) * 1000
                h, w = frame.shape[:2]

                # recognize_gesture(landmarks)
                hands = observe(result, w, h, "image3d", limits, adaptive=self.adaptive)

                labels = [hand.label for hand in hands]
                event = confirmation.update(labels, now)
                if event:
                    self.events.put(("gesture", event))
                t = time.perf_counter()
                for hand in hands:
                    points = [(int(x), int(y)) for x, y in hand.pixels]
                    if len(points) != 21:
                        continue
                    for edge in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                        cv2.line(
                            rgb, points[edge.start], points[edge.end], (80, 170, 255), 2
                        )
                    for point in points:
                        cv2.circle(rgb, point, 4, (74, 222, 128), -1)
                drawing = (time.perf_counter() - t) * 1000
                fps = (
                    (len(times) - 1) / max(1e-9, times[-1] - times[0])
                    if len(times) > 1
                    else 0
                )
                feature = hands[0].features.get("image3d") if hands else None
                angle = getattr(feature, "palm_orientation", None)
                with self.lock:
                    self.latest = (
                        stamp,
                        rgb,
                        " / ".join(labels) or "No hand",
                        confirmation.status,
                        fps,
                        angle,
                        capture,
                        detection,
                        sum(hand.classification_ms for hand in hands),
                        drawing,
                    )
        except Exception as exc:
            self.events.put(("error", str(exc)))
        finally:
            if camera is not None:
                camera.release()
            if detector is not None:
                detector.close()


class GestureApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Gesture Communicator | Accessible Communication")
        self.geometry("1080x800")
        self.minsize(1000, 780)
        self.grid_columnconfigure(0, weight=3, uniform="main")
        self.grid_columnconfigure(1, weight=2, uniform="main")
        self.grid_rowconfigure(1, weight=1)
        self.worker = self.job = None
        self.last_frame = None
        self.display_times = deque(maxlen=30)
        self.render_ms = 0
        self.closing = False
        self.adaptive = None
        self.speech = SpeechWorker()
        self.last_metrics = 0
        self.dataset_model = None
        self.transcript = Transcript()
        self.confirmation = Confirmation()
        self.limits = Thresholds()
        self.times = deque(maxlen=30)
        self.last_timestamp = -1
        self.dataset = DATA
        self.mode = tk.StringVar(value="Adaptive" if DATA.is_file() else "Basic")
        self.voice = tk.BooleanVar(value=True)
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(14, 8))
        ctk.CTkLabel(
            header, text="Gesture Communicator", font=("Segoe UI", 28, "bold")
        ).pack(anchor="w")
        ctk.CTkLabel(
            header,
            text="COMPUTER VISION  /  ACCESSIBLE COMMUNICATION",
            text_color="#8da5c4",
        ).pack(anchor="w")
        left = ctk.CTkFrame(self, corner_radius=14)
        left.grid(row=1, column=0, sticky="nsew", padx=(20, 8), pady=8)
        left.grid_propagate(False)
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(left, text="LIVE CAMERA", text_color="#8da5c4").grid(
            row=0, column=0, sticky="w", padx=14, pady=10
        )
        self.photo = None
        preview_area = tk.Frame(left, bg="#101827")
        preview_area.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)
        self.preview = tk.Label(
            preview_area,
            text="Camera stopped\nPress Start camera",
            bg="#101827",
            fg="#cbd5e1",
            borderwidth=0,
        )
        self.preview.place(relx=0, rely=0, relwidth=1, relheight=1)
        controls = ctk.CTkFrame(left, fg_color="transparent")
        controls.grid(row=2, column=0, pady=12)
        self.start_button = ctk.CTkButton(
            controls, text="Start camera", command=self.start, fg_color="#16805a"
        )
        self.start_button.pack(side="left", padx=5)
        ctk.CTkButton(
            controls, text="Stop", command=self.stop, fg_color="#475569", width=90
        ).pack(side="left", padx=5)
        right = ctk.CTkFrame(self, corner_radius=14)
        right.grid(row=1, column=1, sticky="nsew", padx=(8, 20), pady=8)
        right.pack_propagate(False)

        def label(text, **kw):
            w = ctk.CTkLabel(right, text=text, anchor="w", **kw)
            w.pack(fill="x", padx=16, pady=(5, 0))
            return w

        label("DETECTED GESTURE", text_color="#8da5c4")
        self.gesture = label(
            "No hand", font=("Segoe UI", 28, "bold"), text_color="#4ade80"
        )
        label("LATEST MESSAGE", text_color="#8da5c4")
        self.message = label(
            "—", font=("Segoe UI", 24, "bold"), wraplength=340, height=58
        )
        self.status = label("Ready", wraplength=340, justify="left", height=44)
        label("PERFORMANCE", text_color="#8da5c4")
        self.metrics = label(
            "FPS —   |   Orientation —\nDetection —   |   Classification —",
            justify="left",
            font=("Segoe UI", 14),
        )
        label("RECOGNITION MODE", text_color="#8da5c4")
        self.mode_menu = ctk.CTkOptionMenu(
            right, values=["Basic", "Adaptive"], variable=self.mode
        )
        self.mode_menu.pack(fill="x", padx=16, pady=6)
        self.dataset_button = ctk.CTkButton(
            right,
            text="Choose training CSV",
            command=self.choose_dataset,
            fg_color="#475569",
        )
        self.dataset_button.pack(fill="x", padx=16, pady=4)
        self.dataset_info = label(
            "No dataset selected",
            font=("Segoe UI", 11),
            wraplength=340,
            height=62,
            justify="left",
        )
        ctk.CTkSwitch(
            right,
            text="Automatic speech",
            variable=self.voice,
            command=self.toggle_speech,
        ).pack(anchor="w", padx=16, pady=10)
        bottom = ctk.CTkFrame(self, corner_radius=14)
        bottom.grid(row=2, column=0, columnspan=2, sticky="ew", padx=20, pady=(8, 16))
        ctk.CTkLabel(
            bottom, text="COMMUNICATION TRANSCRIPT", text_color="#8da5c4"
        ).pack(anchor="w", padx=14, pady=(8, 0))
        self.text = ctk.CTkTextbox(
            bottom, height=80, wrap="word", font=("Segoe UI", 16)
        )
        self.text.pack(fill="x", padx=14, pady=6)
        self.text.configure(state="disabled")
        buttons = ctk.CTkFrame(bottom, fg_color="transparent")
        buttons.pack(anchor="e", padx=14, pady=(0, 8))
        for name, action in [
            ("Undo", self.undo),
            ("Clear", self.clear),
            ("Speak all", self.read_transcript),
        ]:
            ctk.CTkButton(buttons, text=name, command=action, width=120).pack(
                side="left", padx=4
            )
        self.protocol("WM_DELETE_WINDOW", self.close)
        if DATA.is_file():
            self.load_dataset(DATA)

    def load_dataset(self, path):
        try:
            model, info = validate_dataset(path)
        except Exception as exc:
            messagebox.showerror(
                "Incompatible dataset",
                f"{Path(path).name}\n\n{exc}\n\nPrevious selection retained.",
            )
            return False
        self.dataset, self.dataset_model = Path(path), model
        self.dataset_info.configure(text=f"{self.dataset.name}\n{info}")
        self.mode.set("Adaptive")
        return True

    def choose_dataset(self):
        path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv")], initialdir=str(ROOT / "datasets")
        )
        if path:
            self.load_dataset(path)

    def toggle_speech(self):
        if not self.voice.get():
            self.speech.clear()

    def start(self):
        if self.worker is not None:
            return
        adaptive = None
        if self.mode.get() == "Adaptive":
            if self.dataset_model is None and not self.load_dataset(self.dataset):
                return
            adaptive = self.dataset_model
        self.last_frame = None
        self.display_times.clear()
        self.last_metrics = 0
        self.worker = RecognitionWorker(adaptive)
        for w in (self.start_button, self.mode_menu, self.dataset_button):
            w.configure(state="disabled")
        self.worker.start()
        self.tick()

    def tick(self):
        self.job = None
        worker = self.worker
        if worker is None:
            return
        try:
            while True:
                try:
                    kind, value = worker.events.get_nowait()
                except queue.Empty:
                    break
                if kind == "error":
                    raise RuntimeError(value)

                # display_text(text)
                if not worker.stop_event.is_set():
                    phrase = self.transcript.confirm(value)
                    self.refresh_text()
                    if self.voice.get():
                        self.speech.speak(phrase)
            if worker.stop_event.is_set() or not worker.is_alive():
                if worker.is_alive():
                    self.job = self.after(50, self.tick)
                    return
                self.finish_stop()
                return
            try:
                error = self.speech.errors.get_nowait()
            except queue.Empty:
                pass
            else:
                self.voice.set(False)
                self.status.configure(text="Speech unavailable: " + error)
            with worker.lock:
                latest = worker.latest
            if latest is not None and latest[0] != self.last_frame:
                (
                    stamp,
                    rgb,
                    gesture,
                    status,
                    fps,
                    angle,
                    capture,
                    detection,
                    classification,
                    drawing,
                ) = latest
                self.last_frame = stamp
                t = time.perf_counter()
                h, w = rgb.shape[:2]
                scale = min(
                    max(1, self.preview.winfo_width() - 8) / w,
                    max(1, self.preview.winfo_height() - 8) / h,
                    1.0,
                )
                size = (max(1, int(w * scale)), max(1, int(h * scale)))
                image = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
                if (
                    self.photo is None
                    or (self.photo.width(), self.photo.height()) != size
                ):
                    photo = ImageTk.PhotoImage(image, master=self.preview)
                    self.preview.configure(image=photo, text="")
                    self.photo = photo
                else:
                    self.photo.paste(image)
                self.render_ms = (time.perf_counter() - t) * 1000
                self.display_times.append(time.perf_counter())
                if self.gesture.cget("text") != gesture:
                    self.gesture.configure(text=gesture)
                if self.status.cget("text") != status:
                    self.status.configure(text=status)
                if time.monotonic() - self.last_metrics >= 0.5:
                    self.last_metrics = time.monotonic()
                    display = (
                        (len(self.display_times) - 1)
                        / max(1e-9, self.display_times[-1] - self.display_times[0])
                        if len(self.display_times) > 1
                        else 0
                    )
                    orientation = f"{angle:.1f}°" if angle is not None else "—"
                    self.metrics.configure(
                        text=f"Rec {fps:.1f} FPS | View {display:.1f} FPS | {orientation}\nCapture {capture:.1f} | Detect {detection:.1f} ms\nClass {classification:.2f} | Draw {drawing:.1f} | UI {self.render_ms:.1f} ms"
                    )
            self.job = self.after(33, self.tick)
        except Exception as exc:
            self.stop()
            messagebox.showerror("Recognition error", str(exc))
#clear text

    def refresh_text(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", " ".join(self.transcript.messages))
        self.text.configure(state="disabled")
        self.message.configure(
            text=self.transcript.messages[-1] if self.transcript.messages else "—"
        )

    def undo(self):
        self.transcript.undo()
        self.refresh_text()
    
#clear text

    def clear(self):
        self.transcript.clear()
        self.refresh_text()

    def read_transcript(self):
        if not self.transcript.messages:
            return
        if not self.speech.process.is_alive():
            self.speech.close()
            self.speech = SpeechWorker()
        self.speech.speak(" ".join(self.transcript.messages))

    def stop(self):
        if self.worker is not None:
            self.worker.stop_event.set()
            self.status.configure(text="Stopping camera…")
            if self.job is None:
                self.job = self.after(50, self.tick)
        else:
            self.finish_stop()
        self.speech.clear()

    def finish_stop(self):
        self.worker = None
        self.preview.configure(image="", text="Camera stopped\nPress Start camera")
        self.photo = None
        self.gesture.configure(text="No hand")
        self.status.configure(text="Camera stopped")
        self.metrics.configure(
            text="Recognition — | Display —\nCapture — | Detection —\nClass — | Draw — | UI —"
        )
        for w in (self.start_button, self.mode_menu, self.dataset_button):
            w.configure(state="normal")
        if self.closing:
            self.speech.close()
            self.destroy()

    def close(self):
        self.closing = True
        self.stop()


if __name__ == "__main__":
    mproc.freeze_support()
    import cv2
    import mediapipe as mp
    from PIL import Image, ImageTk
    from gesture.adaptive import AdaptiveClassifier, FEATURES
    from gesture.communication import Confirmation, Transcript
    from gesture.rules import Thresholds
    from gesture.session import observe

    cv2.setNumThreads(1)
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    GestureApp().mainloop()
