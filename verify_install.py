"""Check the local desktop stack without opening a camera, speaking or recording."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
import platform
import sys
import tempfile


def verify():
    print("Python", platform.python_version(), platform.machine(), platform.system())
    if sys.version_info[:2] != (3, 12):
        print("Recommended interpreter is 64-bit Python 3.12.")
    for module in (
        "numpy",
        "cv2",
        "mediapipe",
        "PIL.ImageTk",
        "sklearn",
        "joblib",
        "scipy",
        "matplotlib",
        "psutil",
        "tkinter",
    ):
        loaded = import_module(module)
        print(module, getattr(loaded, "__version__", "OK"))
    import tkinter as tk
    import mediapipe as mp
    from gesture.config import TRAINING
    from gesture.adaptive import AdaptiveClassifier
    from gesture.preferences import private_dir
    from gesture.interface import Speech

    root = tk.Tk()
    root.withdraw()
    try:
        print("Tk", root.tk.call("info", "patchlevel"))
    finally:
        root.destroy()
    path = Path(__file__).resolve().with_name("hand_landmarker.task")
    if (
        sha256(path.read_bytes()).hexdigest()
        != "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
    ):
        raise ValueError("Restore the repository copy of hand_landmarker.task")
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    with vision.HandLandmarker.create_from_options(options):
        print("MediaPipe hand detector initialized")
    if TRAINING.is_file():
        AdaptiveClassifier(TRAINING, margin=0.2)
        print("Optional palm check loaded")
    else:
        print("Palm CSV absent. Rules remain available.")
    folder = private_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=folder):
        print("Writable local folder", folder.resolve())
    if sys.platform == "win32":
        import_module("pyttsx3.drivers.sapi5")
    print("Speech command available" if Speech(True).command else "Text only")
    print("Offline checks passed. Try a camera and speech in the application.")


if __name__ == "__main__":
    try:
        verify()
    except Exception as error:
        sys.exit(
            f"Setup failed. Check the virtual environment, desktop display and file permissions. {error}"
        )
