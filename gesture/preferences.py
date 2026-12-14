"""Private local settings. Never persist speech opt-in, models or history."""

from dataclasses import dataclass, field, asdict
import json
import os
from pathlib import Path
import tempfile
import re

from .communication import DEFAULT_PHRASES
from .vocabulary import validate_mapping


def private_dir():
    root = (
        Path(os.environ["LOCALAPPDATA"]) / "GestureCommunicator"
        if os.name == "nt" and "LOCALAPPDATA" in os.environ
        else Path("private")
    )
    return root


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as file:
        temp = Path(file.name)
        try:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temp.replace(path)
        finally:
            file.close()
            temp.unlink(missing_ok=True)


@dataclass
class Preferences:
    camera: int = 0
    dark: bool = False
    volume: int = 90
    phrases: dict = field(default_factory=DEFAULT_PHRASES.copy)

    language: str = ""

    def __post_init__(self):
        if (
            not isinstance(self.language, str)
            or (
                self.language
                and not re.fullmatch(r"[a-zA-Z]{2,3}(-[a-zA-Z]{2})?", self.language)
            )
            or type(self.camera) is not int
            or not 0 <= self.camera <= 9
            or type(self.dark) is not bool
            or type(self.volume) is not int
            or not 0 <= self.volume <= 100
        ):
            raise ValueError("Invalid settings")
        self.phrases = validate_mapping(self.phrases)

    def save(self, path):
        atomic_text(path, json.dumps(asdict(self), ensure_ascii=False, indent=2))

    @classmethod
    def read(cls, path):
        try:
            return cls(**json.loads(Path(path).read_text(encoding="utf-8"))), ""
        except FileNotFoundError:
            return cls(), ""
        except (TypeError, ValueError, OSError, RecursionError):
            return cls(), "Settings could not be read. Using defaults for this session."
