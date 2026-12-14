"""Local few-shot lessons. Store bounded numeric examples, never executable objects."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np

from .decisions import Decision, reject
from .preferences import atomic_text
from .records import identifier
from .rules import UNKNOWN, classify
from .vocabulary import Entry, REGISTRY

SCHEMA = "gesture.lesson/1"
VERSION = "gesture.personal/1"
MIN_EXAMPLES = 3
MAX_EXAMPLES = 160
MAX_CLASSES = 5
RESERVED = {e.label.casefold() for e in REGISTRY} | {"no hand", "unknown"}


def clean(text, limit):
    if (
        not isinstance(text, str)
        or not text.strip()
        or not text.isprintable()
        or len(text) > limit
    ):
        raise ValueError(f"Enter 1 to {limit} printable characters")
    return text.strip()


def vector(views):
    if (
        not views.image3d.valid
        or not views.world3d.valid
        or views.handedness not in ("Left", "Right")
    ):
        raise ValueError("Show one complete hand with a consistent side")
    if any(classify(v.features) != UNKNOWN for v in (views.image3d, views.world3d)):
        raise ValueError("This resembles a built-in gesture. Try a different pose.")
    return views.world3d.vector("local")


def distances(rows, x):
    return np.sqrt(np.mean((np.asarray(rows) - x) ** 2, axis=-1))


@dataclass(frozen=True)
class Example:
    session: str
    label: str
    side: str
    light: str
    x: list


class Lesson:
    def __init__(self, person):
        self.person = identifier(person)
        self.rows = []
        self.meanings = {}

    def add(self, session, label, phrase, light, views, quality, *, negative=False):
        if not quality.usable:
            raise ValueError(quality.warnings[0])
        name = UNKNOWN if negative else clean(label, 28)
        if not negative and name.casefold() in RESERVED:
            raise ValueError("Choose a new name distinct from the built-in vocabulary")
        data = Example(
            identifier(session),
            name,
            views.handedness,
            identifier(light),
            vector(views).tolist(),
        )
        self._append(data, "" if negative else clean(phrase, 160))

    def _append(self, row, phrase):
        identifier(row.session)
        identifier(row.light)
        if len(self.rows) >= MAX_EXAMPLES:
            raise ValueError("Lesson full. Start another profile.")
        if row.side not in ("Left", "Right") or (
            self.rows and self.rows[0].side != row.side
        ):
            raise ValueError("Use the same hand throughout this profile")
        x = np.asarray(row.x)
        if (
            x.shape != (63,)
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
            or np.any(abs(x) > 12)
        ):
            raise ValueError("Invalid personal feature vector")
        name = row.label
        if name != UNKNOWN:
            if (
                clean(name, 28) != name
                or name.casefold() in RESERVED
                or clean(phrase, 160) != phrase
            ):
                raise ValueError("Invalid personal label or phrase")
            if name not in self.meanings and (
                len(self.meanings) >= MAX_CLASSES
                or name.casefold() in {k.casefold() for k in self.meanings}
            ):
                raise ValueError("Use up to five distinct personal labels")
            if self.meanings.get(name, phrase) != phrase:
                raise ValueError(
                    "Use the same phrase for this label throughout the lesson"
                )
        if self.rows:
            d = distances([r.x for r in self.rows], x)
            if min(d) < 0.001:
                raise ValueError(
                    "Duplicate example. Lower your hand and form the pose again."
                )
            if any(r.label != name and gap < 0.018 for r, gap in zip(self.rows, d)):
                raise ValueError(
                    "Too similar to a different label. Choose a more distinct pose."
                )
            peers = [r.x for r in self.rows if r.label == name]
            if (
                name != UNKNOWN
                and peers
                and distances(np.median(peers, axis=0), x) > 0.16
            ):
                raise ValueError(
                    "Inconsistent with this pose. Check the label or undo the previous example."
                )
        if name != UNKNOWN:
            self.meanings[name] = phrase
        self.rows.append(row)

    def undo(self):
        if self.rows:
            old = self.rows.pop()
            if not any(r.label == old.label for r in self.rows):
                self.meanings.pop(old.label, None)

    def counts(self):
        return Counter((r.session, r.label) for r in self.rows)

    def payload(self):
        return dict(
            schema=SCHEMA,
            person=self.person,
            meanings=self.meanings,
            examples=[asdict(r) for r in self.rows],
        )

    def save(self, path):
        atomic_text(
            path, json.dumps(self.payload(), ensure_ascii=False, allow_nan=False)
        )

    @classmethod
    def from_data(cls, data):
        if (
            not isinstance(data, dict)
            or data.get("schema") != SCHEMA
            or not isinstance(data.get("meanings"), dict)
        ):
            raise ValueError("Unsupported personal profile")
        lesson = cls(data["person"])
        for item in data["examples"]:
            row = Example(**item)
            lesson._append(row, data["meanings"].get(row.label, ""))
        if lesson.meanings != data["meanings"]:
            raise ValueError("Mappings do not match the lesson")
        return lesson

    @classmethod
    def read(cls, path):
        return cls.from_data(read_data(path))

    def publish(self, folder):
        results = validate([self])
        if not results["eligible"]:
            raise ValueError(
                "Held-out examples failed. Add distinct examples and more near misses."
            )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        path = Path(folder) / f"personal-{stamp}-{uuid4().hex[:8]}.json"
        atomic_text(
            path,
            json.dumps(
                dict(schema=VERSION, lesson=self.payload(), validation=results),
                ensure_ascii=False,
                allow_nan=False,
            ),
        )
        return path


def read_data(path):
    with Path(path).open("rb") as stream:
        data = stream.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("Personal profile is too large")
    return json.loads(data)


class Prototypes:
    """Euclidean RMS in a common local frame, with distance and rival tests."""

    def __init__(self, rows, method="median"):
        self.method = method
        self.side = rows[0].side
        self.classes = {}
        for name in sorted({r.label for r in rows} - {UNKNOWN}):
            group = np.array([r.x for r in rows if r.label == name])
            centre = np.median(group, axis=0)
            spread = np.percentile(distances(group, centre), 90)
            radius = float(np.clip(spread * 1.8, 0.026, 0.11))
            self.classes[name] = (centre if method == "median" else group, radius)

    def decide(self, x, side):
        if side != self.side:
            return reject("Different profile hand")
        scores = sorted(
            (float(np.min(distances(points, x))), name, radius)
            for name, (points, radius) in self.classes.items()
        )
        if not scores:
            return reject("No prototypes")
        distance, name, radius = scores[0]
        if distance >= radius:
            return reject("Outside personal class radius", radius - distance)
        if len(scores) > 1 and scores[1][0] - distance < 0.018:
            return reject(
                "Two personal poses are too close", scores[1][0] - distance, True
            )
        return Decision(name, "Personal pose", radius - distance)


def validate(lessons):
    """Hold out entire visits for one user, entire people for transfer."""
    if not lessons or len({lesson.person for lesson in lessons}) != len(lessons):
        raise ValueError("Supply one profile per participant")
    names = set(lessons[0].meanings)
    if not names or any(set(lesson.meanings) != names for lesson in lessons):
        raise ValueError("Use the same named poses in every profile")
    grouped = {}
    seen = set()
    for lesson in lessons:
        for r in lesson.rows:
            if len(lessons) > 1 and tuple(r.x) in seen:
                raise ValueError("Duplicate examples across participant profiles")
            seen.add(tuple(r.x))
            group = lesson.person if len(lessons) > 1 else r.session
            grouped.setdefault(group, []).append(r)
    if len(grouped) < 2:
        raise ValueError("Record a second visit with a new session code")
    for key, rows in grouped.items():
        counts = Counter(r.label for r in rows)
        for label in sorted(names | {UNKNOWN}):
            if counts[label] < MIN_EXAMPLES:
                raise ValueError(
                    f"{key} needs {MIN_EXAMPLES - counts[label]} more examples of {label}"
                )
    results = {}
    for method in ("median", "nearest"):
        folds = []
        for held, test in grouped.items():
            fitted = Prototypes(
                [r for k, rows in grouped.items() if k != held for r in rows], method
            )
            truth = Counter(r.label for r in test)
            correct = Counter()
            wrong = 0
            for r in test:
                prediction = fitted.decide(np.asarray(r.x), r.side).label
                if prediction == r.label:
                    correct[r.label] += 1
                elif prediction != UNKNOWN:
                    wrong += 1
            folds.append(
                dict(
                    group=held,
                    support=dict(truth),
                    recall={k: correct[k] / v for k, v in truth.items()},
                    false_accepts=truth[UNKNOWN] - correct[UNKNOWN],
                    wrong_messages=wrong,
                    correct=sum(correct.values()),
                )
            )
        results[method] = folds
    eligible = len(lessons) == 1 and all(
        f["wrong_messages"] == 0 and min(f["recall"].values()) >= 0.8
        for f in results["median"]
    )
    return dict(
        grouping="session" if len(lessons) == 1 else "participant",
        eligible=eligible,
        results=results,
    )


class PersonalModel:
    def __init__(self, lesson):
        self.estimator = Prototypes(lesson.rows)
        self.meanings = lesson.meanings.copy()
        self.entries = [
            Entry(
                "custom_" + sha256(name.encode()).hexdigest()[:16],
                name,
                "Use your taught pose with the same hand as in practice.",
                "personal",
                True,
                side=self.estimator.side,
                status="personal",
                requires="profile and two usable views",
                phrase=phrase,
            )
            for name, phrase in self.meanings.items()
        ]

    @classmethod
    def load(cls, path):
        data = read_data(path)
        if not isinstance(data, dict) or data.get("schema") != VERSION:
            raise ValueError("Choose a validated personal model version")
        lesson = Lesson.from_data(data["lesson"])
        report = validate([lesson])
        if not report["eligible"] or report != data.get("validation"):
            raise ValueError("Personal model validation failed")
        return cls(lesson)

    def predict(self, views):
        try:
            x = vector(views)
        except ValueError as error:
            return reject(str(error))
        return self.estimator.decide(x, views.handedness)
