"""Optional offline scikit-learn models. Load only trusted local artifacts."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .adaptive import FEATURES
from .decisions import Decision, reject
from .rules import GESTURES, UNKNOWN
from .views import MODES, preferred

from .options import ALGORITHMS, FAMILIES, REPRESENTATIONS, VERSION


@dataclass(frozen=True)
class Settings:
    algorithm: str = "logistic"
    mode: str = "world3d"
    kind: str = "geometry"
    margin: float = 0.2
    seed: int = 42
    c: float = 1.0
    neighbors: int = 5
    trees: int = 100

    def __post_init__(self):
        if (
            self.algorithm not in ALGORITHMS
            or self.mode not in REPRESENTATIONS
            or self.kind not in FAMILIES
        ):
            raise ValueError("Unsupported model configuration")
        if not 0 <= self.margin < 1 or not math.isfinite(self.c) or self.c <= 0:
            raise ValueError("Require margin in [0,1) and positive finite C")
        if min(self.neighbors, self.trees) < 1 or not 0 <= self.seed < 2**32:
            raise ValueError("Check neighbor count, tree count and random seed")

    @property
    def inputs(self):
        return (
            MODES
            if self.mode in ("consensus", "weighted", "orientation")
            else (self.mode,)
        )

    def pipeline(self):
        classifier = {
            "logistic": LogisticRegression(
                C=self.c, max_iter=2000, random_state=self.seed
            ),
            "knn": KNeighborsClassifier(
                n_neighbors=self.neighbors, algorithm="kd_tree"
            ),
            "svm": SVC(
                C=self.c,
                kernel="rbf",
                decision_function_shape="ovr",
                random_state=self.seed,
            ),
            "boost": GradientBoostingClassifier(
                n_estimators=self.trees, random_state=self.seed, max_depth=2
            ),
            "forest": RandomForestClassifier(
                n_estimators=self.trees, random_state=self.seed, n_jobs=1
            ),
        }[self.algorithm]
        return make_pipeline(StandardScaler(), classifier)


def scores(estimator, vector):
    """Comparable vote vectors within an algorithm. No calibration claim."""
    x = vector[None, :]
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x)[0]
    # SVC returns one signed margin for two classes or one OVR score per class.
    raw = estimator.decision_function(x)[0]
    if np.ndim(raw) == 0:
        raw = np.array([-raw, raw])
    values = np.exp(raw - raw.max())
    return values / values.sum()


def gap(values):
    second, first = np.sort(values)[-2:]
    return float(first - second)


@dataclass
class Model:
    settings: Settings
    estimators: list

    @property
    def classes(self):
        return tuple(map(str, self.estimators[0].classes_))

    def predict(self, views):
        votes = []
        selected = None
        if self.settings.mode == "orientation":
            if not views.image3d.valid:
                return reject("Missing Image3D orientation")
            selected = preferred(views.image3d.features.palm_orientation)
        for mode, estimator in zip(self.settings.inputs, self.estimators, strict=True):
            if selected and mode != selected:
                continue
            x = views.vector(mode, self.settings.kind)
            if x is None or not np.isfinite(x).all():
                return reject(f"Missing {mode} features")
            vote = scores(estimator, x)
            if not np.isfinite(vote).all():
                return reject("Invalid model output")
            votes.append(vote)
        conflict = len({np.argmax(v) for v in votes}) > 1
        if self.settings.mode == "consensus":
            if conflict:
                return reject("Model views disagree", conflict=True)
            combined = min(votes, key=gap)
        elif self.settings.mode == "weighted":
            weights = [gap(v) for v in votes]
            if not sum(weights):
                return reject("Tied votes", 0.0)
            combined = np.average(votes, axis=0, weights=weights)
        else:
            combined = votes[0]
        score = gap(combined)
        if score <= self.settings.margin:
            return reject("Small vote gap", score, conflict)
        return Decision(
            self.classes[np.argmax(combined)], self.settings.algorithm, score, conflict
        )


def train(samples, settings):
    """Fit preprocessing and model on known training rows only."""
    known = [s for s in samples if s.label != UNKNOWN]
    labels = [s.label for s in known]
    if len(set(labels)) < 2:
        raise ValueError("Need at least two training classes")
    if settings.algorithm == "knn" and settings.neighbors > len(labels):
        raise ValueError("K exceeds training fold size")
    estimators = []
    for mode in settings.inputs:
        vectors = [s.views.vector(mode, settings.kind) for s in known]
        if any(v is None for v in vectors) or not np.isfinite(vectors).all():
            raise ValueError(f"Missing or invalid {mode} {settings.kind} measurements")
        estimators.append(settings.pipeline().fit(np.stack(vectors), labels))
    return Model(settings, estimators)


def metadata(model):
    return dict(
        schema=VERSION,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        classes=list(model.classes),
        settings=asdict(model.settings),
    )


def save_model(model, path):
    if set(model.classes) != set(GESTURES):
        raise ValueError("Live models require the complete five-pose vocabulary")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of an earlier experiment.
    file = path.open("xb")
    try:
        with file:
            file.write((json.dumps(metadata(model)) + "\n").encode())
            joblib.dump(model, file, compress=3)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def load_model(path):
    """joblib can execute code. Only use files you created and trust."""
    with Path(path).open("rb") as file:
        header = json.loads(file.readline(8192))
        expected = (VERSION, sklearn.__version__, np.__version__)
        if (
            not isinstance(header, dict)
            or tuple(header.get(k) for k in ("schema", "sklearn", "numpy")) != expected
        ):
            raise ValueError("Unsupported model schema or library versions")
        model = joblib.load(file)
    if (
        not isinstance(model, Model)
        or metadata(model) != header
        or set(model.classes) != set(GESTURES)
    ):
        raise ValueError("Model metadata or vocabulary mismatch")
    Settings(**asdict(model.settings))
    width = {"geometry": 15, "local": 63, "hybrid": 78, "thumb": len(FEATURES)}[
        model.settings.kind
    ]
    if model.settings.mode == "paired":
        width *= 2
    if len(model.estimators) != len(model.settings.inputs) or any(
        tuple(estimator.classes_) != model.classes or estimator.n_features_in_ != width
        for estimator in model.estimators
    ):
        raise ValueError("Model inputs or classes mismatch")
    return model
