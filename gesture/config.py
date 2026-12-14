"""Shared options for the experimental GUI and file replay."""

from pathlib import Path

from .adaptive import AdaptiveClassifier
from .engine import Engine
from .views import MODES

TRAINING = (
    Path(__file__).resolve().parents[1]
    / "datasets/gesture_v2_20261209_155757_864396.csv"
)


def add_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--personal",
        type=Path,
        help="Explicitly enable a validated local personal JSON version",
    )
    group.add_argument(
        "--rules-only",
        action="store_true",
        help="Disable the bundled Image3D palm check",
    )
    group.add_argument(
        "--model", type=Path, help="Trusted local .joblib model for rule agreement"
    )
    parser.add_argument(
        "--strict-quality",
        action="store_true",
        help="Experimental two-view quality veto",
    )
    parser.add_argument("--geometry", choices=(*MODES, "auto"), default="image3d")
    parser.add_argument("--phrases", type=Path)
    parser.add_argument(
        "--profile",
        type=Path,
        help="Apply a Studio calibration profile after other geometry and timing options",
    )
    parser.add_argument("--hold-ms", type=int, default=450)
    parser.add_argument("--release-ms", type=int, default=350)


def configure(args):
    model = adaptive = None
    description = "Rules only"
    if args.model:
        try:
            from .learning import load_model

            model = load_model(args.model)
            description = (
                f"Agreement · {model.settings.algorithm} · {model.settings.mode}"
            )
        except Exception as error:
            if not hasattr(args, "developer"):
                raise ValueError(f"Cannot load model: {error}") from error
            description = "Fallback · requested model unavailable"
    elif not args.rules_only:
        if TRAINING.is_file():
            try:
                adaptive = AdaptiveClassifier(TRAINING, margin=0.2)
                description = "Rules + palm check"
            except (OSError, KeyError, ValueError, TypeError):
                description = "Fallback · palm data invalid"
        else:
            description = "Fallback · palm data missing"
    engine = Engine(model, args.geometry, args.hold_ms, args.release_ms, adaptive)
    engine.strict = getattr(args, "strict_quality", False)
    if getattr(args, "profile", None):
        from .calibration import Calibration

        try:
            Calibration.read(args.profile).apply(engine)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(
                f"Check your calibration file or omit --profile. {exc}"
            ) from exc
    if getattr(args, "personal", None):
        from .personal import PersonalModel

        try:
            engine.set_personal(PersonalModel.load(args.personal))
            description += " + personal"
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
            RecursionError,
        ) as exc:
            if not hasattr(args, "developer"):
                raise ValueError("Cannot verify personal model") from exc
            description = "Fallback · personal version unavailable"
    return engine, description
