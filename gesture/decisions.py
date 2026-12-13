"""Decision policies shared by offline evaluation and live communication."""

from dataclasses import dataclass

from .rules import UNKNOWN, classify
from .views import Views


@dataclass(frozen=True)
class Decision:
    label: str
    reason: str
    score: float | None = None
    conflict: bool = False


def reject(reason, score=None, conflict=False):
    return Decision(UNKNOWN, reason, score, conflict)


def decide(views: Views, model=None, policy="rules", mode="world3d"):
    """In agreement mode a weak vote, missing input or conflict vetoes speech."""
    selected = views.select(mode)
    if not selected:
        return reject("Invalid geometry")
    rule = classify(getattr(views, selected).features)
    if policy == "rules" or model is None:
        source = "Rules" if policy == "rules" else "No model, rules"
        return Decision(rule, f"{source} · {selected}")
    learned = model.predict(views)
    if policy == "model":
        return learned
    if policy != "agreement":
        raise ValueError("Unknown decision strategy")
    if learned.label == UNKNOWN or learned.conflict:
        return reject(
            learned.reason if not learned.conflict else "Model views disagree",
            learned.score,
            learned.conflict,
        )
    if rule != learned.label:
        return reject(f"Rules {rule} / model {learned.label}", learned.score, True)
    return Decision(rule, f"Agreement · {selected}", learned.score)
