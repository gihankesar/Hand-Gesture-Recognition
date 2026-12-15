import csv
from pathlib import Path
from datetime import datetime
from itertools import product
from dataclasses import asdict
from collections import Counter
import math


class DataCollector:

    MODES = ("2d", "image3d", "world3d")
    GESTURES = ("Open Palm", "Four Fingers")
    ROTATIONS = (0, 45, 90)
    DISTANCES = ("Near", "Far")

    def __init__(self, samples_per_group=5):

        self.target = samples_per_group

        self.gesture = "Open Palm"
        self.rotation = 0
        self.distance = "Near"

        self.sample_id = 0
        self.rows = []
        self.counts = Counter()

        self.conditions = list(product(self.GESTURES, self.ROTATIONS, self.DISTANCES))

        folder = Path("datasets")
        folder.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        self.path = folder / f"gesture_v2_{timestamp}.csv"

        self.columns = [
            "sample_id",
            "timestamp",
            "gesture",
            "rotation",
            "distance",
            "geometry",
            "valid",
            "status",
            "hand_size_px",
            "pip",
            "dip",
            "index_base",
            "thumb_ip",
            "thumb_direction",
            "thumb_index_gap",
            "thumb_palm_gap",
            "spread",
            "thumb_reference_angle",
            "palm_orientation",
            "finger_base",
            "thumb_mcp",
        ]

        self.save()

        print(f"Dataset created: {self.path}")

    @property
    def condition(self):
        return (self.gesture, self.rotation, self.distance)

    @property
    def complete(self):
        return all(self.counts[c] >= self.target for c in self.conditions)

    @property
    def total(self):
        return sum(self.counts.values())

    def save(self):

        temporary = self.path.with_suffix(".tmp")

        with temporary.open("w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(file, fieldnames=self.columns)

            writer.writeheader()
            writer.writerows(self.rows)

        temporary.replace(self.path)

    def prompt(self):

        count = self.counts[self.condition]

        return (
            f"{self.gesture} | "
            f"{self.rotation} deg | "
            f"{self.distance} | "
            f"{count}/{self.target} | "
            f"Total: {self.total}"
        )

    def select_gesture(self, gesture):

        self.gesture = gesture
        return self.prompt()

    def cycle_rotation(self):

        index = self.ROTATIONS.index(self.rotation)

        self.rotation = self.ROTATIONS[(index + 1) % len(self.ROTATIONS)]

        return self.prompt()

    def toggle_distance(self):

        self.distance = "Far" if self.distance == "Near" else "Near"

        return self.prompt()

    def next_condition(self):

        index = self.conditions.index(self.condition)

        self.gesture, self.rotation, self.distance = self.conditions[
            (index + 1) % len(self.conditions)
        ]

        return self.prompt()

    def hand_size(self, hands):

        if len(hands) != 1:
            return None

        pixels = hands[0].pixels

        return math.dist(pixels[0], pixels[9])

    def capture(self, hands):

        if len(hands) > 1:
            return "Show only one hand"

        self.sample_id += 1

        timestamp = datetime.now().isoformat()
        size = self.hand_size(hands)

        for mode in self.MODES:

            features = hands[0].features.get(mode) if hands else None

            row = {
                "sample_id": self.sample_id,
                "timestamp": timestamp,
                "gesture": self.gesture,
                "rotation": self.rotation,
                "distance": self.distance,
                "geometry": mode,
                "valid": int(features is not None),
                "status": (
                    "ok"
                    if features is not None
                    else "invalid_features" if hands else "no_hand"
                ),
                "hand_size_px": size,
            }

            if features is not None:
                feature_data = asdict(features)

                # Articulation is stored separately as flattened CSV fields.
                articulation = feature_data.pop("articulation", None)

                row.update(feature_data)

                if articulation is not None:
                    row["finger_base"] = str(articulation["finger_base"])
                    row["thumb_mcp"] = articulation["thumb_mcp"]

            self.rows.append(row)

        self.counts[self.condition] += 1

        self.save()

        print(f"Saved: {self.prompt()}")

        return self.prompt()

    def undo(self):

        if not self.rows:
            return "Nothing to undo"

        last = self.rows[-1]
        last_id = last["sample_id"]

        condition = (last["gesture"], last["rotation"], last["distance"])

        self.rows = [row for row in self.rows if row["sample_id"] != last_id]

        self.counts[condition] -= 1

        self.gesture, self.rotation, self.distance = condition

        self.save()

        print(f"Removed sample {last_id}")

        return self.prompt()
