
import csv
from pathlib import Path
from datetime import datetime
from itertools import product
from dataclasses import asdict


class DataCollector:

    MODES = ("2d", "image3d", "world3d")

    def __init__(self, samples_per_group=5):

        self.plan = [
            (gesture, rotation, distance)
            for gesture, rotation, distance in product(
                ("Open Palm", "Four Fingers"),
                (0, 45, 90),
                ("Near", "Far")
            )
            for _ in range(samples_per_group)
        ]

        self.index = 0

        folder = Path("datasets")
        folder.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = folder / f"gesture_samples_{timestamp}.csv"

        self.columns = [
            "sample_id",
            "timestamp",
            "gesture",
            "rotation",
            "distance",
            "geometry",
            "valid",
            "status",
            "pip",
            "dip",
            "index_base",
            "thumb_ip",
            "thumb_direction",
            "thumb_index_gap",
            "thumb_palm_gap",
            "spread",
            "thumb_reference_angle"
        ]

        with self.path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns)
            writer.writeheader()

        print(f"Dataset created: {self.path}")

    @property
    def complete(self):
        return self.index >= len(self.plan)

    def prompt(self):

        if self.complete:
            return "Data collection complete!"

        gesture, rotation, distance = self.plan[self.index]

        return (
            f"{self.index + 1}/{len(self.plan)} | "
            f"{gesture} | {rotation} deg | {distance}"
        )

    def capture(self, hands):

        if self.complete:
            return "Collection already complete"

        if len(hands) > 1:
            return "Show only one hand"

        gesture, rotation, distance = self.plan[self.index]

        timestamp = datetime.now().isoformat()
        rows = []

        for mode in self.MODES:

            features = (
                hands[0].features.get(mode)
                if hands else None
            )

            row = {
                "sample_id": self.index + 1,
                "timestamp": timestamp,
                "gesture": gesture,
                "rotation": rotation,
                "distance": distance,
                "geometry": mode,
                "valid": int(features is not None),
                "status": (
                    "ok" if features is not None
                    else "invalid_features" if hands
                    else "no_hand"
                )
            }

            if features is not None:
                row.update(asdict(features))

            rows.append(row)

        with self.path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=self.columns
            )
            writer.writerows(rows)

        self.index += 1

        print(f"Saved sample {self.index}/{len(self.plan)}")

        return self.prompt()
