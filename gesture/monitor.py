"""Optional preview metrics; no changes to classifier parameters."""
from collections import deque
from time import perf_counter
import numpy as np


class PerformanceMonitor:
    def __init__(self):
        self.times = deque(maxlen=31)
        self.detection = deque(maxlen=30)
        self.observation = deque(maxlen=30)

    def show(self, cv2, hands, geometry, detection_ms, observation_ms):
        self.times.append(perf_counter())
        self.detection.append(detection_ms)
        self.observation.append(observation_ms)
        span = self.times[-1] - self.times[0]
        fps = (len(self.times)-1)/span if span > 0 else 0
        lines = [f"FPS: {fps:.1f} (rolling)",
                 f"MediaPipe: {np.mean(self.detection):.2f} ms (mean)",
                 f"Observe: {np.mean(self.observation):.2f} ms (mean)",
                 f"Geometry: {geometry}"]
        if not hands:
            lines.append("No hand detected")
        for i, hand in enumerate(hands, 1):
            f = hand.features.get(geometry)
            angle = getattr(f, "palm_orientation", None)
            score = hand.adaptive_score
            lines.extend([f"Hand {i}: {hand.label}",
                          f"  Classification: {hand.classification_ms:.3f} ms",
                          "  Orientation: " + (f"{angle:.1f} deg" if angle is not None else "N/A"),
                          "  Adaptive score: " + (f"{score:+.3f}" if score is not None else "N/A")])
        panel = np.zeros((max(220, 28*len(lines)+24), 520, 3), dtype=np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(panel, line, (12, 25+28*i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.imshow("Performance monitor", panel)
