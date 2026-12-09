"""Guided frame benchmark, independent of classifier fitting."""
import csv
from datetime import datetime
from pathlib import Path
from collections import Counter
from statistics import mean
from time import perf_counter_ns
from .temporal import TemporalClassifier


class Benchmark:
    def __init__(self, margin=0.0):
        self.temporal = TemporalClassifier()
        self.margin = margin
        self.previous_temporal = None
        self.plan = [(g, p, seconds) for g in ('Open Palm', 'Four Fingers')
                     for p, seconds in [('Front hold', 5), ('Rotate slowly to edge', 5),
                                        ('Edge hold', 5), ('Rotate slowly to front', 5)]]
        self.index = 0
        self.start = None
        self.ready_since = None
        self.record_start = None
        self.target_since = None
        self.previous = None
        self.rows = []
        self.done = False
        self.aborted = False
        self.closed = False
        folder = Path('benchmarks')
        folder.mkdir(exist_ok=True)
        self.path = folder / ('benchmark_comparison_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv')
        self.file = self.path.open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file, fieldnames=['phase','expected','elapsed_ms','predicted','hands','orientation','score','classification_ms','detection_ms','observation_ms','frame_interval_ms','label_switch','temporal_predicted','temporal_score','temporal_ms','temporal_switch','thumb_reference_angle','thumb_palm_gap','thumb_ip','thumb_direction','thumb_index_gap'])
        self.writer.writeheader()

    def update(self, now, hands, detection_ms, observation_ms):
        if self.done:
            return 'Benchmark complete'
        if self.start is None:
            self.start = now
        expected, phase, duration = self.plan[self.index]
        hand = hands[0] if len(hands) == 1 else None
        label = hand.label if hand else ('No hand' if not hands else 'Multiple hands')
        f = hand.features.get('image3d') if hand else None
        angle = getattr(f, 'palm_orientation', None)
        start_ns = perf_counter_ns()
        raw = hand.adaptive_score if hand else None
        if raw is None or f is None:
            self.temporal.reset()
            filtered = None
            temporal_label = label
        else:
            filtered = self.temporal.update(now, raw, angle, f.thumb_reference_angle, f.thumb_palm_gap)
            temporal_label = self.temporal.classify(self.margin)
        temporal_ms = (perf_counter_ns()-start_ns)/1e6
        front = angle is not None and angle <= 25
        edge = angle is not None and angle >= 65
        rotating = phase.startswith('Rotate')
        initial = edge if phase in ('Edge hold', 'Rotate slowly to front') else front
        target = edge if phase == 'Rotate slowly to edge' else front
        elapsed = now - self.start
        if self.record_start is None:
            if elapsed >= 30000:
                print(f'Readiness timeout: {expected} / {phase}; benchmark partial')
                self.done = True
                self.aborted = True
                return 'Benchmark stopped: readiness timeout'
            rest = 3000 if self.index in (0, 4) else 0
            if elapsed < rest or not initial:
                self.ready_since = None
                return f'{expected} | Prepare {"edge" if phase in ("Edge hold", "Rotate slowly to front") else "front"} | angle {angle if angle is None else round(angle)}'
            if self.ready_since is None:
                self.ready_since = now
            if now - self.ready_since < 700:
                return f'{expected} | Hold steady: preparing'
            self.record_start = now
        recorded = now - self.record_start
        if rotating:
            if target:
                if self.target_since is None:
                    self.target_since = now
            else:
                self.target_since = None
        reached = self.target_since is not None and now - self.target_since >= 700
        finished = (reached or recorded >= 15000) if rotating else recorded >= duration*1000
        if finished:
            if rotating and not reached:
                self.aborted = True
                print(f'Rotation target not reached: {expected} / {phase}')
            self.index += 1
            self.start = self.ready_since = self.record_start = self.target_since = None
            self.previous = None
            self.previous_temporal = None
            self.file.flush()
            if self.index == len(self.plan):
                self.done = True
                return 'Benchmark complete'
            g, p, _ = self.plan[self.index]
            return f'Next: {g} | {p}'
        prev = self.previous
        row = dict(phase=phase, expected=expected, elapsed_ms=recorded,
                   predicted=label, hands=len(hands), orientation=getattr(f,'palm_orientation',None),
                   score=hand.adaptive_score if hand else None,
                   classification_ms=hand.classification_ms if hand else None,
                   detection_ms=detection_ms, observation_ms=observation_ms,
                   frame_interval_ms=now-prev[0] if prev else None,
                   label_switch=int(label != prev[1]) if prev else 0,
                   temporal_predicted=temporal_label, temporal_score=filtered,
                   temporal_ms=temporal_ms,
                   temporal_switch=int(temporal_label != self.previous_temporal) if prev else 0,
                   **{key:getattr(f,key,None) for key in ('thumb_reference_angle','thumb_palm_gap','thumb_ip','thumb_direction','thumb_index_gap')})
        self.writer.writerow(row)
        self.rows.append(row)
        self.previous = (now,label)
        self.previous_temporal = temporal_label
        return f'{self.index+1}/8 {expected} | {phase} | angle {angle if angle is None else round(angle)} | {recorded/1000:.1f}s'

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.file.close()
        print(f'Benchmark CSV: {self.path} ({"complete" if self.done and not self.aborted else "partial"})')
        if not self.rows:
            return
        for name, rows in [('Overall',self.rows)] + [(g,[r for r in self.rows if r['expected']==g]) for g in ('Open Palm','Four Fingers')]:
            if not rows:
                continue
            n = len(rows)
            correct = sum(r['predicted']==r['expected'] for r in rows)
            temporal_correct = sum(r['temporal_predicted']==r['expected'] for r in rows)
            print(f'{name} temporal: {temporal_correct}/{n} correct ({100*temporal_correct/n:.1f}%), switches {sum(r["temporal_switch"] for r in rows)}, mean extra time {mean(r["temporal_ms"] for r in rows):.3f} ms')
            counts = Counter(r['predicted'] for r in rows)
            intervals = [r['frame_interval_ms'] for r in rows if r['frame_interval_ms'] is not None]
            times = [r['classification_ms'] for r in rows if r['classification_ms'] is not None]
            print(f'{name}: {correct}/{n} correct ({100*correct/n:.1f}%), Unknown {counts["Unknown"]}, no hand {counts["No hand"]}, multiple hands {counts["Multiple hands"]}, score available {sum(r["score"] is not None for r in rows)/n:.1%}, label switches {sum(r["label_switch"] for r in rows)}')
            if intervals and mean(intervals)>0:
                print(f'  FPS {1000/mean(intervals):.2f}')
            if times:
                print(f'  Classification mean {mean(times):.3f} ms, max {max(times):.3f} ms')
            print(f'  MediaPipe mean {mean(r["detection_ms"] for r in rows):.2f} ms')
