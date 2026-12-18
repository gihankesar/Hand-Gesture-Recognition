"""Run the webcam communicator or replay a constant-frame-rate recording."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time

from gesture.communication import Confirmation, Transcript
from gesture.geometry import calculate_angle
from gesture.rules import Thresholds
from gesture.session import PracticeTrial, observe
from gesture.collector import DataCollector


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()

    source.add_argument("--camera", type=int, default=0,
                        help="camera device index (default 0)")
    source.add_argument("--video",
                        help="path to a constant-frame-rate video")

    cli.add_argument("--headless", action="store_true",
                     help="omit the preview and keyboard controls")
    cli.add_argument("--trace", action="store_true",
                     help="emit one JSON object per frame to stdout")
    cli.add_argument("--geometry",
                     choices=["2d", "image3d", "world3d"],
                     default="2d")
    cli.add_argument("--model", type=Path,
                     default=Path(__file__).with_name("hand_landmarker.task"))
    cli.add_argument("--hold-ms", type=int, default=500)
    cli.add_argument("--release-ms", type=int, default=350)
    cli.add_argument("--max-gap-ms", type=int, default=250)

    for name, value in asdict(Thresholds()).items():
        cli.add_argument("--" + name.replace("_", "-"),
                         type=float, default=value)

    cli.add_argument("--phrases",
                     help="JSON file overriding gesture-to-phrase mappings")
    cli.add_argument("--speak", action="store_true",
                     help="enable optional local speech")
    cli.add_argument("--collect", action="store_true",
                     help="enable guided dataset collection")
    cli.add_argument("--collect-l2", action="store_true",
                     help="run the separate guided L2 index-finger collection")
    cli.add_argument("--l2-participant-id",
                     help="pseudonymous participant ID for --collect-l2")
    cli.add_argument("--l2-session-id",
                     help="pseudonymous session ID for --collect-l2")
    cli.add_argument("--l2-output", type=Path,
                     default=Path("datasets/l2_records.jsonl"),
                     help="JSONL destination for --collect-l2")
    cli.add_argument("--l2-seed", type=int,
                     help="optional seed to reproduce the randomized L2 trial order")

    cli.add_argument("--adaptive", type=Path, metavar="CSV",
                     help="enable experimental Image3D classifier using training CSV")
    cli.add_argument("--adaptive-margin", type=float, default=0.0)
    cli.add_argument("--monitor", action="store_true", help="show live performance metrics")
    cli.add_argument("--benchmark", action="store_true", help="guided live benchmark")
    return cli


def run(args):
    import cv2
    import mediapipe as mp

    from gesture.interface import Speech, draw, load_phrases

    if args.collect_l2:
        return run_l2_collection(args, cv2, mp)

    limits = Thresholds(**{
        key: getattr(args, key)
        for key in asdict(Thresholds())
    })

    confirmation = Confirmation(
        args.hold_ms,
        args.release_ms,
        args.max_gap_ms
    )

    transcript = Transcript(load_phrases(args.phrases))

    if not args.model.is_file():
        raise ValueError(f"Missing MediaPipe task bundle: {args.model}")

    if args.collect and (args.headless or args.video or args.trace):
        raise ValueError("Collection requires a live camera preview without trace mode")

    if args.benchmark and (args.headless or args.video or args.collect or args.trace or args.adaptive is None):
        raise ValueError("Benchmark requires adaptive mode and live preview")
    adaptive = None
    if args.adaptive is not None:
        if args.collect:
            raise ValueError("Use collection and adaptive modes separately")
        from gesture.adaptive import AdaptiveClassifier
        adaptive = AdaptiveClassifier(args.adaptive, margin=args.adaptive_margin)
        args.geometry = "image3d"

    if args.monitor and (args.headless or args.collect):
        raise ValueError("Monitor requires preview and cannot run with collection")
    if args.monitor:
        from gesture.monitor import PerformanceMonitor
        monitor = PerformanceMonitor()
    speech = Speech(args.speak)

    vision = mp.tasks.vision

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(args.model)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    source = args.video if args.video is not None else args.camera
    camera = cv2.VideoCapture(source)

    index = 0
    previous_ms = -1
    trial = None
    trial_text = ""
    diagnostics = False
    window_created = False

    collector = None
    collection_text = ""
    benchmark = None

    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"Cannot open {source!r}. Check camera or video."
            )

        if (
            not args.headless
            and sys.platform.startswith("linux")
            and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
        ):
            raise RuntimeError(
                "No display session. Use --headless or run from a desktop."
            )

        fps = camera.get(cv2.CAP_PROP_FPS) if args.video else None

        if args.video and (
            not math.isfinite(fps) or not 0 < fps <= 1000
        ):
            raise ValueError(
                "Replay requires a valid frame rate of at most 1000 FPS"
            )

        # Initialize only when collection mode is enabled.
        if args.collect:
            collector = DataCollector()
            collection_text = collector.prompt()

        if args.benchmark:
            from gesture.benchmark import Benchmark
            benchmark = Benchmark(margin=args.adaptive_margin)

        with vision.HandLandmarker.create_from_options(options) as detector:

            while True:
                success, frame = camera.read()

                if not success:
                    if args.video and index:
                        break

                    raise RuntimeError(
                        f"Could not read frame {index} from {source!r}."
                    )

                now = (
                    round(index * 1000 / fps)
                    if args.video
                    else time.monotonic_ns() // 1_000_000
                )

                timestamp = max(now, previous_ms + 1)
                previous_ms = timestamp

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )

                detection_start = time.perf_counter_ns()
                result = detector.detect_for_video(image, timestamp)
                detection_ms = (time.perf_counter_ns() - detection_start) / 1e6
                observation_start = time.perf_counter_ns()

                height, width = frame.shape[:2]

                hands = observe(
                    result,
                    width,
                    height,
                    args.geometry,
                    limits,
                    diagnostics or collector is not None,
                    adaptive=adaptive
                )

                observation_ms = (time.perf_counter_ns() - observation_start) / 1e6
                labels = [hand.label for hand in hands]

                event = confirmation.update(labels, now) if benchmark is None else None
                phrase = transcript.confirm(event) if event else None

                speech.check()

                if phrase:
                    speech.speak(phrase)

                    if not args.trace:
                        print(f"{event}: {phrase}", flush=True)

                if args.trace:
                    print(
                        json.dumps(
                            dict(
                                frame=index,
                                time_ms=now,
                                labels=labels,
                                event=event,
                                phrase=phrase
                            ),
                            ensure_ascii=False
                        ),
                        flush=True
                    )

                if diagnostics:
                    print(
                        [hand.features for hand in hands]
                        or "No hand to measure",
                        file=sys.stderr
                    )

                    diagnostics = False

                if trial:
                    trial_text = trial.update(now, labels, event)

                    if trial.done:
                        trial = None

                index += 1

                if args.headless:
                    continue

                display_text = trial_text
                if benchmark is not None:
                    display_text = benchmark.update(now, hands, detection_ms, observation_ms)
                    if benchmark.done:
                        break

                if collector is not None:
                    display_text = collection_text
                    size = collector.hand_size(hands)

                    if size is not None:
                        display_text += f" | {size:.0f}px"
                draw(
                    frame,
                    hands,
                    connections,
                    confirmation.status,
                    transcript.messages,
                    display_text
                )

                window_created = True
                if args.monitor:
                    monitor.show(cv2, hands, args.geometry, detection_ms, observation_ms)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

                # Capture a dataset sample.
                if collector is not None:

                    if key == ord(" "):
                        collection_text = collector.capture(hands)

                    elif key == ord("1"):
                        collection_text = collector.select_gesture(
                            "Open Palm"
                        )

                    elif key == ord("2"):
                        collection_text = collector.select_gesture(
                            "Four Fingers"
                        )

                    elif key == ord("r"):
                        collection_text = collector.cycle_rotation()

                    elif key == ord("d"):
                        collection_text = collector.toggle_distance()

                    elif key == ord("n"):
                        collection_text = collector.next_condition()

                    elif key == ord("z"):
                        collection_text = collector.undo()

                    elif key == ord("m"):
                        diagnostics = True

                elif key == ord("m"):
                    diagnostics = True

                elif key == ord("-"):
                    trial = PracticeTrial(now, args.hold_ms)

                elif key in (ord("c"), ord("u")):

                    if key == ord("c"):
                        transcript.clear()
                    else:
                        transcript.undo()

                    speech.stop()

                    print(
                        "Text:",
                        " ".join(transcript.messages) or "(empty)",
                        file=sys.stderr
                    )

    except cv2.error as error:
        raise RuntimeError(
            f"OpenCV capture or display failed: {error}"
        ) from error

    finally:
        if benchmark is not None:
            benchmark.close()
        camera.release()
        speech.stop()

        if window_created:
            cv2.destroyAllWindows()


def main(argv=None):
    args = parser().parse_args(argv)

    try:
        run(args)

    except KeyboardInterrupt:
        return 0

    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Hand tracker: {error}", file=sys.stderr)
        return 1

    return 0


def run_l2_collection(args, cv2, mp):
    """Run the independent guided L2 camera workflow."""
    from gesture.l2_collector import (
        L2GuidedCollector,
        PHYSICAL_HANDS,
        physical_handedness,
    )
    from gesture.l2_instructions import draw_l2_instruction_panel

    incompatible = (
        args.headless
        or args.video is not None
        or args.trace
        or args.collect
        or args.benchmark
        or args.adaptive is not None
        or args.monitor
    )
    if incompatible:
        raise ValueError(
            "--collect-l2 requires a live camera preview and cannot be combined "
            "with --headless, --video, --trace, --collect, --benchmark, "
            "--adaptive, or --monitor"
        )
    if not args.l2_participant_id or not args.l2_session_id:
        raise ValueError(
            "--collect-l2 requires pseudonymous --l2-participant-id and "
            "--l2-session-id values"
        )
    if not args.model.is_file():
        raise ValueError(f"Missing MediaPipe task bundle: {args.model}")
    if (
        sys.platform.startswith("linux")
        and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    ):
        raise RuntimeError(
            "L2 collection needs a desktop display session and camera preview."
        )

    collector = L2GuidedCollector(
        participant_id=args.l2_participant_id,
        session_id=args.l2_session_id,
        output_path=str(args.l2_output),
        seed=args.l2_seed,
    )

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    camera = cv2.VideoCapture(args.camera)
    window_created = False
    previous_ms = -1
    frame_index = 0
    hand_check_index = 0
    feedback = None

    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"Cannot open camera {args.camera!r}. Check camera access."
            )

        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError(f"Could not read camera frame {frame_index}.")

                now = max(time.monotonic_ns() // 1_000_000, previous_ms + 1)
                previous_ms = now
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                result = detector.detect_for_video(image, now)
                height, width = frame.shape[:2]

                if hand_check_index < len(PHYSICAL_HANDS):
                    requested_hand = PHYSICAL_HANDS[hand_check_index]
                    detected_hand = physical_handedness(result)
                    shown_hand = detected_hand or "unavailable"
                    active_label = None
                    lines = [
                        f"Hand check {hand_check_index + 1}/2: show PHYSICAL "
                        f"{requested_hand}; mapped detection: {shown_hand}.",
                        f"Press {requested_hand[0].lower()} only if both sides agree; Q quits.",
                    ]
                elif collector.complete:
                    break
                else:
                    trial = collector.current_trial
                    active_label = trial.label
                    cues = {
                        "Extended": (
                            "Straight: extend the index comfortably; do not force it."
                        ),
                        "Partially Flexed": (
                            "Hook: bend PIP and DIP; keep fingertip away from palm."
                        ),
                        "Curled": (
                            "Curl: bend index toward palm; distinct from relaxed."
                        ),
                    }
                    lines = [
                        f"Trial {collector.index + 1}/{len(collector.trials)}: "
                        f"{trial.label} | physical {trial.handedness} | "
                        f"repeat {trial.repetition}/3",
                        cues[trial.label],
                        "Thumb and other fingers relaxed; palm faces camera.",
                        "Hold steady; SPACE saves one observation. Q quits.",
                    ]

                if feedback:
                    lines.append(feedback)
                    feedback = None

                preview = draw_l2_instruction_panel(
                    frame,
                    cv2,
                    active_label,
                    lines,
                )
                cv2.imshow("L2 Index Collection", preview)
                window_created = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

                if hand_check_index < len(PHYSICAL_HANDS):
                    requested_hand = PHYSICAL_HANDS[hand_check_index]
                    if key == ord(requested_hand[0].lower()):
                        detected_hand = physical_handedness(result)
                        if detected_hand == requested_hand:
                            hand_check_index += 1
                            feedback = f"Confirmed physical {requested_hand}."
                        else:
                            feedback = (
                                f"Not confirmed: detection maps to "
                                f"{detected_hand or 'unavailable'}, not {requested_hand}."
                            )
                elif key == ord(" "):
                    record, feedback = collector.capture(result, width, height)
                    if record is not None:
                        from gesture.l2_analysis import measure_l2_record_all_spaces

                        paired = measure_l2_record_all_spaces(record)
                        print(
                            json.dumps(
                                {
                                    "sample_id": record.sample_id,
                                    "trial_id": record.trial_id,
                                    "measurements": [
                                        asdict(measurement)
                                        for measurement in paired
                                    ],
                                },
                                separators=(",", ":"),
                            ),
                            flush=True,
                        )
                        feedback = "Saved; paired measurements printed."
                    if collector.complete:
                        print(
                            f"L2 collection complete: {collector.progress} trials saved "
                            f"to {args.l2_output}",
                            flush=True,
                        )
                        break

                frame_index += 1

        if not collector.complete:
            print(
                f"L2 collection stopped: {collector.progress}/{len(collector.trials)} "
                f"trials saved to {args.l2_output}",
                flush=True,
            )
        return 0
    except cv2.error as error:
        raise RuntimeError(f"OpenCV L2 capture or display failed: {error}") from error
    finally:
        camera.release()
        if window_created:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
