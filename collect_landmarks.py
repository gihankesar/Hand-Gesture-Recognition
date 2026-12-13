"""Guided, local-only raw landmark capture. No video or audio is saved."""

import argparse
from contextlib import closing
import os
from pathlib import Path
import sys

import cv2

from gesture.camera import frames
from gesture.records import Guide


def run(guide, camera):
    window = "Pose collection"
    ready = True
    absent = None
    message = "Space captures. S skips. U undoes. Q exits."
    try:
        with closing(frames(camera)) as stream:
            for frame in stream:
                hands = frame.hands
                if hands:
                    absent = None
                elif absent is None:
                    absent = frame.time_ms
                elif frame.time_ms - absent >= 350:
                    ready = True

                info = f"{len(hands)} hands"
                if len(hands) == 1:
                    v = hands[0].views()
                    info = v.handedness
                    for mode in ("image3d", "world3d"):
                        view = getattr(v, mode)
                        angle = (
                            f"{view.local.palm_orientation:.0f} deg"
                            if view.valid
                            else "invalid"
                        )
                        info += f"   {mode} {angle}"
                image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                canvas = cv2.copyMakeBorder(
                    image, 0, 130, 0, max(0, 700 - image.shape[1]), cv2.BORDER_CONSTANT
                )
                lines = (
                    guide.prompt(),
                    info,
                    message,
                    "Ready" if ready else "Lower hand to continue",
                )
                for i, text in enumerate(lines):
                    cv2.putText(
                        canvas,
                        text,
                        (12, image.shape[0] + 26 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (140, 245, 215) if i == 0 else (245, 245, 245),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.imshow(window, canvas)
                key = cv2.waitKey(1) & 255
                if (
                    key in (27, ord("q"))
                    or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
                if key == ord("s") and guide.condition:
                    guide.skip(image.shape[1], image.shape[0])
                    message = "Skipped without landmarks. U undoes."
                if key == ord("u"):
                    guide.undo()
                    message = "Undo applied. Space captures. Q exits."
                if key == 32 and ready and guide.condition:
                    if len(hands) != 1:
                        message = "Show exactly one hand."
                    else:
                        valid = guide.capture(hands)
                        ready = False
                        message = (
                            "Pair saved. U undoes. Q exits."
                            if valid
                            else "Invalid attempt saved. Repeat this prompt."
                        )
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("participant")
    parser.add_argument("session")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--lighting")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        parser.error("Collection requires a display")
    path = Path("private") / f"{args.participant}.{args.session}.jsonl"
    try:
        guide = Guide(
            path,
            args.participant,
            args.session,
            args.repeats,
            resume=args.resume,
            lighting=args.lighting,
            camera=str(args.camera),
        )
        print(f"Saving {path}. To continue this session rerun with --resume.")
        run(guide, args.camera)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
