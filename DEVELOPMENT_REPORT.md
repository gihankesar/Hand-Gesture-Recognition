# Hybrid intelligence development record

## A · Audit and baseline

Started from the verified remote main tip `7d6c2ee876ca8e25cfd80de78f6c7c163956759e` on `experimental/hybrid-intelligence`. The prepared checkout was older (`254eaa5`). The working tree was clean. No work on main.

Before editing, `python -m unittest discover -s tests -v` passed **34 tests** in 0.880 s on Linux x86-64, Python 3.12.14, NumPy 2.5.5, MediaPipe 1.2.3 and OpenCV contrib 5.1.0.95. Includes real no-hand video replay. The cloud machine has no /dev/video device or Windows SAPI. The environment supplied the task's Linux shared libraries. CustomTkinter and scikit-learn were installed in the external virtual environment after baseline testing.

- `hand_detector.py` is the camera/replay CLI. It defaults to 2D rules. It also has v2 collection, monitor and benchmark modes. `gui_v1_4.py` is the existing desktop entry point with a recognition thread, a speech process and a fresh Windows pyttsx3 subprocess per phrase. Imports under its main guard limit component reuse.
- `gesture/session.py` calls the adaptive classifier only after the Open Palm rule succeeds. Four Fingers has no entry in the five-phrase confirmation vocabulary. A two-class result alone cannot safely identify the other poses.
- `geometry_lab_v2_1.py` measures deviation from a reference, with target compliance determined from Image3D for both views. `evaluate_geometry.py` fits within-recording curves. The original evaluator lacks direct tests. Threshold fitting is duplicated in `evaluate_gestures.py` and `gesture/adaptive.py`.
- The v2 CSV contains 180 rows for 60 paired captures, two labels and six rotation × distance conditions. Ten 2D rows are invalid. Neither participant/session IDs nor raw points are available. The guided CSV contains 866 paired frames, all marked Right. The separate phase benchmark required for temporal replay in `evaluate_probability.py` and `evaluate_reliability.py` is absent.
- Reproduced the original evaluation with `python evaluate_gestures.py datasets/gesture_v2_20261209_155757_864396.csv`. At zero margin, continuous fixed/adaptive got 49/55 correct on Image3D and 48/47 on World3D, each out of 60. The test holds out one condition at a time. This is a two-label feature experiment without the live rule gate.
- Reproduced both passes of `evaluate_geometry.py` including `--target-only`. At 90° sideways, mean local RMS was 2.9703 Image3D and 0.4033 World3D (121 pairs). At 45° sideways only 76 of 122 pairs met the guide. Treat the frames as repeated measurements in one recording. No participant-independent inference.

Decision: preserve stable entry points. Compare fixed representations before choosing fusion. Keep the experimental GUI usable without any training file. Collect independent poses with group IDs before drawing conclusions about deployment.

## B · Statistical modelling

Added paired finite-value filtering, undefined-result handling and batch gradient descent. On the 365 stationary/sideways World3D frames the fitted local line is approximately 0.03085 + 0.004204 × relative tilt. Descent agrees with least squares within 1e-10 absolute tolerance. The linear/quadratic in-sample R² values are 0.942/0.973 World3D and 0.965/0.988 Image3D. Three pose regions dominate the fit. Do not extrapolate these curves or treat them as classifier weights. The original summary CSV and two-class console results matched after refactoring. Five new statistics tests passed.

## C · Paired geometry

`evaluate_selection.py` joins by condition, elapsed time and hand. Mean local RMS in palm widths across 866 paired frames was 0.66753 Image3D, 0.17516 World3D and 0.30885 switching at 45° of absolute Image3D basis tilt. For 818 on-target pairs the means were 0.62677, 0.16737 and 0.25245. The switch is an illustrative hypothesis. The new rule default prefers World3D and can fall back to a usable image view. Learned feature vectors require their specified inputs. Four paired-view tests passed.

## D · Collection

Added a private, versioned JSON Lines guide, shared CPU camera adapter and [recording protocol](docs/COLLECTION.md). Includes resume, undo, progress, separate geometry validity, duplicate detection and atomic replacement. All 47 tests passed including failed-write recovery. No webcam is present. No new human training examples were collected.

## E · Grouped learning and comparison

Added optional CPU estimators and a grouped evaluation CLI. The legacy comparison uses the six original rotation × distance holdouts, 50 train / 10 held out in each, 60 paired examples total. Compared 4 learners × 5 representation strategies × 2 feature families plus the original adaptive and orientation-conditioned Gaussian methods. No raw points are present for local-coordinate learning. Repeated both with 0 and 0.2 rejection margins. The two-class models cannot be exported for live communication. All 55 tests passed including synthetic end-to-end evaluation and model reload.

Selected development results at margin 0, sorted by method family. P, R and F1 are macro averages over known labels. Abstentions count against accuracy. Latency is a single cloud run on precomputed views including vote calculation, excluding the detector, training and drawing. Adaptive profile caching makes its median and tail quite different.

| Method | Correct / 60 | Rejects | P | R | F1 | Median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive Image3D thumb | 55 | 0 | .917 | .917 | .917 | .030 / 2.199 |
| Gaussian Image3D thumb | 48 | 0 | .805 | .800 | .799 | .054 / .080 |
| Logistic World3D geometry | 48 | 0 | .805 | .800 | .799 | .162 / .267 |
| 5-NN paired geometry | 53 | 0 | .887 | .883 | .883 | .440 / .601 |
| RBF SVM paired geometry | 54 | 0 | .902 | .900 | .900 | .237 / .409 |
| Forest World3D geometry | 55 | 1 | .939 | .917 | .925 | 3.352 / 3.726 |
| Forest weighted decisions | 55 | 0 | .921 | .917 | .916 | 7.555 / 17.413 |

For the single World3D forest, rows Four Fingers/Open Palm and columns Four Fingers/Open Palm/Unknown were [29, 0, 1] and [4, 26, 0]. Changing the margin to 0.2 gave 43 correct, 4 wrong and 13 rejected. Adaptive went from 55 correct and 5 wrong to 45 correct, 2 wrong and 13 rejected. Thresholds are method-specific heuristics. There are no true unknowns here, so unknown recall and false accepts are undefined. Comparing many settings on one small dataset introduces selection bias. No new winner or gain in accessible communication has been established.

## F–G · Decision policy and communication

The tentative World3D default from C changed after testing rules on actual v2 features. At the default thresholds, World3D rules accepted **10/30** Open Palm captures and mislabeled **4/30** Four Fingers captures as Open Palm. Image3D rules accepted **30/30** of each. With a fold-trained Image3D thumb check at margin 0.2, Image3D rules accepted **24/30** open palms and **0/30** Four Fingers. World3D plus the same check accepted 6/30 and 0/30. The narrow negative control cannot establish safety on other unknown poses. These findings motivated Image3D plus the bundled palm check as the experimental default. No threshold was validated on independent participants.

The thumb classifier can veto Open Palm only. A separately trained five-label model requires agreement with the rules. Weak votes, conflicts and missing model inputs abstain. Missing bundled training CSV gives a visible rules-only fallback. An explicitly requested incompatible model fails at startup so the operator can choose rules deliberately. Known decisions require three matching observations and the existing hold and release gate. No messages are assigned to Unknown or Four Fingers. Use `phrases.example.json` as a template for custom communication shortcuts. These are static poses, with no established sign-language mapping claimed.

The 63-test suite passed. Experimental replay was also exercised on a temporary 640 × 480, 25 FPS MJPEG sequence. It reused the cloud setup's hands.jpg test photo and blank frames for software and timing checks only. 15 blank, 70 left-half photo, 25 both, 20 blank, 70 left-half photo. On the three-vCPU Xeon Platinum 8573C environment it processed 200 frames at 53.7 decoded FPS including startup. Median/p95 detector times were 14.48/17.69 ms and engine times were 0.75/0.84 ms. Two events occurred at 1.20 s and 5.80 s. Only 24 of 25 two-hand frames returned two detections. Repeated imagery, decoder speed and console output do not measure real camera throughput or user accuracy. No fixture was added to training.

## H · Desktop interface

Added `gui_hybrid.py` with Tk and Pillow. The existing `gui_v1_4.py` and `hand_detector.py` entry points remain unchanged. Tk owns the UI and transcript. Capture and speech have independent workers. Replay uses the same decision path. The preview preserves aspect ratio and drops superseded images while retaining confirmed events. A pause invalidates queued and in-flight previews, stops speech and interrupts holds while retaining the latch. Stop releases the camera. The diagnostics switch exposes processing FPS, geometry, tilt, detector and engine times, decision reason and an uncalibrated score where available.

Ran 65 tests including two real Tk control tests on Xvfb with mock input. Tested long captions, pause/resume, stop, undo/clear, camera failure and restart controls. Inspected the layout at 820 × 600, 1000 × 690 and 1080 × 760. Added a scalable font fallback after a bitmap font rendered too small. The test harness explicitly collects destroyed Tcl roots on the main thread after an initial thread-affinity failure between test cases. The two GUI tests subsequently passed three consecutive runs and the complete suite. No Windows webcam or actual speech playback was exercised.
