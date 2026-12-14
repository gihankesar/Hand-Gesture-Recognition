# Hybrid intelligence development record

> Historical results at `2112d85`. For current behaviour, setup, benchmarks and outstanding validation, use the [release candidate report](RELEASE_CANDIDATE_REPORT.md).

**Start with [the Windows commands](#reproduce-from-windows-powershell) or [the diagrams and maths](docs/HYBRID.md).** The branch adds a separate camera application, private data collection and grouped CPU comparisons. The experimental GUI defaults to Image3D rules with a check on Open Palm. The existing applications are still available. All 69 tests passed on Linux. Windows camera and speech checks and independent five-pose data remain open.

## A · Audit and baseline

Started from the verified remote main tip `7d6c2ee876ca8e25cfd80de78f6c7c163956759e` on `experimental/hybrid-intelligence`. The prepared checkout was older (`254eaa5`). The working tree was clean. No work on main.

Before editing, `python -m unittest discover -s tests -v` passed **34 tests** in 0.880 s on Linux x86-64, Python 3.12.14, NumPy 2.5.5, MediaPipe 1.2.3 and OpenCV contrib 5.1.0.95. Includes real no-hand video replay. The cloud machine has no /dev/video device or Windows SAPI. The environment supplied the task's Linux shared libraries. CustomTkinter and scikit-learn were installed in the external virtual environment after baseline testing.

- `hand_detector.py` is the camera/replay CLI. It defaults to 2D rules. It also has v2 collection, monitor and benchmark modes. `gui_v1_4.py` is the existing desktop entry point with a recognition thread, a speech process and a fresh Windows pyttsx3 subprocess per phrase. Imports under its main guard limit component reuse.
- `gesture/session.py` calls the adaptive classifier only after the Open Palm rule succeeds. Four Fingers has no entry in the five-phrase confirmation vocabulary. A two-class result alone cannot safely identify the other poses.
- `geometry_lab_v2_1.py` measures deviation from a reference, with target compliance determined from Image3D for both views. `evaluate_geometry.py` fits within-recording curves. The original evaluator lacks direct tests. Threshold fitting is duplicated in `evaluate_gestures.py` and `gesture/adaptive.py`.
- The v2 CSV contains 180 rows for 60 paired captures, two labels and six rotation × distance conditions. Ten 2D rows are invalid. Neither participant/session IDs nor raw points are available. The guided CSV contains 866 paired frames, all marked Right. The separate phase benchmark required for temporal replay in `evaluate_probability.py` and `evaluate_reliability.py` is absent.
- Reproduced the original evaluation with `python evaluate_gestures.py datasets/gesture_v2_20261209_155757_864396.csv`. At zero margin, fixed and adaptive continuous scores got 49 and 55 correct on Image3D, respectively, versus 48 and 47 on World3D, each out of 60. The test holds out one condition at a time. This is a two-label feature experiment without the live rule gate.
- Reproduced both passes of `evaluate_geometry.py` including `--target-only`. At 90° sideways, mean local RMS was 2.9703 Image3D and 0.4033 World3D (121 pairs). At 45° sideways only 76 of 122 pairs met the guide. Treat the frames as repeated measurements in one recording. No participant-independent inference.

We chose to preserve stable entry points. Compare fixed representations before choosing fusion. Keep the experimental GUI usable without any training file. Collect independent poses with group IDs before drawing conclusions about deployment.

## B · Statistical modelling

Added paired finite-value filtering, undefined-result handling and batch gradient descent. On the 365 stationary/sideways World3D frames the fitted local line is approximately 0.03085 + 0.004204 × relative tilt. Descent agrees with least squares within 1e-10 absolute tolerance. The linear/quadratic in-sample R² values are 0.942/0.973 World3D and 0.965/0.988 Image3D. Three pose regions dominate the fit. Do not extrapolate these curves or treat them as classifier weights. The original summary CSV and two-class console results matched after refactoring. Five new statistics tests passed.

## C · Paired geometry

`evaluate_selection.py` joins by condition, elapsed time and hand. Mean local RMS in palm widths across 866 paired frames was 0.66753 Image3D, 0.17516 World3D and 0.30885 switching at 45° of absolute Image3D basis tilt. For 818 on-target pairs the means were 0.62677, 0.16737 and 0.25245. The switch is an illustrative hypothesis. This initially suggested using World3D for rules. The subsequent classification check in F–G changed that choice. Learned feature vectors require their specified inputs. Four paired-view tests passed.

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

## I · Verification and comparison

**69 tests passed**, up from 34 at baseline. The full run used Xvfb and the experimental dependencies. The additions cover statistics (5), views (4), data and guided controls (6), splitting and models (10), engine (4), workers and replay (4) and desktop controls (2). No baseline tests were removed. Headless discovery skips the two Tk tests if there is no display. The optional learning tests require the experimental dependencies. `pip check` found no broken requirements. Ruff checks passed on all changed Python files.

Verified the original full and target-only geometry summary CSVs and the original two-label gesture console results again after implementation. Both sets of 42 comparison results reproduced across a second run, ignoring latency. The sample counts and error rates above come only from the repository data. Synthetic fixtures check software behaviour only.

| Area | Baseline at `7d6c2ee` | Experimental branch |
|---|---|---|
| Communicator | CLI and v1.4 GUI, basic rules or two-label refinement | Separate GUI and replay with confirmation, vetoes, diagnostics and pause |
| Geometry | Separate measurement and local-coordinate experiments | Paired views, validation, explicit fallback and feature vectors |
| Data | Two gestures in a measurements-only CSV | Guided raw paired attempts, pseudonyms, grouping, skips, resume and undo |
| Modelling | Exploratory curve fits and binary scripts | Tested statistics and grouped comparison with optional versioned refit |
| Evidence | Recorded stability and two-label captures | Reproduced baseline plus selector, classifier, rejection and veto comparisons |
| Human evaluation | No participant-independent benchmark in the supplied files | Still outstanding. No improvement in five-pose real-world accuracy claimed. |

## Reproduce from Windows PowerShell

Use a fresh clone for a separate test installation. Commands below use Python 3.12. The experimental manifest includes the original dependencies. The original manifest alone suffices for the default GUI without model loading. Tk should be enabled in the Windows Python installer. Linux needs a working Tk build and OpenCV/MediaPipe native libraries.

```powershell
git clone --branch experimental/hybrid-intelligence https://github.com/gihankesar/Hand-Gesture-Recognition.git
cd Hand-Gesture-Recognition
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-experimental.txt
python -m pip check
python -m unittest discover -s tests -v
python gui_hybrid.py --developer --camera 0
```

On Linux use `python3.12 -m venv .venv`, `source .venv/bin/activate` and the same Python commands. Use `xvfb-run -a python -m unittest discover -s tests -v` for the full suite on a virtual display. The optional GUI uses standard Tk and Pillow for native keyboard controls and direct image updates. The existing GUI still uses CustomTkinter.

Do not run collection inside a shared or synchronized directory.

```powershell
$geometry = "benchmarks/geometry_guided_20261212_234440_418100.csv"
$legacy = "datasets/gesture_v2_20261209_155757_864396.csv"
python evaluate_geometry.py $geometry --output private/all
python evaluate_geometry.py $geometry --target-only --output private/target
python evaluate_selection.py $geometry
python evaluate_gestures.py $legacy
python evaluate_hybrid.py $legacy --legacy --margin 0 --report private/legacy0.json
python evaluate_hybrid.py $legacy --legacy --margin 0.2 --report private/legacy2.json
```

Running the two new comparisons produces detailed JSON with settings, exclusions, matrices, fold counts, per-class metrics, latency and the Open Palm check. Use the data paths before variable-length option lists. Keep private reports local. The margin is a rejection threshold. The default seed is 42, C is 1, K is 5 and the forest has 100 trees. The original adaptive reference uses 20 neighbours, independent of KNN's `--neighbors`. Use `--help` to see alternatives.

## Exact experiments to perform next

1. **Check basic operation first.** On the target Windows 11 laptop, use `python gui_hybrid.py --developer --camera 0`. Select another camera before Start if needed. Leave speech off. Show each of the five poses five times, holding for 1.5 seconds and removing the hand for 1 second between attempts. Record intended pose, output, misses, wrong phrases and time to first confirmation. Repeat with `--rules-only`, then `--rules-only --geometry world3d`. Use a counterbalanced order across visits to reduce practice effects. Try two hands, fast transitions, pause halfway through a hold and resume. Verify no duplicate phrase until release.
2. **Test negative controls.** For one minute each, rest with no hand, use normal conversational movements and show unsupported poses. Count unintended confirmations per minute, then repeat a 30-attempt Open Palm/Four Fingers challenge with equal numbers, shuffled. Treat Four Fingers as an unsupported pose in this GUI. Record false palm messages separately. If a trial is uncomfortable, skip and record the reason privately.
3. **Check performance and speech.** After a 30-second warm-up, note recognition FPS, detector and engine times every 5 seconds for 2 minutes at 640 × 480. Record power mode and other running programs. Check the 20 FPS engineering goal on the i7-8565U. Repeat with speech on, alternating 10 confirmations and testing mute, undo, clear, pause and close, including while speaking. Test disconnected or denied camera access. Confirm text remains available if audio fails. This is an experimental communication aid. Keep another communication method available.
4. **Collect labelled development data.** Follow [the exact collection protocol and schema](docs/COLLECTION.md). The initial target is three people × two sessions × 108 complete pairs, with explicit skips if needed. Use S to skip and U to undo. Reserve additional people and sessions for later evaluation. Keep true Unknown examples diverse, including poses unseen during threshold selection.
5. **Compare feature families.** Once the listed files exist, run the commands below. The first comparison tests three representations of shape with a single logistic learner. Omitting `--algorithms`, `--modes` and `--features` runs all four learners, five strategies and three raw feature families. Check exclusions, false accepts, rejected known poses and per-participant counts. Only export a single chosen configuration. The example demonstrates the procedure and makes no claim that it is best.

```powershell
$files = @("private/P01.S01.jsonl","private/P01.S02.jsonl","private/P02.S01.jsonl","private/P02.S02.jsonl","private/P03.S01.jsonl","private/P03.S02.jsonl")
python evaluate_hybrid.py @files --algorithms logistic --modes world3d paired --features geometry local hybrid --report private/shape.json
python evaluate_hybrid.py @files --report private/all-models.json
python evaluate_hybrid.py @files --algorithms logistic --modes world3d --features geometry --margin 0.2 --rule-geometry image3d --save-model private/trial.joblib --report private/trial.json
python gui_hybrid.py --model private/trial.joblib --geometry image3d --developer --phrases phrases.example.json
```

6. **Lock the model and test new participants.** Do not put held-back files in `@files`. Repeat steps 1–3 on new participants without changing the margin or refitting. Keep the rule geometry identical to `--rule-geometry`. Compare per-person confirmation rates and unintended output, including abstentions. The learner geometry is stored in the file and may differ from the rule geometry. Only load trusted files you created. joblib deserialization can execute code and a version header does not authenticate a file. Export refuses to overwrite an existing model.
7. **Optional replay.** With consent and secure local storage, provide a constant-rate clip and run `python replay_hybrid.py private/trial.avi --model private/trial.joblib > private/trace.jsonl`. Compare events against a separately recorded timeline. Replay does not speak. Compare the frame count to the original duration × FPS, as decoder failures can look like end of file. To reproduce the older phase experiments, run `python hand_detector.py --adaptive $legacy --benchmark` and then pass the resulting `benchmarks/benchmark_comparison_*.csv` file by exact name as the second argument after `$legacy` to `evaluate_probability.py` and `evaluate_reliability.py`. The guided geometry file cannot replace a phase recording.

## Review order and file map

1. [Engineering guide and diagrams](docs/HYBRID.md), then `gesture/views.py`, `gesture/decisions.py` and `gesture/engine.py`. Check the difference between a proposed label and an output event.
2. `gesture/config.py`, `gesture/communication.py`, `gesture/workers.py`, `gesture/camera.py`, `gui_hybrid.py`, `replay_hybrid.py` and `phrases.example.json`. Verify defaults, cancellation and Windows audio. The CLI and GUI share the fresh-process speech backend in `gesture/interface.py`.
3. `docs/COLLECTION.md`, `collect_landmarks.py`, `gesture/records.py` and `gesture/samples.py`. Check privacy, exclusions and grouping before collecting data.
4. `gesture/statistics.py`, `evaluate_geometry.py`, `evaluate_selection.py`, `evaluate_gestures.py` and `gesture/adaptive.py`. Inspect finite pairs, shared threshold fitting and the evidence behind the default.
5. `gesture/learning.py` and `evaluate_hybrid.py`. Compare the JSON outputs. Review `requirements-experimental.txt` and `.gitignore`. See `README.md` for the short launch guide.
6. `tests/fixtures_hybrid.py` and the new statistics, views, records, learning, engine, workers and GUI test modules. Run the original tests alongside them.

## Unresolved work

- There is no genuine five-pose raw dataset or participant-independent result. No trained five-pose artifact, calibrated confidence, local-feature accuracy or general unknown rejection rate is supplied. No neural network or dynamic gesture model was justified by the available data.
- Missing detections can rearm the latch. Handedness may be unstable or reversed by camera mirroring. Geometrically plausible tracking errors may still pass. Sustained uncertainty should prompt repositioning, never an automatic phrase.
- The raw comparison excludes incomplete pairs, so report collection yield alongside accuracy. The old recordings have no session IDs. The supplied data cannot establish clinical usefulness, linguistic correctness or comfort for intended users.
- Live camera reliability, Windows SAPI playback, accessibility under Windows display scaling, long sessions and laptop FPS remain to be verified. The original phase benchmark was unavailable. Offline test coverage and cloud timings cannot replace these checks.
