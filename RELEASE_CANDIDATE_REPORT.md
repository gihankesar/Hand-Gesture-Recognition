# Gesture Communicator and Gesture Studio · release candidate

**Review status** — [Draft PR #1](https://github.com/gihankesar/Hand-Gesture-Recognition/pull/1) on `experimental/hybrid-intelligence`. The original applications retain their behaviour. The Windows owner reported successful startup, quicker Pinch recognition and difficulty changing directly between gestures. Those observations motivated this work. All controlled runs below used Linux. Validation on the intended Windows laptop remains open.

## 1. Completed functionality

**Gesture Communicator** is the default experimental application. It offers a clean camera preview, large live subtitles, guidance during a hold, history, undo, clear, local text export, Start/Pause/Resume/Stop, camera selection, optional speech, volume, light and dark themes and keyboard controls. Practice provides pose descriptions and feedback without adding messages or speech. Settings offer 20 phrase choices plus custom text across five recognized poses. The five are Open Palm, Fist, Point, V Sign and Pinch. This is a shortcut system with no sign-language translation claim.

**Gesture Studio** is a separate local workspace.

| Tab | What to try |
|---|---|
| Live | Toggle the 21-point skeleton and indices. Compare Image3D and World3D in local or camera coordinates. Inspect XYZ axes, palm normals, tilt, quality, side, angles, distances, rule and model decisions, scores, margins, rejection reasons, disagreements, recent labels and confirmation. |
| Performance | Watch FPS, stage summaries, rolling traces, queue sizes, replaced previews, CPU and memory readings when available. Record displayed samples and export a local CSV. |
| Calibration | Stop the camera. Adjust geometry, tilt switch, thresholds, confirmation, release and gap. Apply or save a JSON profile. Load and review, or Reset and Apply. Use `--profile` to reuse it in Communicator. |
| Dataset | Resume an anonymous session, follow a static or movement prompt, capture, skip, undo, inspect class counts and missing conditions or explicitly export a private copy. |
| Models | Choose features, representation, learner, seed and hyperparameters. Run grouped validation, compare metrics and matrices, refit a static model or inspect and switch trusted versions. Motion evaluation stays offline. |

See the [collection protocol](docs/COLLECTION.md). No automatic upload, new accounts, microphone or service is involved. No new participant records, model binaries or recordings are included.

## 2. Architecture and decisions

Both windows share `Window`, `CameraWorker`, `Engine`, `Output` and the same decision and model interfaces. An OS lease coordinates live camera ownership. Only Studio requests diagnostic traces and draws joint overlays. The customer path skips unnecessary World3D measurements. File work and training are separated from Tk. Training and plotting run in a cancellable child process. Voice uses an ordered bounded queue and a separate local process. The latest preview may replace an earlier preview while confirmed messages remain ordered. Before pause or stop, already confirmed text is retained silently.

The original global latch blocked every new pose until absence. `ContinuousConfirmation` remembers only the last confirmed pose. A different label can now confirm after its own fresh hold. Ambiguity, multiple hands, invalid geometry, pauses and gaps interrupt pending evidence. After three consistent observations the default dwell is 450 ms. A repeat requires 350 ms of observed absence. A gap over 250 ms contributes no hold or release time.

Image3D rules plus the bundled palm veto remain the default. An optional compatible model must agree with the rules. Missing or unusable model files fall back to rules in the GUI with a warning. Missing explicitly selected models fail replay. Scores are uncalibrated. The [architecture and learning guide](docs/RELEASE_ARCHITECTURE.md) includes diagrams, equations, file review order, dependencies and migration steps.

## 3. Before and after

[Machine-readable aggregate results](docs/results/release.json) · [Legacy model comparison plot](docs/results/legacy-comparison.png)

### Direct transitions

The deterministic suite has 24 scripted streams and 51 target segments at 50, 25 and 12.5 observations/s. It covers direct changes, returns, uncertain frames, same-pose repeats, brief intermediate poses, oscillation, short holds and weak scores. Measured delays start at the first frame of a target and include only matched events. These streams informed the chosen settings. They cannot establish user accuracy.

| Strategy | Dwell setting | Missed | Unintended | Extra/min | Median / p95 delay, ms |
|---|---:|---:|---:|---:|---:|
| Original global latch | 500 | 25 | 0 | 0 | 600 / 720 |
| Original global latch | 450 | 24 | 0 | 0 | 560 / 640 |
| Continuous | 500 | 3 | 0 | 0 | 600 / 720 |
| **Continuous** | **450** | **0** | **0** | **0** | **560 / 640** |
| Window vote | 450 | 3 | 0 | 0 | 600 / 720 |
| Confidence-weighted EMA | 450 | 0 | 0 | 0 | 640 / 650 |
| Adaptive dwell | 450 base | 0 | 2 | 1.89 | 440 / 600 |
| Accumulated evidence | 450 target | 0 | 0 | 0 | 560 / 720 |

The fixed continuous gate matched every scripted target with lower p95 delay than the other zero-error alternatives. Adaptive dwell was quicker but allowed two unintended messages. A user may prefer longer holds. No calibrated movement or transition corpus was available for an HMM or neural sequence model.

### Identical video replay

Linux x86-64, Xeon Platinum 8573C, Python 3.12.14, OpenCV 5.1.0, MediaPipe 1.2.3, NumPy 2.5.5, CPU inference, single-thread BLAS settings. Three fresh launches per version of `replay_hybrid.py`. The same 640 × 480, 25 Hz MJPEG file contains 200 frames in five runs of 15 blank, 70 single-hand photo, 25 two-hand photo, 20 blank and 70 single-hand photo. The image is a reused setup fixture. Its video SHA-256 was `9a3973209592a775b8b9a433595b163854d0c1becd432eff1aea0b55d11a00bd`. The fixture stays local. Compare versions with your own identical constant-rate recording.

| Metric | Prior experimental `2112d85` | Optimized `310ab09` |
|---|---:|---:|
| Decoded FPS, including detector startup | 53.8, 55.7, 53.6 | 54.6, 55.9, 56.9 |
| Detector median / p95, ms | 14.42 / 17.42 | 14.43 / 17.31 |
| Engine median / p95, ms | 0.73 / 0.94 | 0.45 / 0.59 |
| Confirmations in media time, ms | 1200, 5800 | 1160, 5760 |

The detector and engine timing entries are medians of three run summaries. Median engine time fell about 38%. MediaPipe still dominates. These small throughput differences vary by run. The 40 ms earlier events reflect a shorter dwell observed on a 25 Hz grid.

### Full release pipeline

Three separate serial `benchmark_release.py` runs drew every frame with Tk on Xvfb, including resizing, text and event-loop work at 1024 × 700. Processing throughput was 42.4, 48.5 and 45.6 FPS. Median configuration time was 1.63 ms, window ready 276 ms from the timed imports and first processed frame a further 610 ms. Median process RSS was 56.3 MiB at window creation, 152.6 after first frame, 165.5 midway and 166.0 at the end. A 200-frame run cannot establish long-term memory stability.

| Stage, milliseconds | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|
| OpenCV file read and decode | 0.821 | 0.744 | 0.955 | 1.890 |
| MediaPipe detector | 14.106 | 14.227 | 18.483 | 25.964 |
| Geometry | 0.307 | 0.384 | 0.561 | 0.700 |
| Classifier including applicable palm check | 0.068 | 0.053 | 0.086 | 0.190 |
| Temporal and remaining engine work | 0.005 | 0.004 | 0.009 | 0.012 |
| Tk render and event processing | 3.677 | 3.309 | 5.140 | 6.542 |

Each column uses the median of that statistic over the three runs. Missing hands contribute zero to unused stages. Live Studio measures camera read time separately. A file read does not measure hardware acquisition. No result establishes the 20 FPS goal on an i7-8565U.

In one additional unpaced replay per product, the real camera worker consumed the same file through a test adapter. Communicator processed 200 frames, replaced 66 pending previews, painted 134 and delivered both messages. Studio on Performance processed 200, replaced 78, painted 122 and delivered both. End of input simulated a camera interruption. This stresses the one-slot preview without measuring camera-driver drops.

**Optional model cost** — A tiny 1,765-byte five-label logistic software fixture took 0.44 ms median to reload and 0.26 ms to predict over 50 warm trials. Importing the learner stack took 1.05 s once. The normal startup path avoids it. These timings are size-specific. Synthetic labels were used only to exercise software.

**Speech** — Twenty requests using the five default phrases, submitted individually to the voice thread with Linux eSpeak NG 1.52.0 configured to synthesize to WAV. Median / p95 queue wait was 0.070 / 0.168 ms, dispatch 0.254 / 0.351 ms and observed child completion 25.38 / 25.48 ms. The worker polls at about 25 ms. Median generated audio duration was 871 ms. The test did not play audio or measure Windows speaker latency.

### Exploratory two-label comparison

The bundled CSV has 60 paired captures. Six rotation × distance holdouts each used 50 training and 10 validation captures. The run compared five algorithms in six modes with geometry features, seed 42, rejection margin 0.2, C 1, K 5 and 50 trees. No participant-independent estimate or general Unknown false acceptance rate is possible here.

| Geometry model | Correct of 60 | Macro F1 | Rejected known |
|---|---:|---:|---:|
| Logistic, paired | 48 | 0.841 | 6 |
| KNN, paired | 45 | 0.832 | 12 |
| RBF SVM, paired | 47 | 0.862 | 11 |
| Forest, weighted | 48 | 0.865 | 9 |
| Gradient boosting, Image3D | 52 | 0.867 | 0 |
| Gradient boosting, orientation routing | 50 | 0.840 | 1 |

Image3D boosting correctly classified 20/20 at 0°, 15/20 at 45° and 17/20 at 90°. Near and far results were 27/30 and 25/30. It incorrectly accepted four Four Fingers examples as Open Palm. Image3D rules alone accepted all 30 examples of each class as Open Palm. The default fold-fitted palm veto retained 24/30 true palms and accepted 0/30 Four Fingers. This narrow check favours fewer accidental messages at a cost of six rejected palms. No two-label estimator is promoted to a five-gesture model. There is no human accuracy result for dynamic gestures.

## 4. Test results and reproduction

The unchanged starting branch passed **69 tests** in 2.407 s. The complete release suite passed **91 tests** in 6.486 s on Linux with Xvfb, then passed again in 6.532 s. A final replay reproduced all 200 JSON event rows byte for byte. A separate rerun reproduced all 32 legacy comparison results apart from timing measurements. This includes real CPU detector replay, synthetic geometry and motion fixtures, practice isolation, both Tk products, camera exclusivity and failure, direct transitions, committed text at pause/stop, grouped splits, model serialization, private session recovery, metrics, analysis cancellation and PNG generation. Ruff check and format checks passed on the changed Python files. `pip check` found no conflicts. The installation verifier initialized the detector. All seven architecture diagrams parsed with Mermaid.

After installation, run from the repository root. The replay lines require your own private, consented video.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe evaluate_transitions.py --output private\transitions.json
.\.venv\Scripts\python.exe evaluate_transitions.py --hold-ms 500 --output private\transitions-500.json
.\.venv\Scripts\python.exe evaluate_hybrid.py datasets\gesture_v2_20261209_155757_864396.csv --legacy --algorithms logistic knn svm forest boost --modes image3d world3d paired consensus weighted orientation --features geometry --trees 50 --plot private\comparison.png --report private\comparison.json
.\.venv\Scripts\python.exe replay_hybrid.py private\trial.avi
.\.venv\Scripts\python.exe benchmark_release.py private\trial.avi --report private\pipeline.json
```

On Linux, run `xvfb-run -a python -m unittest discover -s tests -v` with the experimental requirements. A real display or Xvfb is needed for GUI coverage. Use separate checkouts at the two documented commits and the same file for a before/after replay.

## 5. Windows 11 installation and launch

Install Git and 64-bit CPython 3.12 with Tk and the Python launcher. Use a fresh folder in PowerShell.

```powershell
git clone --single-branch --branch experimental/hybrid-intelligence https://github.com/gihankesar/Hand-Gesture-Recognition.git GestureRC
Set-Location .\GestureRC
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-experimental.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe verify_install.py
.\launch.cmd
```

The last command opens Communicator. Double-clicking `launch.cmd` also works. Close it or stop its camera before starting Studio. Choose one command at a time.

```powershell
.\launch.cmd --developer
.\launch.cmd --camera 1 --rules-only
.\launch.cmd --geometry auto --hold-ms 600 --release-ms 400
.\launch.cmd --phrases phrases.example.json
```

For a profile you saved in Studio, use `.\launch.cmd --profile private\profile.json`. A profile takes precedence over geometry and duration options. For a five-pose model you produced and trust, use `.\launch.cmd --model private\model.joblib`. Joblib can execute code. A version check cannot establish trust. Compatible files require the same schema, NumPy and scikit-learn versions, ordered estimator classes, expected feature width and supported vocabulary. Import in Studio requires explicit confirmation. Export to a new name to retain earlier versions.

**Optional Windows packaging** — Use a Windows build machine. The script verifies the environment first and bundles only the public task and palm CSV as project data. It keeps console stdin for speech and includes the local evaluation entry points.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-packaging.txt
.\build_windows.ps1
.\dist\GestureCommunicator\GestureCommunicator.exe
.\dist\GestureCommunicator\GestureCommunicator.exe --developer
```

Distribute the complete output directory only after testing it on a clean Windows machine. The Windows x64 CPython 3.12 wheel-resolution dry run succeeded from Linux with explicit Windows speech packages. Windows environment markers, packaging, SAPI and the resulting executable still need native validation. No executable was built or committed.

## 6. Known limitations and recovery

- Poor lighting, detection loss, edge-on palms and unsupported poses can cause misses or false messages. A dropout lasting the release period can rearm a repeated gesture. A transition held as long as a real pose can trigger a message. There is no persistent hand identity. Use Undo for a mistaken subtitle. Heard speech cannot be recalled.
- If the camera fails, stop other video apps, enable desktop camera access under Windows Privacy & security, select another index and retry. The original apps do not share the experimental camera lease. A blocked native read can exceed the shutdown grace period.
- Speech starts off. Mute, pause, undo and clear cancel audio. More than eight queued requests triggers a warning while text is retained. Tk stalls can grow the separate confirmation queue. Analysis can still compete for CPU or RAM on a small laptop.
- Settings are stored in `%LOCALAPPDATA%\GestureCommunicator\preferences.json` on Windows or `private/preferences.json` elsewhere. A malformed file is left untouched and defaults are used for that session. Move the bad file aside to recreate it. Check write access if saving fails. An explicit phrase file suppresses preference writes. Speech opt-in, model paths and transcript are never restored automatically.
- Private JSONL, exports and run reports are local plaintext. Protect their directory, avoid sync services and use one writer per session. A cancelled analysis can leave partial files. Start a new run. An interrupted record write uses a temporary sibling and preserves the prior completed file.
- Constant-rate replay can misrepresent variable-rate video. Check the frame count for early decoder termination. Studio benchmark rows sample displayed frames and are bounded at 18,000. Minimum window sizes are 820 × 600 and 1010 × 650. High-DPI Windows scaling still needs testing.

## 7. Work requiring real participants

Collect consenting, anonymous, repeated sessions across people, lighting, distance, dominant hand and orientation with genuine unsupported poses. Reserve untouched participants before selecting parameters. Measure missed and unintended messages per minute, time to confirmation and ease of correction in realistic conversations. Evaluate sweep segmentation, DTW cutoffs and false acceptance on held-out users before considering live use. The 20 phrase choices share five definitions. Additional gestures require recognition definitions, data and validation.

## 8. Work requiring Windows validation

On the i7-8565U, UHD 620, 8 GB laptop, record the Windows build, power mode, camera index, actual capture mode and scaling. Test both launch methods with no network. Check direct Open Palm → Fist → Point, same-pose hold, deliberate release, two hands, pause/resume, disconnect, reconnect and competing camera ownership. Verify five successive spoken phrases, volume, cancellation, no silent text loss and shutdown. Try high contrast, keyboard-only operation and 100/125/150% scaling.

Run at least three comparable sessions after warmup, including idle, rapid changes and a longer memory soak. Compare customer operation and Studio with recording enabled, then repeat with a validation job. Inspect FPS, p95 times, replaced previews, speech queue and RSS. The camera target is about 20 FPS or better at 640 × 480. Measure speaker onset independently of process completion. Validate the frozen build from a different directory without Python installed.

## 9. Recommended migration order into main

For a future approved integration, start with transition tests and the experimental gate, then camera scheduling and speech. Validate the shared engine before adopting Communicator. Introduce Studio, collection and optional model tooling in a separate review. Keep the original launch paths available for rollback. See the [selective migration guide](docs/RELEASE_ARCHITECTURE.md#selective-migration-plan).

## 10. Remaining work by priority

1. Validate message reliability, accessible feedback, sustained throughput and speech on the target laptop. Address any device-specific interruption or queue failures first.
2. Complete Windows packaging and clean-machine smoke tests, including camera and SAPI recovery.
3. Collect independent five-pose, Unknown and direct-transition recordings. Establish false acceptance, rejection and latency targets with users.
4. Revisit model routing, per-user calibration and motion templates only with sufficient evidence. Keep motion outside customer output until validated.

## 11. Commit references

| Commit | Review focus |
|---|---|
| `2112d85` | Prior experimental baseline |
| `4c13851` | Continuous communication and six temporal policies |
| `310ab09` | Geometry fast path, timing, queues and camera lease |
| `58328d9` | Shared window, Communicator, Studio, preferences, vocabulary and calibration |
| `07e8264` | Static and motion sessions, private capture and grouped DTW |
| `199e454` | Model lab, gradient boosting, orientation routing and report plots |
| `4e92253` | Silent delivery of already confirmed text at interruption and reusable profiles |
| `a415ce5` | Windows setup, verifier, launcher, build script and serial rendering benchmark |
