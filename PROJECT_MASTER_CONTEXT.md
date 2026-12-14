# Project Master Context — Hand Gesture Recognition

Living handoff document for continuing this project across ChatGPT conversations and development sessions.

Last verified from GitHub: 2026-12-14
Repository: https://github.com/gihankesar/Hand-Gesture-Recognition
Active development branch: experimental/hybrid-intelligence
Draft pull request: https://github.com/gihankesar/Hand-Gesture-Recognition/pull/1
Latest PR head observed while creating this document: 92753e88b7bc1117d5d88c7756009c88d0d22be7
Main base observed: 7d6c2ee876ca8e25cfd80de78f6c7c163956759e

This is a durable project handoff, not a substitute for checking the current repository. Always inspect the current branch, commit, working tree, PR and relevant source files before making changes. Update this document when important architecture, workflow, validation or roadmap decisions change.

---

## 1. Project identity and purpose

Project title: Computer Vision-Based Hand Gesture Recognition System for Accessible Communication.

The goal is an offline, camera-based communication application for people who can hear and understand spoken language but have difficulty communicating through speech. A gesture user presents a deliberate hand pose or supported movement to a camera. The application recognizes a supported custom gesture, confirms it over time, and displays the user's chosen phrase as a large subtitle. Optional local text-to-speech can speak the phrase. The communication partner can respond aloud; reverse speech recognition is not currently required.

The project is inspired by the social inclusion themes of A Silent Voice. It is also an academic engineering project and a portfolio/research foundation for future AI/ML work.

Scope and honesty:
- Current supported communication vocabulary is five custom static one-hand shortcuts: Open Palm, Fist, Point, V Sign and Pinch.
- This is not a complete sign-language translator and must never be advertised as one.
- A gesture label is not automatically a sentence or universal meaning. Users can customize phrase mappings.
- Unknown, ambiguous, invalid and unsupported inputs must be rejected safely rather than forced into a known class.
- Dynamic gestures, two-hand communication and personalized gesture learning are research directions; keep them disabled for customer communication until genuinely validated.
- The system should work locally without accounts, cloud inference, microphone capture or paid services.

## 2. Owner and collaboration workflow

The owner is a Computer Systems Engineering student building toward AI/ML engineering. The project is also a learning vehicle, but development can be delegated to an autonomous coding agent when available.

Important collaboration preferences:
- For conceptual engineering decisions, discuss the idea, assumptions, alternatives and trade-offs before implementation.
- The owner prefers to understand the core mental model before receiving final equations, diagrams or implementation details.
- Do not dump large code changes prematurely when the owner is actively collaborating on a design.
- For explicitly authorized autonomous agent missions, implementation may proceed without routine approval on the experimental branch.
- Preserve the stable main branch. Never merge the draft PR or modify main without explicit approval.
- Prefer complete ready-to-use files and exact terminal commands over instructions to manually edit indentation-sensitive code in Notepad.
- Test before committing. Make meaningful incremental commits and push milestones.
- Do not use git add . blindly: the local working tree has historically contained private/untracked benchmarks and analysis folders.
- Do not delete or overwrite local data, datasets or untracked analysis outputs without inspection and approval.
- Explain commands and expected results clearly. The owner uses Windows CMD/PowerShell and VS Code.

## 3. Development environment

Primary target laptop:
- Windows 11
- Intel Core i7-8565U
- Intel UHD 620 integrated graphics
- 8 GB RAM
- 1280 × 720 display
- Laptop webcam, typical capture tests at 640 × 480
- CPU-only inference is required; avoid assuming a dedicated GPU.

Known local working directory:
C:\Users\Windows\Desktop\HandDetection

Repository:
https://github.com/gihankesar/Hand-Gesture-Recognition.git

Primary Python environment:
- Experimental dependencies: requirements-experimental.txt
- Existing virtual environment: .venv
- Preferred Python for release-candidate setup: CPython 3.12.
- Do not create multiple virtual environments unnecessarily; disk space is limited.
- Check the current environment before installing packages because experimental requirements may alter the existing venv.

Typical CMD workflow:
    cd C:\Users\Windows\Desktop\HandDetection
    .venv\Scripts\activate
    git status --short
    git branch --show-current

Fetch and fast-forward only the experimental branch:
    git fetch origin
    git pull --ff-only origin experimental/hybrid-intelligence

If there are local modifications, conflicts, or unexpected branch state, stop and inspect before proceeding. Do not force-push or reset hard.

## 4. Git and branch safety

- main is the stable baseline and must remain unchanged until the owner explicitly approves integration.
- experimental/hybrid-intelligence contains the autonomous agent's experimental architecture and release candidate.
- Draft PR #1 targets main but must remain open, draft and unmerged until reviewed.
- The owner reported the Plus/Codex subscription expired on 2026-12-14. The work already pushed to GitHub remains available; autonomous Codex execution may not be available until access is restored.
- Continue manual development, review and testing without Codex when useful.
- Before any work, check current PR head and branch state; the latest SHA can advance.

At the time this file was created, PR #1 was observed as open, draft and unmerged, with 26 commits and 87 changed files. The observed head was 92753e88b7bc1117d5d88c7756009c88d0d22be7, and main base was 7d6c2ee876ca8e25cfd80de78f6c7c163956759e. These are point-in-time observations, not guarantees of current state.

## 5. Product architecture

There are two desktop interfaces over one shared recognition engine.

### A. Gesture Communicator — customer application

Default everyday interface. It should be simple, attractive, calm and accessible:
- Clean camera preview; technical landmark overlays hidden by default.
- Large readable subtitles and current recognition guidance.
- Start, pause, resume and stop.
- Conversation history, undo, clear and local text export.
- Optional local speech, speech controls and sensible defaults.
- Camera selection.
- Gesture practice and vocabulary guidance.
- Theme support and keyboard accessibility.
- Helpful explanations for uncertain gestures.
- No exposed ML scores, raw geometry, model diagnostics or research configuration in normal use.

Launch from repository root: launch.cmd

### B. Gesture Studio — developer/research workspace

Explicit local developer mode, not an authenticated online admin portal. It should expose:
- All 21 hand landmarks, indices and skeleton.
- Image3D, World3D and hand-local geometry views.
- Local coordinate axes, palm normal, orientation and handedness.
- Joint angles, normalized distances and feature inspection.
- Raw rules, model output, hybrid decision, confidence/margins where meaningful, rejection reasons and temporal confirmation state.
- Performance: FPS, camera/detector/geometry/classifier/engine/render timing, queues, replaced previews, CPU/RSS where available.
- Calibration and configuration profiles.
- Guided static and experimental dynamic dataset collection, inspection, resume, undo and private export.
- Model training, grouped validation, metrics, confusion matrices, model comparison and version selection.
- Replay and benchmark tools.
- 3D and trajectory visualization where practical.

Launch:
    launch.cmd --developer

Both interfaces share the same recognition and communication engine. Do not duplicate recognition logic. Only one application should own the camera at a time. Developer diagnostics must not unnecessarily burden customer mode.

The latest release report describes shared Window, CameraWorker, Engine, Output and model/decision interfaces; an OS camera lease; a replaceable latest-preview slot; ordered confirmed communication events; cancellable background analysis; and a separate speech worker. Verify current source before relying on exact class names or behavior.

## 6. Recognition pipeline and concepts

High-level data flow:
1. Camera acquisition and frame timestamping.
2. OpenCV frame handling and MediaPipe hand landmark detection.
3. Up to two hands may be detected for diagnostics, but current communication confirmation is one-hand safe.
4. Build paired geometry views: Image3D and World3D; optionally transform into hand-local coordinates.
5. Validate geometry and derive features.
6. Apply geometric rules and optional compatible learned model/adaptive palm check.
7. Apply quality and rejection safeguards.
8. Temporal confirmation and transition logic.
9. Emit one communication event.
10. Append configured phrase to transcript and optionally queue speech.

### Geometry foundations from earlier project work

MediaPipe provides 21 landmarks per hand.

Prior geometry work includes:
- Palm-width normalization and wrist-relative coordinates.
- PIP and DIP joint angles.
- Thumb IP and thumb-direction angles.
- Thumb-index and thumb-palm distances.
- Finger spread.
- Thumb reference angle using vectors from thumb region and palm.
- Palm orientation from a 3D palm normal.
- Hand-local orthonormal basis using Gram-Schmidt-style projection.

For 3D landmarks, an earlier local basis used origin P0, an across-palm direction from P5 to P17, and a projected wrist-to-palm direction from P0 to P9. The local Z axis is the cross product. Coordinates are normalized by palm width. Exact implementation lives in gesture/local_geometry.py on earlier code and may have evolved; inspect the branch.

Image3D z is model-relative depth scaled using image width; World3D is MediaPipe's estimated world landmark representation. Neither is physical ground truth. A low geometric error or stable detector output does not prove semantic recognition is correct.

### Existing custom static gestures

- Open Palm
- Fist
- Point
- V Sign
- Pinch

Earlier rule thresholds included straight-finger angle 155°, curled-finger angle 115°, pinch gap 0.22, V spread 0.40 and fist thumb reach 1.05 in normalized feature units. These are historical values; use current gesture/rules.py and calibration profiles as source of truth.

### Temporal communication

A prior global latch required removing the hand before any new gesture, which blocked direct pose transitions. The release candidate replaced it with continuous/transition-aware confirmation.

The current release report documents:
- Three consistent observations before starting dwell evidence.
- Default dwell 450 ms.
- A new different stable gesture can confirm without removing the hand.
- Same confirmed gesture does not repeat until observed absence for 350 ms.
- Frame gaps over 250 ms interrupt pending hold/release evidence.
- Ambiguity, multiple hands, invalid geometry, pause and gaps interrupt pending evidence.
- A deterministic replay suite covered 24 scripted streams and 51 target segments at 50, 25 and 12.5 observations/s; the continuous 450 ms setting had zero missed and zero unintended events in those synthetic/scripted streams, with median/p95 event delay 560/640 ms.

These are controlled software-sequence results, not human recognition accuracy. Recheck current gesture/communication.py, gesture/engine.py and tests if changing behavior.

## 7. Machine learning and evidence

The project has experimented with:
- Adaptive per-feature thresholds.
- Logistic regression.
- K-nearest neighbors.
- RBF SVM.
- Random forests.
- Gradient boosting.
- Paired Image3D/World3D feature views.
- Feature families including thumb features, geometric features, local geometry and fused representations.
- Orientation-aware routing and confidence/margin-based rejection.
- Temporal smoothing and replay comparisons.

The early dataset was small: 60 paired captures of two similar poses (Open Palm and Four Fingers), across rotation and distance conditions. Earlier leave-one-condition-out tests reached around 90% with an adaptive model, but the dataset is one user's correlated samples and does not demonstrate independent participant accuracy.

The latest release report's two-class exploratory comparison included 60 captures and grouped rotation/distance holdouts. One gradient-boosting Image3D result was 52/60 correct, but it incorrectly accepted four Four Fingers examples as Open Palm. A narrow fold-fitted thumb veto accepted 24/30 true palms and 0/30 Four Fingers as Open Palm. This is a negative-control result, not a five-class production model.

Do not claim generalization, calibrated probabilities, five-gesture ML accuracy or dynamic gesture accuracy without suitable genuine data and participant-independent evaluation. Synthetic fixtures are allowed for testing software behavior only and must be labelled synthetic.

Model selection should use grouped splits by participant/session where possible. Preprocessing must be fit inside each training fold to prevent leakage. Unknown rejection and false acceptance are especially important because an unintended message can harm communication.

## 8. Dataset and privacy

The project includes guided static and experimental dynamic collection infrastructure. Use anonymous participant/session IDs and informed consent. Keep raw landmarks, recordings, private exports and trained models local and out of Git.

Never automatically upload participant data. Avoid collecting names, audio or video unless explicitly needed and consented. No participant data was intentionally uploaded in the milestones described here.

The collection guide is docs/COLLECTION.md. Inspect current .gitignore before collecting data or committing. The project historically contains untracked local benchmark CSVs, geometry analysis and private session data. Never stage everything blindly.

## 9. Current release-candidate status (2026-12-14 snapshot)

The latest inspected RELEASE_CANDIDATE_REPORT.md describes:
- Gesture Communicator with large subtitles, practice, history, undo, clear, local export, camera controls, speech, volume, themes and keyboard shortcuts.
- Gesture Studio tabs: Live, Performance, Calibration, Dataset and Models.
- Shared recognition engine and camera lease.
- Transition-aware confirmation.
- Optional model/adaptive check and rules fallback.
- Private guided dataset collection.
- Offline grouped model experiments and reports.
- Experimental dynamic collection/evaluation infrastructure, not enabled for customer communication.

### Reported automated verification

The latest report states:
- 91 tests passed on Linux with Xvfb.
- Regression tests passed again.
- Ruff checks and format checks passed on changed Python files.
- pip check found no conflicts.
- Installation verifier initialized the detector.
- Seven Mermaid architecture diagrams parsed.
- Replay reproduced 200 JSON event rows byte-for-byte.
- Continuous confirmation replay matched 51 scripted target segments with zero misses and zero unintended events at the selected 450 ms dwell.
- Engine median timing decreased from 0.73 ms to 0.45 ms in the report's Linux comparison.
- Full GUI replay throughput was 42.4, 48.5 and 45.6 FPS on a Linux Xeon cloud environment with Xvfb.
- Linux speech-worker timing was measured with eSpeak synthesis; this does not establish Windows SAPI or audible playback latency.

These are agent-reported, documented Linux results. They are not measurements on the owner's i7-8565U Windows laptop.

### Windows status

The owner successfully launched the experimental application and reported that Gesture Studio looked much better. The owner reported improved startup and recognition behavior in earlier experimental tests. Full controlled Windows validation of camera throughput, long-duration stability, speech/SAPI, packaging and human recognition accuracy remains outstanding in the release report.

Use the current installation guide and verify exact commands before advising: RELEASE_CANDIDATE_REPORT.md

## 10. Important documentation and source entry points

Start with:
- README.md — overview and launch instructions.
- RELEASE_CANDIDATE_REPORT.md — current release status, evidence, installation and limitations.
- docs/RELEASE_ARCHITECTURE.md — dual-interface architecture, UML, data flow, threading, migration guide.
- docs/COLLECTION.md — private dataset protocol.
- docs/HYBRID.md — geometry, ML, model design and learning notes.
- V1_DEVELOPMENT_REPORT.md or later reports if present — inspect latest repository before assuming which report is newest.
- requirements-experimental.txt — experimental dependencies.

Earlier code modules include gesture/geometry.py, gesture/local_geometry.py, gesture/rules.py, gesture/adaptive.py, gesture/communication.py, gesture/session.py, gesture/engine.py, gesture/decisions.py, gesture/views.py, gesture/camera.py, gesture/workers.py, gesture/learning.py, gesture/statistics.py and gesture/records.py. This list is a navigation aid, not a guarantee every file remains unchanged or has the same API.

Original stable entry points historically include hand_detector.py and gui_v1_4.py; preserve their behavior.

## 11. Next development roadmap

Prioritize in this order:

### P0 — Reliability on the actual Windows laptop
- Verify customer and developer launch paths.
- Verify direct transitions: Open Palm → Fist → Point without removing the hand.
- Verify no duplicate messages during prolonged holds.
- Verify repeat after deliberate release.
- Test five successive speech outputs and queue behavior.
- Measure FPS and per-stage latency on the i7-8565U.
- Test camera disconnect/reconnect, pause/resume, stop, rapid restarts and long-duration memory behavior.
- Fix only reproducible issues and add regression tests.

### P1 — Stronger data and safe recognition
- Collect consenting real samples for all five supported poses plus unsupported/Unknown examples.
- Include different participants, sessions, handedness, distances, orientations and lighting.
- Use participant-independent holdouts.
- Report per-class precision/recall/F1, confusion matrix, false acceptance, unknown rejection, unintended messages per minute and transition latency.
- Keep model scores uncalibrated unless proper calibration evidence exists.
- Avoid enabling weak models in customer mode.

### P1 — Personalization and gesture vocabulary
- Add local guided custom gesture recording.
- Quality checks, sample review, undo, retraining, validation and rollback.
- Versioned gesture registry and phrase mappings.
- Add candidate gestures only when separable and comfortable.
- Distinguish implemented candidates from validated supported gestures.

### P1/P2 — Dynamic and two-hand research
- Timestamped landmark sequences, segmentation, normalized trajectories and motion features.
- Explore DTW, HMMs and compact temporal classifiers only with suitable data.
- Stable two-hand identity tracking and relative geometry.
- Keep both features experimental until independently validated.

### P2 — Studio and product finish
- Interactive 3D landmark/axis visualization.
- Session playback and frame inspection.
- Feature and temporal timelines.
- Experiment manager and comparative reports.
- Installer/portable Windows distribution.
- Documented reusable engine API and future mobile-port architecture.

### P2 — Main branch integration
- Review the PR diff file by file.
- Identify minimal dependencies and shared-module changes.
- Migrate in small, tested stages only after explicit owner approval.
- Keep the stable original application working.
- Never merge automatically.

## 12. Current subscription/tool constraint

As of 2026-12-14, the owner's ChatGPT Plus subscription expired completely, so Codex access is unavailable. This does not affect GitHub-hosted code or the draft PR. Continue project work manually in local VS Code/Git where practical. Do not imply Codex is currently running or can be invoked.

The project master context document is intended to make future chats resumable without relying on a single long conversation. At the start of a new project chat:
1. Read this file from the current branch.
2. Check the latest branch/PR commit.
3. Read the current release report and architecture guide.
4. Inspect the relevant source and tests before editing.
5. Ask the owner for any missing local Windows test results rather than guessing.

---

## 13. Handoff prompt for a new ChatGPT conversation

Copy this into a new conversation when continuing the project:

We are continuing my long-running Computer Vision-Based Hand Gesture Recognition System for Accessible Communication project. First read PROJECT_MASTER_CONTEXT.md from gihankesar/Hand-Gesture-Recognition, branch experimental/hybrid-intelligence, then inspect the latest commit, RELEASE_CANDIDATE_REPORT.md, docs/RELEASE_ARCHITECTURE.md and relevant current source files. Do not assume the file's snapshot is still current. Main must remain untouched; PR #1 stays draft and unmerged unless I explicitly approve otherwise. I prefer collaborative engineering: discuss concepts and trade-offs before code changes unless I explicitly authorize autonomous implementation. Preserve private datasets and untracked local benchmarks. Verify tests and measurements; never invent human accuracy or hardware performance. Help me continue from the actual current repository state.
