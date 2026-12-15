# From a hand to a message

A pose label is an observation. A confirmation is a time-dependent decision. A phrase is the meaning the user assigned to that confirmed pose. Separating the three lets someone change “Point” to “Water, please.” without retraining a classifier.

## Use cases and boundary

```mermaid
flowchart LR
  U[Gesture user]
  P[Communication partner]
  D[Local developer]
  S[Consenting participant]
  subgraph Local desktop system
    C([Communicate through gestures])
    A([Read live subtitles])
    V([Hear optional local speech])
    T([Edit or export transcript])
    G([Practise and choose phrases])
    I([Inspect geometry and decisions])
    B([Benchmark and calibrate])
    R([Collect or review private sessions])
    M([Validate and select local models])
  end
  U --- C
  U --- G
  U --- T
  C --> A
  C -. optional .-> V
  P --- A
  P --- V
  P -. answers aloud outside the application .-> U
  D --- I
  D --- B
  D --- R
  S --- R
  D --- M
```

The gesture user understands the partner's spoken response. There is no microphone, reverse speech recognition, account service or network dependency. Studio is a local launch option. It is not an authentication boundary. The stable applications remain independent.

## Components and data flow

```mermaid
flowchart TB
  L[gui_hybrid.py] --> C[App · Communicator]
  L -->|--developer| S[Studio]
  C --> W[Window]
  S --> W
  W --> K[CameraWorker and camera lease]
  K --> D[OpenCV and MediaPipe VIDEO]
  D --> F[Frame with RGB and raw hands]
  F --> E[Engine]
  E --> G[Views and local geometry]
  G --> R[Static rules]
  G --> A[Optional palm veto or fitted model]
  R --> H[Decision]
  A --> H
  H --> T[Three consecutive frames and continuous confirmation]
  T --> O[Output and Transcript]
  O --> V[Optional Voice]
  E -. diagnostic trace .-> S
  F -. explicit capture .-> P[Guide or MotionGuide]
  S --> P
  P --> X[(Private JSONL)]
  S --> J[Laboratory]
  X --> Q[Grouped offline evaluation]
  J --> Q
  Q --> Y[(Reports and plots)]
  Q -. static refit .-> M[(Trusted model)]
  M -. explicit load .-> A
```

The default path imports neither Studio nor scikit-learn. When Image3D suffices and no fitted model or diagnostics are requested, the engine skips World3D geometry. The detector can still supply both sets of landmarks. A missing primary view triggers rule fallback. An estimator cannot silently change its input units. The default adaptive check can veto only Open Palm. A trusted five-pose model takes its place and must agree with the rule. Failed optional model loading in the GUI leaves rules and a warning. Explicit replay fails on model errors to protect experiment reproducibility.

## Class relationships

```mermaid
classDiagram
  class Window {
    +start()
    +pause()
    +stop()
    +tick()
    +receive(label)
    +render(frame, update, fps)
  }
  class App {
    +toggle_practice()
    +refresh()
    +options()
  }
  class Studio {
    +run_io(task, done)
    +apply_profile()
    +update_performance(row)
  }
  class Engine {
    +update(hands, now) Update
    +interrupt()
  }
  class CameraWorker {
    +pause(paused)
    +take()
    +run()
  }
  class ContinuousConfirmation {
    +update(labels, now_ms)
    +progress
  }
  class Model {
    +predict(views) Decision
  }
  class AdaptiveClassifier {
    +score(features)
  }
  Window <|-- App
  Window <|-- Studio
  Window --> Engine
  Window --> "0..1" CameraWorker
  CameraWorker --> Engine
  CameraWorker ..> Frame
  Frame "1" o-- "0..2" Landmarks
  Landmarks ..> Views : views()
  Views "1" *-- "2" View
  View --> "0..1" LocalGeometry
  View --> "0..1" Features
  Engine ..> Views
  Engine --> "0..1" Model
  Engine --> "0..1" AdaptiveClassifier
  Engine *-- ContinuousConfirmation
  Confirmation <|-- ContinuousConfirmation
  Engine ..> Update
  Update *-- Decision
  Window *-- Output
  Output *-- Transcript
  Output --> Voice
  App ..> Preferences
  Studio *-- Monitor
  Studio *-- Dataset
  Studio *-- Laboratory
  Studio ..> Calibration
```

```mermaid
classDiagram
  class Guide {
    +index
    +rows
    +capture(hands)
    +skip(width, height)
    +undo()
  }
  class MotionGuide {
    +capture(segment)
  }
  class Laboratory {
    +run(refit)
    +load()
    +install(model, adaptive, description)
    +export()
  }
  class Settings {
    +algorithm
    +mode
    +kind
    +margin
    +pipeline()
  }
  class Sample {
    +label
    +views
    +group
    +orientation
    +distance
  }
  Dataset --> "0..1" Guide
  Guide <|-- MotionGuide
  Guide ..> Record
  Record --> Landmarks
  Dataset --> "0..1" Segment
  MotionGuide ..> Clip
  Clip ..> Sample : trajectory
  Record ..> Sample : paired views
  Laboratory ..> Model
  Model *-- Settings
  Model o-- "1..2" Pipeline
  Settings ..> Pipeline
  Model ..> Decision
```

The learner receives `Sample` objects from an offline reader. Training and evaluation are module-level functions. No fitting occurs in `Engine.update`. `MotionGuide` shares persistence and plan semantics while receiving segments instead of a single observation.

## Execution and ownership

```mermaid
flowchart LR
  subgraph Camera thread
    Acquire[Acquire frame] --> Detect[Detect up to two hands]
    Detect --> Recognize[Measure and decide]
    Recognize --> Publish[Publish under lock]
  end
  subgraph Main Tk thread
    Tick[Poll every 20 ms when idle] --> Paint[Render latest preview]
    Tick --> Text[Confirm text or practice]
    Tick --> Panel[Refresh active Studio page at most about 7 Hz]
  end
  Publish -->|one replaceable slot| Tick
  Publish -->|ordered confirmation and error queue| Tick
  Publish -. active segment only .-> Buffer[Up to 100 landmark frames]
  Text -->|up to 8 waiting| Voice[Speech thread]
  Voice --> OS[Local speech subprocess]
  Panel --> IO[Two file workers]
  Buffer --> IO
  IO -->|one analysis at a time| Job[Child process for training and plots]
  IO -. futures .-> Tick
```

- An OS lock in the local temporary directory covers the live experimental camera and collectors. Pause retains the lease. Stop releases it when the generator closes. Video replay is exempt. The legacy apps and unrelated software do not follow this lock.
- Detection and classification run outside the short publish lock. Pause changes the generation. An in-flight frame from an older generation cannot publish or arm a repeat. Pause and stop drain already committed text silently. Practice and Dataset suppress message delivery. The confirmation queue is independent of preview replacement and has no hard cap. Human dwell limits the normal input rate. A prolonged Tk stall can still grow it.
- Studio changes overlays on its own copy. A diagnostic view projects wrist-relative points onto an oblique plane, drawing all 21 joints and the basis in the same coordinates. X crosses the palm, Y points up the hand, Z is their cross product. Toggle Local axes to switch between local and camera-aligned projections. Handedness is the detector's label. Quality is measured validity, with reasons for rejection.
- Studio retains 180 displayed samples and at most 18,000 per benchmark. The CSV stores timings and counters, never images, landmarks or phrases. FPS is the rolling processing rate from the camera timestamps. Replaced previews count overwrites of the latest slot. They do not measure frames lost in the camera driver. Render time in Studio measures the main preview before the diagnostic refresh. CPU and RSS are process readings sampled about once per second. CPU can exceed 100% with multiple cores. Speech times are the latest observed values, repeated until the next utterance.
- Training and plotting use a subprocess with single-thread BLAS settings. On Windows it requests below-normal priority. File reads, validation and private writes use a thread pool. Cancellation asks the analysis child to terminate and escalates to a kill after a timeout. On close, pending file tasks cancel and an active write can finish. Tk polls camera and speech shutdown for up to two seconds. A blocked native camera call can outlast that grace period.

## Sequence of a conversation

```mermaid
sequenceDiagram
  actor U as Gesture user
  participant A as App or Studio on Tk
  participant W as CameraWorker
  participant C as Camera and detector
  participant E as Engine
  participant G as ContinuousConfirmation
  participant O as Output
  participant V as Voice
  actor P as Partner
  U->>+A: Start camera
  A->>+W: Start one worker
  W->>+C: Acquire lease and initialize
  C-->>-W: Ready or failure
  alt Device unavailable
    W-->>A: Queue error and exit
    A-->>U: Explain problem and allow retry
  else Camera open
    loop Until stop or disconnect
      alt Paused
        W->>W: Wait without reading more frames
      else Running
        W->>+C: Read RGB and estimate landmarks
        C-->>-W: Frame and monotonic timestamp
        W->>+E: update(hands, time)
        E->>E: Select geometry and classify valid hand
        E->>+G: Stable label, uncertainty or absence
        alt Same confirmed label or uncertain
          G->>G: Preserve repeat guard
        else Sustained absence
          G->>G: Clear repeat guard
        else New label held long enough
          G->>G: Latch and emit once
        end
        G-->>-E: Progress and optional event
        E-->>-W: Update
        alt Epoch changed during processing
          W->>W: Restore latch and discard partial evidence
        else Current epoch
          W-->>A: Replace preview and queue any confirmation
          A->>A: Poll events and paint preview
          alt Practice or collection
            A-->>U: Local guidance
          else Confirmed message
            A->>+O: confirm(label)
            O-->>A: Append mapped phrase
            A-->>P: Subtitle in Communicator
            opt Speech enabled
              O->>+V: Enqueue phrase
              V-->>P: Local speech if available
              V-->>-A: Alert on overflow or failure
            end
            O-->>-A: Return phrase
            P-->>U: Respond aloud
          end
        end
      end
    end
    A->>W: Stop on request or error
    W->>C: Close detector and release camera
  end
  W-->>-A: Worker exits
  A-->>-U: Ready to start again
```

## Sequence of a private experiment

```mermaid
sequenceDiagram
  actor D as Developer
  participant S as Studio
  participant W as CameraWorker
  participant I as File worker
  participant F as Private files
  participant T as Evaluation child
  D->>+S: Open or resume anonymous session
  S->>+I: Check file and capture plan
  I->>+F: Read records or create file
  F-->>-I: Rows
  I-->>-S: Validated guide or error
  loop Each requested condition
    alt Static pose
      D->>S: Capture displayed hand
    else Dynamic movement
      D->>S: Start clip
      S->>+W: Attach bounded segment
      loop Consecutive valid frames
        W->>W: Append timestamp and landmarks
      end
      D->>S: End clip
      W-->>-S: Detached segment
    end
    S->>+I: Validate and save attempt
    alt Valid attempt or explicit skip
      I->>F: Sync temporary sibling and replace
    else Bad clip or write failure
      I-->>S: Keep prior progress and explain
    end
    I-->>-S: Refresh counts and missing conditions
  end
  D->>S: Select sessions and validate
  S->>+I: Launch independent analysis
  I->>+T: Pass paths and settings
  loop Leave out one whole group
    T->>T: Fit on known training rows and score held-out examples
  end
  alt Complete validation
    T->>F: Save metrics and optional plot
    opt One compatible static refit requested
      T->>F: Write new model with metadata
    end
  else Cancel or invalid split
    T-->>I: Stop with reason
  end
  T-->>-I: Exit status
  I-->>-S: Report or error through future
  S-->>-D: Show confusion matrix or recovery advice
```

An incomplete static pair is a retained attempt and leaves the prompt active. A failed dynamic clip has no saved frames. A cancelled training run can leave a partial run directory. Discard that version.

## Learning from the choices

Read [the geometry and learning notes](HYBRID.md) for the coordinate transform, angle formula, least squares, adaptive thumb classifier, feature families and grouped validation. In particular, each column is standardized using only its training fold. Image depth is scaled by image width. World points are estimated in metres. The local coordinate of point $p_i$ is $(p_i-p_0)^T B / \|p_{17}-p_5\|$, with orthonormal basis $B$. Palm tilt is $\arccos(|B_{zz}|)$. The absolute value treats the two directions of a plane normal alike.

### Time and uncertainty

Let $L$ be the last confirmed pose and $c$ the current candidate. Start the timer on the third consistent observation of the same side, rule view and supported label. Emit only if $c \ne L$ and $t-t_c \ge H$, then set $L=c$. Reset the candidate on inconsistent evidence. Clear $L$ after $R$ ms of observed absence. This asymmetry is hysteresis. The defaults are $H=450$, $R=350$, maximum gap 250, all in milliseconds. At 25 FPS the first two intervals consume 80 ms and the next 12 consume 480 ms, giving a 560 ms observed delay. A sufficiently long intermediate pose can still trigger an unintended message.

`evaluate_transitions.py` compares the following on identical labels. Each file represents one session with strictly increasing `time_ms,label,score,expected`. The optional score $s$ is a bounded strength from 0 to 1, never a calibrated probability. Mark each frame of one intended segment with its expected label, leave other frames blank. An event matches at most once inside that segment. Delays run from segment start. Extra events per minute equal $60000 N_\text{extra}/\sum \text{duration}_{ms}$. Use a new segment after each intended release.

| Method | Update and reason for testing |
|---|---|
| Original | Require absence before any next pose. This reproduces the global latch problem. |
| Continuous | Independent dwell for a different pose and persistent repeat guard for the same one. Chosen after scripted comparisons. |
| Vote | Require four votes in the latest five before dwell. At low FPS the window costs extra time. |
| EMA | For each label update $q \gets (1-a)q+a\,I$ where $I$ denotes the current label and $a=1-\exp[-\Delta t(0.5+0.5s)/100]$. Require three consistent labels and support at least 0.72. |
| Adaptive | Set $H'=H(1.3-0.6s)$. High strength can admit a brief unintended pose. |
| Evidence | Accumulate $\sum \Delta t(0.5+0.5s)$ on a continuous label. Require the threshold and one more observed interval. |

The temporal comparison starts after classification. It does not infer movement, handedness changes or detection quality from an annotated label. The live engine resets on an invalid view pair or inconsistent side and view. Raw motion speed and learned transition distributions need representative recordings. A hidden Markov model would require defensible transition and emission estimates. No such corpus exists here.

### Models and movement

Logistic regression maps linear scores to normalized votes. KNN votes among the nearest training rows. The RBF SVM compares squared distances through a Gaussian kernel. A random forest averages trees fitted to resampled data. Gradient boosting fits a shallow tree to negative loss gradients at each stage, $F_m=F_{m-1}+\eta h_m$, with learning rate 0.1 and depth 2. Each model can reject a small top-two vote gap. Paired features concatenate two views. Consensus and weighted fusion combine separately fitted estimators. Orientation fits one estimator per view and runs only the selected one using the Image3D feature tilt at 45°. This fixed model routing differs from the adjustable local-basis switch for Auto rules. The 60 legacy examples lack participant IDs and raw trajectories. A neural network would add many tunable parameters without a meaningful independent test.

The two motion targets use **explicit** start and end boundaries. For each frame, average wrist and MCP image positions in pixels, subtract the initial centre and divide by initial palm width. This preserves screen direction and removes initial location and much of the distance effect. Subtracting the current wrist would remove the intended motion. For trajectories $a,b$ use dynamic time warping

$$
D_{ij}=\|a_i-b_j\|_2+\min(D_{i-1,j}, D_{i,j-1}, D_{i-1,j-1}).
$$

Initialize $D_{00}=0$ and the remaining boundary to infinity. Compare $D_{nm}/(n+m)$ to each known training template. Choose a unique closest class below a configurable distance limit, initially 0.25. Time stamps enforce continuity. The alignment uses frame order and allows different durations. It costs $O(nm)$ per template. A full matrix of local distances and one rolling row of accumulated costs are stored. No live motion events are emitted. Segmentation, limits and generalization remain unvalidated on humans.

## File-by-file review order and dependencies

1. `gui_hybrid.py` chooses the product. `gesture/config.py` assembles the strategy. `gesture/preferences.py` stores local settings. `gesture/vocabulary.py` binds stable IDs to descriptions and the five active definitions.
2. `gesture/camera.py` captures and owns the lease. `gesture/views.py` scales units, `gesture/local_geometry.py` creates a basis and `gesture/geometry.py` measures angles.
3. `gesture/rules.py` defines poses. `gesture/adaptive.py` checks thumbs, `gesture/decisions.py` arbitrates votes and `gesture/engine.py` assembles the update. Compare `gesture/communication.py` with `gesture/continuous.py`. Run `tests/test_continuous.py` first.
4. `gesture/workers.py` owns queues. `gesture/interface.py` supplies existing phrase and speech adapters. `gesture/sapi.py` sets speech volume on Windows. `desktop/window.py` drains events on Tk. Return to `gui_hybrid.py` to inspect practice isolation.
5. `desktop/studio.py` composes the tabs. `desktop/monitor.py` handles projections and timings. `gesture/calibration.py` validates profiles. `desktop/dataset.py` attaches the collector. `gesture/records.py` and `gesture/motion.py` define the two formats.
6. `desktop/laboratory.py` runs a child process. `gesture/options.py` lists choices, `gesture/samples.py` builds folds, `gesture/learning.py` fits and checks models. Read `evaluate_hybrid.py`, `evaluate_motion.py` and `evaluate_transitions.py` alongside their tests. `replay_hybrid.py` traces media time and `benchmark_release.py` measures serial Tk replay.

| Dependency | Purpose |
|---|---|
| CPython 3.12 with Tk/ttk | Event loop, keyboard controls, dialogs and local workers |
| OpenCV contrib, MediaPipe and bundled task | CPU camera/video and hand landmarks |
| NumPy, Pillow | Geometry, arrays, preview scaling and overlays |
| CustomTkinter | Existing stable GUI |
| pyttsx3 with Windows COM support or optional system speech tool | Local speech |
| scikit-learn, SciPy, joblib, threadpoolctl | Estimators, numerical routines, trusted serialization and thread limits |
| Matplotlib, psutil | File plots and process metrics |
| PyInstaller and hooks | Optional Windows distribution |

## Selective migration plan

Leave the draft under review. Each step is a proposed independent change after approval.

1. Preserve the stable entry points, original gate and tests. Introduce the experimental geometry, decision, engine and continuous gate together with transition tests. Earlier branch dependencies predate this release. Individual milestone hashes alone are insufficient on a clean stable checkout.
2. Introduce the camera lease, camera worker, output and speech worker behind the new entry point. Test direct transitions, repeated poses, pauses, device loss and speech backlog on the intended laptop. Keep a switch back to the stable GUI.
3. Add the registry, settings and customer UI. Verify short and long phrases with intended users, keyboard access, DPI scaling, voice cancellation and recovery. Keep the existing settings and dataset schemas isolated.
4. Add Studio, collection, calibration and optional analysis dependencies as a separate review. Recheck privacy, no training on Unknown and held-out groups. Promote a new classifier only after a locked real-world evaluation. A rollback removes the experimental launch path without rewriting user records or the original applications.
