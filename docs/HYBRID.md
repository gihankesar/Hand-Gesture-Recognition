# From pose geometry to a confirmed phrase

The system recognises five one-hand static shortcuts. It cannot interpret a sentence in a sign language. A detector estimates points, a classifier proposes a pose, and a time gate decides whether to publish a phrase. That separation matters when a transient error could become spoken output.

## System boundaries

```mermaid
flowchart LR
  A[OpenCV] --> B[MediaPipe VIDEO]
  B --> C[Landmarks]
  C --> D[Guide]
  D --> E[(Private JSON Lines)]
  E --> F[Grouped evaluation]
  V[(Legacy CSV)] --> F
  V --> G[Adaptive palm check]
  F --> H[Optional local model]
  C --> I[Image3D and World3D views]
  I --> J[Rules]
  J --> K[Decision]
  G --> K
  H --> K
  K --> L[Stability and confirmation]
  L --> M[Transcript]
  M --> N[Optional local speech]
  L --> O[Replay trace]
```

The palm check and the five-pose model are alternate configurations. Training is offline. No inference service, network access or GPU is needed at runtime. `hand_detector.py` and `gui_v1_4.py` retain their original session pipeline.

```mermaid
classDiagram
  class App
  class CameraWorker
  class Frame
  class Landmarks
  class Views
  class View
  class Features
  class LocalGeometry
  class Engine
  class AdaptiveClassifier
  class Model
  class Confirmation
  class Update
  class Output
  class Transcript
  class Voice
  App --> CameraWorker
  CameraWorker --> Engine
  CameraWorker --> Frame
  Frame "1" *-- "0..2" Landmarks
  Landmarks ..> Views : views()
  Views "1" *-- "2" View
  View --> Features
  View --> LocalGeometry
  Engine ..> Views
  Engine --> AdaptiveClassifier : optional
  Engine --> Model : optional
  Engine *-- Confirmation
  Engine ..> Update : returns
  App --> Output
  Output *-- Transcript
  Output --> Voice
```

## 1. Turn a detector result into measurements

For each of 21 landmarks let $p_i$ be a row vector in one coordinate system. Image3D uses $(Wx_i,Hy_i,Wz_i)$ for frame width $W$ and height $H$. World3D uses MediaPipe's separate metre estimates. Using width for both image axes would distort the hand at 640 × 480.

For a joint $b$ with neighbours $a,c$, measure the interior angle

$$
\theta=\arccos\left(\operatorname{clip}\left(\frac{(a-b)\cdot(c-b)}
{\lVert a-b\rVert\lVert c-b\rVert},-1,1\right)\right).
$$

Convert to degrees. A straight segment gives approximately 180°. For example, `gesture.rules` requires PIP and DIP angles of at least 155° for an extended long finger. A PIP at or below 115° counts as curled. The gap allows ambiguous postures. Pinch is checked first. Its thumb–index tip distance must be at most 0.22 palm widths and at least two other long fingers must extend.

For the local representation set $u=p_{17}-p_5$, $v=p_9-p_0$ and $s=\lVert u\rVert$. Using Gram–Schmidt,

$$
e_1=u/s,\quad w=v-(v\cdot e_1)e_1,\quad e_2=w/\lVert w\rVert,\quad e_3=e_1\times e_2.
$$

The local coordinate is $q_i=(p_i-p_0)[e_1,e_2,e_3]/s$. Translation disappears at the wrist, positive scale cancels and a proper rotation rotates the basis with the hand. Reflection can reverse local depth. Preserve the detector's handedness and signed basis. Current static classifiers use pose features alone. A future left/right or direction-specific pose needs explicit side and orientation features and new tests.

Quality checks cover finite triples, adequate palm width relative to wrist–middle length, non-collinear axes, valid bones and a measurable normal. They say whether a calculation is usable. A plausible but incorrectly estimated hand can still pass. Rules can try the other valid view. A classifier requiring a missing input abstains, as does the palm check when Image3D is invalid.

**Two different tilt definitions matter.** Selection uses $\arccos(|e_{3,z}|)$ in the Image3D local basis. At 45° and above `auto` prefers World3D. The older adaptive classifier uses the normal through wrist, index MCP and little MCP. The recorded *relative* angle in the guided experiment is measured against the initial basis. They need not agree. Across the 122 nominal 45° sideways frames the mean absolute Image3D tilt was 39.5° and none triggered the switch. All 121 nominal 90° frames did. The [development report](../DEVELOPMENT_REPORT.md) separates stability from pose prediction.

## 2. Understand the statistical experiment

For baseline $b_i=(p_i-p_0)/s$ or local $q_i$ and a matching reference pose $r_i$, measure

$$
\mathrm{RMS}(a,r)=\sqrt{\frac{1}{21}\sum_{i=0}^{20}\lVert a_i-r_i\rVert^2}.
$$

Units are palm widths. Percentage reduction is $100(1-\bar L/\bar B)$ for mean local and baseline errors and a positive baseline. Negative means worse. Coverage divides valid in-target attempts by **all** attempts in the condition. The target is judged from the Image3D guide for both modes. It is not an external orientation measurement.

For paired finite observations, Pearson $r$ is the cosine between centred $x$ and $y$. Constant series have undefined correlation. `regression` fits $[1,x]$ or $[1,x,x^2]$ using least squares and returns increasing-order coefficients plus $R^2=1-\sum(y-\hat y)^2/\sum(y-\bar y)^2$. Rank-deficient fits return `None`. Constant targets give undefined $R^2$. An exact fit on very few points offers little evidence of generalization.

For the teaching implementation, standardize $x$ to $z=(x-\mu)/\sigma$, build $X=[1,z]$ and minimize

$$
J(\beta)=\frac{\lVert X\beta-y\rVert^2}{2n},\qquad
\beta\gets\beta-\alpha X^\top(X\beta-y)/n.
$$

The centred columns have equal squared norm $n$ and zero cross product, so $0<\alpha<2$ works for this specific one-input design. Convert back with slope $\beta_1/\sigma$ and intercept $\beta_0-\mu\beta_1/\sigma$. `tests/test_statistics.py` compares these estimates to `lstsq` on recorded frames. No assumption of independent participants is needed for an arithmetic comparison. Independence would matter for statistical uncertainty or predictive claims.

## 3. Learn from examples

**Original adaptive method.** Choose the ten nearest training orientations per label. For each of five thumb measurements, find a signed threshold maximizing balanced accuracy $a_j$. Normalize nonnegative weights proportional to $\max(0,2a_j-1)$. With threshold $t_j$, sign $d_j$ and local standard deviation $\sigma_j$ floored at $10^{-6}$, compute

$$
S=\sum_j w_j\tanh\left(d_j(x_j-t_j)/\sigma_j\right).
$$

A positive score favours Open Palm. For the experimental GUI, an Open Palm rule result requires $S>0.2$. A negative or weak score cannot produce a Four Fingers message. The Gaussian comparator uses orientation kernels with 20° bandwidth, shrunk per-class variances and the difference of class log likelihoods. Correlated thumb features weaken the conditional independence assumption.

**Supervised alternatives.** Each training fold fits its own `StandardScaler`. Logistic regression learns linear class scores with regularization. KNN takes a vote among five neighbours. The RBF SVM compares examples through $\exp(-\gamma\lVert x-x'\rVert^2)$ with the library's scale setting. Random Forest averages 100 trees. Scaling is useful for distance and margin models and mostly immaterial to trees. A neural network would add parameters on only 60 legacy captures.

| Family | Values per view | v2 CSV | New recordings |
|---|---:|---|---|
| thumb | 5 thumb angles and gaps | yes | yes |
| geometry | 8 long-finger angles, index base, 3 thumb angles and 3 gaps | yes | yes |
| local | 63 flattened coordinates | unavailable | yes |
| hybrid | 15 measurements plus 63 coordinates | unavailable | yes |

`paired` concatenates image and world vectors in that order. Each column has its own training-fold scale. `consensus` trains two estimators and requires agreement, using the weaker top-two gap. `weighted` forms $\sum_m g_m v_m/\sum_m g_m$ for vote vectors $v_m$ and top-two gaps $g_m$. Zero total weight abstains. Logistic, KNN and forest use their class vote outputs. SVM uses softmax of one-vs-rest scores, or $[-d,d]$ for a binary margin $d$. A gap at or below the configured margin abstains. The votes and gaps are **uncalibrated**. A weighted prediction can win despite disagreement in a model-only experiment. The live agreement policy vetoes that conflict.

**Validation.** The grouping unit is a participant when possible, otherwise a session for one participant. The v2 file only supports condition holdouts. Skips and incomplete pairs are counted as exclusions to compare all models on the same complete examples. This can bias results toward easier conditions. Unknown poses remain in validation only. A missing training class or fewer than two groups stops the comparison. Refitting an exported model uses all known development examples after scoring. Never evaluate that refit on the same captures as if they were independent.

Read each report matrix with true labels down the rows and predictions across the columns. Precision is $TP/(TP+FP)$, recall $TP/(TP+FN)$ and F1 their harmonic mean. Undefined class ratios contribute zero to the known-class macro average. A rejected known pose is a miss. Unknown recall and false accepts are null without true negatives from unsupported poses. Overall accuracy includes correctly rejected unknowns. Check known accuracy separately. Repeated observations and threshold selection make these development estimates exploratory.

## 4. Confirm a deliberate message

```mermaid
sequenceDiagram
  participant C as CameraWorker
  participant E as Engine
  participant G as Confirmation
  participant A as App (Tk)
  participant O as Output
  participant V as Voice
  loop Each frame
    C->>E: hands, monotonic time
    E->>E: validate views and decide
    E->>G: stable label, Unknown or absence
    G-->>E: status and optional event
    E-->>C: Update
    C-->>A: latest preview and separate event queue
    opt New confirmation in active epoch
      A->>O: confirm(label)
      O-->>A: append phrase and refresh text
      opt Speech enabled
        O->>V: enqueue phrase
        V->>V: fresh local subprocess
      end
    end
  end
```

A stable candidate requires three consecutive observations of the same label, side and selected rule view. Only then does the 500 ms hold start. Ambiguity, multiple hands, a side or view change, pause or a gap above 250 ms breaks pending evidence. After confirmation, 350 ms of observed absence rearms the channel. A detection dropout can mimic release. A pause changes the worker generation so stale events cannot speak on resume. Camera stop releases the device. No persistent hand identity is inferred.

The legacy `TemporalClassifier` smooths a signed two-label score. It cannot encode all five poses. The experimental path instead resets immediately on ambiguous evidence. The tradeoff is extra dwell time and missed confirmations under jitter. Undo, clear and mute request speech interruption. Already heard words cannot be withdrawn. A new utterance can supersede unfinished speech.

## 5. Extend with care

To change the meaning of a comfortable pose, edit a copy of `phrases.example.json` and pass `--phrases`. For example Point can mean “Water, please.” The loader accepts nonempty printable text up to 160 characters. Short phrases are easier to read at a distance.

A new static pose needs a definition and rejection examples in `gesture/rules.py`, a default phrase in `gesture/communication.py`, updated collector prompts and schema compatibility review, a new labelled dataset, retraining and tests for confusion with existing gestures. Keep old models separate and bump model/schema versions when their contracts change. Do not assign a phrase to Unknown. Dynamic signs and language grammar are outside this experiment.
