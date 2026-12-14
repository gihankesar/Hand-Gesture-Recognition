# Collecting static poses

Use consenting participants. Agree on phrases and a comfortable range of motion before recording. Let people skip uncomfortable angles, take breaks or stop. Keep identity and consent information out of the dataset. Treat even landmark coordinates as sensitive. Use one local collector per file. The default private directory is ignored by Git. Back up privately and remove data on withdrawal.

## First recording in PowerShell

From the repository root with dependencies installed, run

```powershell
python collect_landmarks.py P01 S01 --camera 0 --lighting daylight --repeats 3
```

1. Use a 640 × 480 camera. Frame the complete hand with the wrist visible. Choose one comfortable hand and record the detector's handedness as reported. Use stable, anonymous participant codes across visits. Use a different session ID on each visit.
2. Follow the displayed prompt. Use the five static poses in README. For Unknown, deliberately use a different unsupported pose each round, such as index and little fingers extended together, three extended long fingers, or a relaxed half curl. Avoid producing a known gesture. Use near and far marks at approximately 40 and 70 cm if feasible. Face the palm toward the camera at 0°, then rotate sideways for 45° and 90°. Log the requested condition even if the measured tilt differs. Review the displayed estimates, which can disagree at extreme tilts.
3. Settle, then tap Space once. Lower the hand for at least 350 ms before forming a new pose. Each valid pair advances the prompt. Missing/invalid geometry in a single detection records an attempt and keeps the prompt. Zero or multiple hands cannot be captured. S skips the current prompt without recording points. U undoes the last saved attempt, including skips or invalid attempts. Q closes. Restart with the identical command plus `--resume`. Existing files are protected by default.
4. Each round has 6 labels × 3 tilts × 2 distances = 36 pairs. Three rounds give 108 pairs per visit. Aim first for two visits on different days with P01, then repeat with at least P02 and P03. Vary the lighting between visits. Document camera position, hand used and lighting privately. If a pose is inaccessible, skip it and document the reason privately. Do not relabel correlated frames as separate people.
5. Hold additional participants back entirely for a future locked evaluation. Files used to select models or thresholds are development data. Never use synthetic samples in these files.

## JSON Lines schema

One UTF-8 object per attempt in `private/P01.S01.jsonl`. Each file follows a single ordered plan. `gesture.records.read_records` checks the version, values, dimensions, duplicate IDs across files and recomputed status. Saves write and sync a temporary sibling then replace the file. No video, audio or names are required.

| Fields | Meaning |
|---|---|
| schema | Literal `gesture.landmarks/1` |
| participant, session, capture | Anonymous codes and a unique random UUID in hex. A capture is one deliberate frame. |
| timestamp | ISO 8601 save time with UTC offset |
| label | Open Palm, Fist, Point, V Sign, Pinch or Unknown |
| target_deg, distance | Requested sideways angle (0, 45, 90), near or far |
| handedness | Left, Right or Unknown as detected, without remapping |
| width, height | Actual frame dimensions in pixels |
| image, world | Each has 21 [x,y,z] triples in MediaPipe order or null if unavailable. Image x/y normalized by width/height, z in relative width units. World coordinates in estimated metres. |
| skipped | Boolean. Skips advance the guide with both arrays null and cannot enter training. |
| status | Separate image3d and world3d quality strings. Both must equal ok for a complete pair. Measured basis tilt and signed normal are reproducible from the points with `hand.views()`. |
| lighting, camera | Optional short codes or null. All codes use up to 32 ASCII letters, digits, underscores or hyphens. |

The tracked v2 feature CSV cannot be converted back into raw points. Never concatenate its rows with this schema.

## Collecting in Gesture Studio

Launch `python gui_hybrid.py --developer`. Choose **Dataset**. Use **Start camera**, enter codes such as `P01`, `S01` and `daylight`, select Static or Dynamic and choose **Open / resume**. Opening validates a prior file and restores the next prompt. The active session codes appear above the prompt. Editing fields alone leaves the active session unchanged. The Dataset tab suppresses communication output. Follow the consent, angle and distance guidance above.

- Static uses one pass of 36 prompts. **Capture** uses the most recent displayed hand. A failed pair remains visible in the invalid count. Repeat the prompt or use **Skip**. The bars count complete samples. The scrollable report lists missing combinations, including skipped targets. **Undo** reverses one saved attempt, including skips.
- Dynamic uses 18 prompts per session. Move an open hand toward screen left or right in the unmirrored image. For Unknown try an unsupported motion, for example moving up. **Start clip** marks the beginning. **End clip** saves a variable-length segment. **Cancel**, leaving the tab, pause or stop discards unsaved frames. Stay within 5–100 frames, keeping one hand and the same detected side visible. A gap over 250 ms, invalid pair or dimension change invalidates the clip. No automatic segmentation runs during conversation.
- Sessions live under `%LOCALAPPDATA%\GestureCommunicator\captures` on Windows and `private/captures` elsewhere. Names take the form `participant-P01/session-S01-Static.jsonl` or `participant-P01/session-S01-Dynamic.jsonl`. **Private export** creates a new JSONL copy at a location you choose. Avoid synchronized folders. Files are sensitive, unencrypted and protected only by local OS access controls. Single writer per session. Remove both originals and derivatives on withdrawal.
- The dynamic schema `gesture.motion/1` stores the same anonymous session, capture, condition, dimension and side metadata, UTC save time, monotonically increasing capture times in milliseconds and parallel frame objects. Each contains raw Image3D, World3D and their quality statuses. A skipped clip contains no frames. Monotonic times measure differences within a clip. They are independent of the UTC save timestamp.

## Comparing sessions

Choose **Models** → **Select files** and select sessions together. Choose Static or Motion. The V2 CSV option always uses the included two-class data. Motion uses the DTW limit alone. In Static mode choose an algorithm or Compare, representation, features and hyperparameters. **Validate** runs grouped validation in another process. The selector displays each matrix with true classes in rows. Scroll down for model comparisons and the local report directory. **Refit + save** requires one static configuration with all five supported poses represented in every training fold. This creates a new development model after evaluation. Keep the exported model private because some estimators store training vectors.

The equivalent offline commands accept paths from either collector.

```powershell
python evaluate_hybrid.py private/P01.S01.jsonl private/P02.S01.jsonl --algorithms logistic --modes image3d --features geometry --plot private/scores.png --report private/scores.json --save-model private/model.joblib
python evaluate_motion.py private/one-motion.jsonl private/two-motion.jsonl --limit 0.25 --report private/motion.json
```

Keep static and dynamic files separate. Hold out entire participants whenever available. Two sessions of one person test repeatability within that person. Make sure each known class occurs across groups. Unknown is never used for fitting. The results are development estimates until a new, held-back cohort completes an independent protocol.
