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
