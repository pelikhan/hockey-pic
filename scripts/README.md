# OneDrive photo transfer scripts

## Download a shared photo collection

On macOS with Node.js 22.18+ and Google Chrome, install the npm dependencies and pass the original anonymous SharePoint sharing URL and a destination outside the repository:

```sh
npm ci
node scripts/download-onedrive-photos.mjs 'SHARE_URL' /path/to/local/photos
```

The script opens a temporary Chrome Incognito profile, prompts for the share password without echoing it, and downloads each nonempty top-level folder separately. It extracts photos while preserving subfolders and skips existing destination folders without overwriting them. Use a fresh destination to fetch updated copies of previously downloaded folders. Add `--folder 'EXACT FOLDER NAME'` to retrieve just one folder.

## Upload from Enhance output

With Node.js 22.18+, pass the Enhance output folder (or another photo folder), the Microsoft Graph ID of the destination drive, and the destination folder's `driveItem.id`:

```sh
node scripts/upload-photos.mjs \
  --source "/path/to/enhanced photos" --drive-id "DRIVE_ID" --folder-id "FOLDER_ID" --dry-run
```

To find the IDs, use [Graph Explorer](https://developer.microsoft.com/graph/graph-explorer) while signed in. Start with `GET /me/drive` for OneDrive or `GET /sites/{site-id}/drives` for SharePoint, then use `GET /drives/{drive-id}/root:/path/to/folder` for the folder (`GET /drives/{drive-id}/root` for the drive root).

Dry-run lists eligible files and sizes without a token or network access. For a live upload, make a fresh Microsoft Graph access token available in the `MS_GRAPH_ACCESS_TOKEN` environment variable from your approved OAuth client or secret manager, then omit `--dry-run`. For delegated access use `Files.ReadWrite` where sufficient; shared libraries can require a broader permission such as `Files.ReadWrite.All` as well as edit access for the signed-in account. An anonymous read link does not grant upload rights. Do not put the token on the command line or in shell history, and unset it after use.

The uploader selects visible, top-level regular image files by extension, ignores subfolders and symlinks, and stops on errors or same-name conflicts without overwriting files. After an interruption, check the destination and retry with only the missing files.

Run the offline script tests with `node --test scripts/*.test.mjs`.

---

## Offline pipeline & pose evaluation scripts

See [`specs/pipeline-and-eval.md`](../specs/pipeline-and-eval.md) for the full 4-tier evaluation strategy and promotion gates. Both evaluation scripts run directly against the live TypeScript modules in `src/lib/` on Node.js 22.18+ (zero extra runner required) and print aggregate Markdown tables without exposing private filenames or paths.

### Hockey-specific model evaluation

[`evaluation/hockey-models.json`](../evaluation/hockey-models.json) pins verified checkpoints and records tensor contracts and hardware measurements. Null metrics mean **not measured**, not zero.

`src/lib/hockeyDetector.ts` letterboxes previews like Ultralytics and decodes Hockey-Vision's YOLO26 one-to-one outputs with the same TopK selection order. It does not apply NMS; the one-to-one head is NMS-free. Studio runs these graphs in the optional `hockey_detect` phase when `pipelineConfig.hockeyDetectors` lists `{ id, url }` entries for exported graphs (see [architecture](../docs/architecture.md)). The unit tests in `tests/hockeyDetector.test.ts` do not replace native candidate parity or labeled-photo accuracy evaluation.

Generate the comparison, or benchmark local ONNX graphs in installed Chrome:

```sh
node scripts/hockey-model-report.mjs
node scripts/hockey-model-report.mjs --format json
node scripts/bench-hockey-onnx.mjs /private/models/jerseynet.onnx --out /private/jerseynet-browser.json
```

The benchmark uses the lockfile's ONNX Runtime Web version, a loopback-only server, a fresh page per provider, and synthetic FP32 input tensors. It records actual GPU dispatches and node placement with CPU fallback disabled, then compares against four-thread WASM. If strict WebGPU fails, the separate relaxed run is diagnostic only. Raw tensor parity and timings do **not** measure model accuracy or decoder cost. If app dependencies cannot be installed, `--node-modules` can point to an isolated install of the same pinned `onnxruntime-web` and `playwright-core`.

To reproduce an export, download the manifest's `checkpoint` from `<sourceUrl>/resolve/<revision>/<checkpoint>` to a local directory outside the repo. Use a Python 3.12 virtual environment with `torch==2.10.0`, `torchvision==0.25.0`, `ultralytics==8.4.0`, `ultralytics-thop==2.0.18`, `onnx==1.20.1`, and `onnxruntime==1.24.2`:

```sh
YOLO_AUTOINSTALL=false python scripts/export-hockey-onnx.py \
  --directory /private/models --out /private/export.json \
  hockey-vision-puck hockey-vision-player hockey-vision-jersey-digits \
  hockey-vision-rink hockey-vision-faceoff-dots hockeyorient hockeyai hockeyrink
node scripts/bench-hockey-onnx.mjs /private/models/hockey-vision-puck.onnx --out /private/puck-browser.json
```

The exporter verifies source SHA-256 before loading a checkpoint, then checks graph operators and native/ONNX parity. A PyTorch checkpoint can execute code when loaded; do not run the exporter on untrusted weights. OSNet native comparison also needs the original checkpoint named in its [ONNX card](https://huggingface.co/mprib/osnet-ain-x1-0-msmt17-onnx) and [`osnet_ain.py` from Torchreid `f8cd150`](https://github.com/KaiyangZhou/deep-person-reid/blob/f8cd150/torchreid/models/osnet_ain.py) in that directory; both are checksum-checked. JerseyNet's published ONNX can be benchmarked as-is, but no matching native checkpoint was located. Keep model binaries, private photos and annotations out of the repo.

### Action burst inference strategy evaluation

```sh
# Fast deterministic synthetic multi-game regression evaluation
node scripts/eval-burst-inference.mjs --synthetic --out /tmp/burst-eval-synth

# Real Chrome WebGPU hardware benchmark (cold + warm runs)
node scripts/eval-burst-inference.mjs --webgpu-bench --bench-frames 24 --out /tmp/burst-eval-webgpu

# Paired evaluation over complete local game bursts (with evidence caching)
node scripts/eval-burst-inference.mjs \
  --dir /path/to/local/game-photos \
  --max-files 90 \
  --cache /tmp/burst-eval-cache \
  --out /tmp/burst-eval-report
```

Evaluates interchangeable SigLIP-2 Action burst inference strategies (`individual`,
`batched-2/4/8`, `player-crop`, `mosaic-2x2`, `mosaic-player-2x2`,
`mosaic-player-3x3`, `mosaic-overlap`, and `mosaic-adaptive-10/20/30/50`) using
production burst reconstruction, pose detections, SigLIP-2 prompts, and
portfolio ranking. Outputs privacy-safe JSON and Markdown reports (anonymized
game/burst IDs only, never file paths or player details) with stratified
metrics, paired game-level bootstrap 95% confidence intervals, Pareto frontier,
representative failure analysis, and promotion-gate verdicts.

### Capture burst timestamps

```sh
node scripts/eval-burst-timestamps.mjs --dir /path/to/game \
  --compare timestamp,adaptive,adaptive-ambiguity --gaps 800,1000 --visual-hashes \
  --labels /private/boundaries.json --out /private/results
```

The script reads JPEG and Canon RAW headers and pairs matching RAW/JPEG stems.
It never modifies source photos. `--visual-hashes` decodes previews for ambiguous
boundary comparisons; without it the report explicitly records that hashes were
not computed. The results directory must be outside the game and the report is
never overwritten. Omit `--out` to print aggregate JSON instead.

Labels are a local JSON array such as
`[{"previous":"DCIM/IMG_0001.JPG","current":"DCIM/IMG_0002.JPG","sameBurst":true,"cameraMotion":"pan"}]`.
Paths are relative to the game, and each annotation must identify adjacent
ordered frames. `cameraMotion` may be `pan`, `static`, or `unknown`. An optional
`source` (for example `visual` for pairs judged from the pictures or `physical`
for pairs decided by timing alone) adds a `labelSource:` stratum. Each policy
also reports `interval:` strata by the gap between frames. Boundary metrics use
only annotated pairs; pair and exact-burst metrics require complete annotations.
Without labels the report describes policy agreement, not accuracy. Tune on
separate games and reserve whole annotated games for final evaluation.

`--gaps 600,800,1000` adds `timestamp@<ms>` policies that use a fixed gap
instead of the configured `burstGapMs`, for threshold sweeps.

**Labelling convention.** A burst is one tracked play, not one press of the
shutter. Operators often hold the shutter half way to keep AI Servo tracking and
fire single frames or short taps. Continuous drive gives about 100 ms gaps;
taps during a held half-press give 200–1000 ms gaps that still belong to the
same play. Mark `sameBurst: false` only when the photographer moved to another
subject or the action cut. Gaps that are physically unambiguous (at or below one
continuous-drive interval, or several seconds) can be labelled from timing; judge
everything in between from the pictures.

**Results.** The default `burstGapMs` was raised from 450 to 800 ms on this
evidence. Canon EOS 7D Mark II JPEGs, 1/100 s subseconds, 10 fps.

*Tuning game* — one complete 2,056-frame game: all 681 boundaries between
120 ms and 3 s labelled from the pictures, the rest from timing.

| Policy | Bursts | Boundary F1 | Visual-only F1 | Frame-pair F1 | Exact bursts |
|---|---:|---:|---:|---:|---:|
| `timestamp@450` (old default) | 461 | 0.77 | 0.54 | 0.78 | 0.61 |
| `adaptive` (≈250 ms) | 747 | 0.58 | 0.34 | 0.50 | 0.42 |
| `timestamp@800` (default) | 324 | 0.88 | 0.70 | 0.90 | 0.70 |
| `timestamp@1000` | 301 | 0.88 | 0.69 | 0.91 | 0.69 |

*Held-out check* — a separate 9,999-frame card covering four sessions: a random
sample (seed 101) of 96 boundaries between 120 ms and 3 s, 13 of them splits.
Partial labels, so only the visual stratum is meaningful:

| Policy | Visual precision | Visual recall | Visual F1 | False-split rate |
|---|---:|---:|---:|---:|
| `timestamp@450` | 0.34 | 1.00 | 0.51 | 0.30 |
| `adaptive` | 0.17 | 1.00 | 0.29 | 0.76 |
| `timestamp@800` | 0.73 | 0.85 | 0.79 | 0.05 |
| `timestamp@1000` | 0.85 | 0.85 | 0.85 | 0.02 |

The adaptive cadence cap splits tracked plays at nearly every half-press tap.
Longer gaps merge more frames per burst, so fewer survive the per-burst limit;
watch gallery yield when changing the gap again.

### Building burst-boundary labels

```sh
node scripts/burst-labels.mjs pairs --dir /path/to/game --out /private/pairs.json
python3 scripts/burst-contact-sheets.py --dir /path/to/game --pairs /private/pairs.json \
  --min 120 --max 3000 [--sample 96 --seed 1] --out /private/sheets
node scripts/burst-labels.mjs build --pairs /private/pairs.json \
  --visual /private/labels.txt --out /private/boundaries.json [--partial]
```

`pairs` lists adjacent frames in capture order with their gap and prints a gap
histogram. The contact-sheet renderer (Pillow) shows each ambiguous pair with
its index and gap; write one `<index> S` (same play) or `<index> D` (different
play) line per pair, `#` for comments. `build` labels the remaining pairs from
timing (`--same-max 120` ms same burst, `--split-min 3000` ms split) and fails if
an ambiguous pair is unlabelled unless `--partial` leaves it out. Outputs are
never overwritten and must stay outside the repository; the Canon EOS 7D Mark II
records no usable in-camera burst sequence number, so labels cannot come from
the MakerNote.

### Pose model, Stage-2 ViTPose calibration & dtype parity benchmark

```sh
node scripts/eval-pose-models.mjs \
  --dir /path/to/local/photos \
  --limit 120 \
  --models Xenova/yolov8n-pose,Xenova/RTMO-l \
  --refine onnx-community/vitpose-plus-base-ONNX \
  --refine-modes none,calibrated,uncalibrated
```

Test `fp16` vs `fp32` vs `q8` quantization parity on any pose model:

```sh
node scripts/eval-pose-models.mjs \
  --dir /path/to/local/photos \
  --limit 40 \
  --models Xenova/RTMO-l \
  --dtypes fp16,fp32,q8
```

### End-to-end Layer 1–4 ranking & funnel evaluation

```sh
node scripts/eval-ranking.mjs \
  --dir /path/to/local/photos \
  --limit 200 \
  --siglip
```

Pass `--refine none` to compare Stage-1 pose alone, `--min-sharpness <n>` to sweep blur gates, or `--json /tmp/report.json` to save aggregate metrics outside the repository.

Pass `--hockey-vision <dir>` with a folder containing `hockey-vision-puck.onnx` and `hockey-vision-player.onnx` from `scripts/export-hockey-onnx.py` to run both detectors on the CPU and rank every sample twice, with and without their evidence. The paired table reports detector latency, bonus counts, score deltas, rank shifts and selection changes. These numbers describe the effect on the sample; they don't measure accuracy. The script prints per-photo stage timings to stderr. Transformers.js downloads the pose models on first use without showing progress, so a first run can look stalled.

### Off-balance evaluation

```sh
node scripts/eval-off-balance.mjs --dir /path/to/photos --limit 120 --json /tmp/balance.json
node scripts/eval-off-balance.mjs --dir /path/to/photos --refine none --limit 120
node scripts/eval-off-balance.mjs --dir /path/to/photos --pose-only --rtmo-onnx /path/to/l.onnx
```

The first command runs the studio's pose, refinement and SigLIP models on a stratified sample of JPEG, PNG or WebP photos. It reports pose cues before contact screening, frames withheld for review, per-gate rejection/withhold counts, SigLIP balance score distributions (`lossOfControl`, `injury`, `foul`), framing breakdowns, and matches after scene and focus checks. Pass `--pose-model <id>`, `--refine <id|none>`, or `--min-sharpness <n>` to compare models or gates. It evaluates individual pictures, not burst selection or later jersey reads. Missing model evidence stops the run rather than counting pixel estimates as detections.

`--pose-only` measures candidates only, **not** injury/foul screening or gallery matches. `--rtmo-onnx` uses a local 640x640 OpenMMLab RTMO export with `dets` and `keypoints` outputs instead of downloading the pose models; this skips ViTPose refinement.

For precision and recall on manually reviewed pictures, add `--labels /path/to/labels.json` or `--exif-labels` (to read labels written directly into JPEG EXIF `UserComment` by Labelling Mode). Map slash-separated paths relative to `--dir` to `off_balance` (clear, non-contact loss of control), `controlled`, or `unsafe` (possible injury or foul). Only labeled samples count toward these metrics. `unsafeMatches` counts unsafe examples detected at the evaluated stage. Without labels, counts describe the sample, not accuracy. Keep pictures and labels outside the repository; reports contain aggregates only.

Labeled reports also include precision, recall, and unsafe-match counts by detected framing and pose cue (`no_candidate` captures missed pose cues). Run calibration and held-out evaluation as separate invocations against separately selected game folders; the script does not infer game boundaries or burst membership from filenames.

### Synthetic auto-crop, panoramic crop & panoramic action benchmarks

```sh
node scripts/eval-auto-crop.ts
node scripts/eval-panoramic-crop.mjs --synthetic
node scripts/eval-panoramic-action.mjs --synthetic
```

### Studio Burst Player Identification phase

Runs the Studio phase **Read jerseys in bursts** (always on in Studio) on a real photo folder on the GPU. It uses the same RTMO pose, burst grouping, tracklets, read selection, jersey reader and game-roster learning as Studio. Pose runs without ViTPose refinement because ViTPose needs a browser WebGPU adapter.

```sh
node scripts/eval-burst-identity-phase.mjs --dir tests/fixtures/ai-card --cache /tmp/bpi-cache
node scripts/eval-burst-identity-phase.mjs --dir /private/photos --cache /tmp/bpi-cache --json /private/bpi.json
```

`--device` accepts only GPU providers: `webgpu` (the default), `coreml`, `cuda` and `dml`. CPU is refused. The report contains only aggregates:
- tracklets, photos read, crops and confident crops
- learned numbers, suggestions, conflicts and abstentions
- cold and warm phase timings

When Labelling Mode EXIF jersey labels are present, it also reports suggestion precision and coverage against those labels. Set `BPI_DEBUG_READS=1` to print raw reads, but only on synthetic photos. The AI test card checks that the phase runs and abstains safely. It does not measure real jersey accuracy.

### Partial-identity & burst propagation evaluation

The identity evaluators are offline research tools, not part of Studio. For real photos, pass your own local roster CSV with `--roster`.

#### Away-facing player replay

Replay the current geometry tracker and legacy propagation against locally labeled bursts:

```sh
node scripts/eval-burst-identity.mjs --input /private/labeled-bursts.json > /private/identity-report.json
```

The input is an array of bursts; each burst is an array of frames in capture order. `timeMs` is the capture timestamp or elapsed milliseconds within the burst. `orientation` is the primary pose's `away`, `frontal`, `three_quarter`, or `profile` value. The first entry in `players` is the primary; leave the array empty for a missed frame. Include other detected skaters, even when unlabeled, in the same order as their saved secondary reads.

```json
[
  [
    {"timeMs":0,"orientation":"profile","players":[{"box":{"x1":0.3,"y1":0.2,"x2":0.5,"y2":0.8},"playerId":"a","read":"14"}]},
    {"timeMs":100,"orientation":"away","players":[{"box":{"x1":0.31,"y1":0.2,"x2":0.51,"y2":0.8},"playerId":"a","jersey":"14"}]}
  ]
]
```

Boxes use normalized oriented-image coordinates. `playerId` is burst-local ground truth (`null` if unknown), `jersey` is optional held-out jersey truth, and `read` is optional direct evidence supplied to the replay. Do not copy truth into `read`. The evaluator masks direct primary reads on **all** away frames and builds its roster from the remaining input reads only. It models a single team, uses no images or neural inference, and does not replay per-read confidence or partial cues.

The report contains only aggregates: pairwise same-tracklet precision and recall over labeled detections, and precision, recall, coverage, wrong assignments and abstentions for away-facing primaries. Unknown labels are counted separately; a metric with no denominator is `null`. This measures association and backfill from supplied reads, not OCR, production Studio accuracy, or end-to-end performance.

#### Partial-evidence stress suite

Evaluates partial occluded jersey digit matching, back nameplate OCR matching (including 1-letter privacy roster safety), closed-roster CTC and 2-slot STR decoders, multi-player `AllDifferent` exclusion, pan-compensated multi-player burst tracklets, keypoint-guided multi-ROI extraction + bilinear upright warping, and optional local OpenAI-compatible VLM extraction (`--vlm-url`):

```sh
# Deterministic synthetic suite only (fast, <1s)
node scripts/eval-partial-identity.mjs --synthetic

# Combined synthetic + real golden burst photo suite (outputs privacy-safe aggregates only)
node scripts/eval-partial-identity.mjs \
  --dir /path/to/local/photos \
  --roster /path/to/local/roster.csv \
  --limit 200 \
  --sampling bursts \
  --synthetic \
  --json /tmp/eval-partial-identity.json
```

Pass `--refine onnx-community/vitpose-plus-base-ONNX` to compare Stage-2 ViTPose ROI/keypoint quality against Stage-1 RTMO alone, or `--sampling stratified` to spread samples across all folders.

### Reading EXIF eval labels created in Labelling Mode

Human annotations created in the web app's **Labelling Mode** are written losslessly to each JPEG's standard EXIF `UserComment` tag (`0x9286`, `ASCII\0\0\0` + `hockey-pic-eval-label/v1` JSON) without modifying camera EXIF tags or image scan bytes.

```sh
# Privacy-safe aggregate summary (no filenames or private paths)
node scripts/read-eval-labels.mjs --dir /path/to/eval-suite

# Export structured JSON or JSONL outside the repository
node scripts/read-eval-labels.mjs --dir /path/to/eval-suite --json --out /tmp/eval-labels.json
node scripts/read-eval-labels.mjs --dir /path/to/eval-suite --jsonl --out /tmp/eval-labels.jsonl

# Export off-balance eval label map directly
node scripts/read-eval-labels.mjs --dir /path/to/eval-suite --format off-balance --out /tmp/off-balance-labels.json
```

Scripts can also import `readExifEvalLabel` and `loadEvalLabelsFromDir` from `scripts/eval-lib.mjs` directly.


