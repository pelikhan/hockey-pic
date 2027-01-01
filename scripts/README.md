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

### Capture burst timestamps

```sh
node scripts/eval-burst-timestamps.mjs --dir /path/to/game \
  --compare timestamp,adaptive,adaptive-ambiguity --visual-hashes \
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
ordered frames. `cameraMotion` may be `pan`, `static`, or `unknown`. Boundary
metrics use only annotated pairs; pair and exact-burst metrics require complete
annotations. Without labels the report describes policy agreement, not accuracy.
Tune on separate games and reserve whole annotated games for final evaluation.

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

### Partial-identity & burst propagation evaluation

Evaluates partial occluded jersey digit matching, back nameplate OCR matching (including 1-letter privacy roster safety), closed-roster CTC and 2-slot STR decoders, multi-player `AllDifferent` exclusion, pan-compensated multi-player burst tracklets, keypoint-guided multi-ROI extraction + bilinear upright warping, and optional local OpenAI-compatible VLM extraction (`--vlm-url`):

```sh
# Deterministic synthetic suite only (fast, <1s)
node scripts/eval-partial-identity.mjs --synthetic

# Combined synthetic + real golden burst photo suite (outputs privacy-safe aggregates only)
node scripts/eval-partial-identity.mjs \
  --dir /path/to/local/photos \
  --roster rosters/14UAA.csv \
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


