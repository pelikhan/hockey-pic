# Architecture and ranking pipeline

Hockey Pic Studio is a local, browser-only culling pipeline. It uses dedicated web workers for decoding and metadata work and a serialized WebGPU worker for pose and vision models. The interactive UI stays responsive while games are analyzed.

## Why a layered pipeline

A hockey game can contain 4,000–8,000 frames. Running a vision-language model or full RAW demosaic on every frame wastes I/O and GPU time. The pipeline narrows candidates through cheap technical checks before running expensive semantic and roster analysis.

```mermaid
flowchart LR
  Card["Canon card or folder"] --> L0["Layer 0: scan and pair"]
  L0 --> L1["Layer 1: previews and technical cues"]
  L1 --> L2["Layer 2: pose and player sharpness"]
  L2 --> L3["Layer 3: SigLIP and jersey reads"]
  L3 --> L4["Layer 4: portfolio ranking"]
  L4 --> Save["Ratings and keywords"]
  L4 --> Enhance["Optional enhanced JPEGs"]
```

## Worker stages

### Metrics workers

`MetricsWorkerPool` uses dedicated workers and `OffscreenCanvas` to:

- scan EXIF and fingerprints
- read or decode oriented previews
- measure exposure and motion
- calculate perceptual hashes
- estimate player sharpness after pose detection

The Canon metadata reader records the selected EXIF timestamp's source, original
text, fractional precision, and offset when present. Original, digitized, and
general EXIF dates use only their corresponding subsecond and offset tags.
Dates without an offset are represented on a timezone-independent camera-local
timeline, not converted using the computer's timezone. Legacy cached records
may contain only `captureTimeMs`.

### Inference worker

The serialized `InferenceWorker` runs WebGPU models:

- RTMO for initial pose detection
- ViTPose for eye and player detail
- SigLIP for action, framing, and semantic quality
- Qwen3-VL for team-and-jersey identification

Only one resident inference stage runs at a time.

### Compute worker

The compute worker handles SD-card scanning, burst grouping, live ranking, metadata updates, and optional enhanced JPEG export. It coalesces reranking work while sliders change so the UI remains responsive.

## Pipeline layers

1. **Layer 0 — scan and pairing**
   - Opens a Canon card or local directory through File System Access.
   - Skips AppleDouble files and macOS metadata.
   - Pairs RAW and JPEG originals when both exist.
   - Reads only embedded previews and small headers for standalone RAW files.
   - Fingerprints files and checkpoints partial runs for fast resume.

2. **Layer 1 — preview preparation**
   - Reads and caches 768 px or smaller previews through the shared `PreviewPipelineStore` (in-memory LRU, IndexedDB cache, single-use chunk handoff, and Canon container-safe JPEG fallback).
   - Calculates exposure, motion, and perceptual hashes.
   - Queues every readable, non-rejected photo for pose analysis; the semantic candidate budget does not limit pose coverage.

3. **Layer 2 — pose and framing**
   - Detects players and key points across pipelined chunks coordinated by `PhaseCoordinator` and conserved `PhaseCounter` telemetry.
   - Measures head and eye visibility, pose, movement, framing, and player sharpness.
   - Separates recognized officials from eligible skaters.
   - Groups burst candidates and protects favorites from duplicate limits.

4. **Layer 3 — semantic reranking and player resolution**
   - Waits for Capture, Pose & Eyes, Player Sharp, and Distinct to drain, then completes SigLIP Action scoring and panoramic verification before Florence-2 jersey OCR. OCR feeds provisional ranking and roster coverage checks.
   - Both models require WebGPU. A load failure can trigger one WebGPU retry after freeing other models, never a CPU/WASM model retry. Action retains its pixel estimate when scoring fails. The first failure for each stage is available as a category in the issue draft; raw errors stay local.
   - Uses Qwen for targeted jersey, partial-cue, and captaincy reads on selected candidates, appending upright-rectified jersey/nameplate/sleeve detail strips when skater keypoints indicate torso tilt.
   - Propagates identities idempotently across same-frame teammate exclusion, pan-compensated burst tracklets, and active goalie backfill while counting confirmed and resolved matches toward roster coverage.

5. **Layer 4 — portfolio construction**
   - Scores all ranked photos. A main player cut off by the side of the frame, with a hidden head, or buried behind another player lowers the framing score and the rank, and counts as a defect when choosing a burst's best frame.
   - Reserves framing and roster quota needs.
   - Fills the remaining game selection while respecting burst limits and player coverage.

## Photographic calibration

The defaults were calibrated on real hockey photography and Canon EOS 7D Mark II cards, including 14UAA and 18UC games. The exact models, cards, and equipment are not requirements. Other cameras and lenses can work, but ranking quality will vary with focus, exposure, burst behavior, and rink conditions.

## Research proposals

Experimental ranking ideas are isolated from the live pipeline until they have measured benefits. See:

- [Ranking research and rollout plan](hockey-ranking-plan.md)
- [Distinct burst selection proposal](distinct-bursts.md)

