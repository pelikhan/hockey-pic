# Architecture and ranking pipeline

RinkRank is a local, browser-only culling pipeline. It uses dedicated web workers for decoding and metadata work and a serialized WebGPU worker for pose and vision models. The interactive UI stays responsive while games are analyzed.

## Why a layered pipeline

A hockey game can contain 4,000–8,000 frames. The pipeline uses embedded previews where possible and narrows the candidates through technical, pose and focus checks before running Action scoring.

```mermaid
flowchart LR
  Card["Canon card or folder"] --> L0["Layer 0: scan and pair"]
  L0 --> L1["Layer 1: previews and technical cues"]
  L1 --> L2["Layer 2: pose and player sharpness"]
  L2 --> L3["Layer 3: SigLIP and Distinct"]
  L3 --> L4["Layer 4: portfolio ranking"]
  L4 --> Save["Ratings and keywords"]
  L4 --> Enhance["Optional enhanced JPEGs"]
  L4 --> Workspace["Optional photo workspace: JSONL data"]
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

Only one resident inference stage runs at a time.

### Compute worker

The compute worker handles SD-card scanning, burst grouping, live ranking, metadata updates, and optional enhanced JPEG export. It coalesces reranking work while sliders change so the UI remains responsive.

RAW exports use a dedicated compute worker with a lazily loaded FlashRaw WASM decoder, without nested decoder threads. It develops full-resolution sensor pixels, applies the preview-selected normalized crop in that oriented pixel space, and writes JPEGs. Batches containing RAW files export serially; terminating their dedicated worker releases WASM memory. Embedded and paired JPEGs remain review/analysis sources only, never RAW export substitutes.

The Loupe first shows the cached JPEG preview, then swaps in a worker-decoded, full-resolution bitmap for the active photo. RAW pairs use the sensor original for this upgrade too. Each request owns a disposable compute worker, terminated on completion or cancellation to release decoder memory. Navigation and close abort pending work, close transferred bitmaps and clear canvas backing stores; late results are closed rather than displayed. Only a 2400 px JPEG is retained alongside the active bitmap for enhancement controls. Full-resolution images are never put into the preview caches.

## Pipeline layers

1. **Layer 0 — scan and pairing**
   - Opens a Canon card or local directory through File System Access.
   - Skips AppleDouble files and macOS metadata.
   - Pairs RAW and JPEG originals when both exist.
   - Reads only embedded previews and small headers for standalone RAW files.
   - On-demand JPEG previews are extracted, oriented and resized in the compute worker, then cached asynchronously in IndexedDB by source path, size, modification time and requested resolution. Worker requests carry the page pathname to preserve repository-scoped storage on GitHub Pages.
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
   - **Hockey detectors** (off unless `pipelineConfig.hockeyDetectors` lists Hockey-Vision ONNX graphs). After Player Sharp and burst reconstruction, and before jersey reads, Studio releases the pose models, then runs each detector by itself over every posed, sharp, non-rejected photo and releases it before the next one. Detectors use the shared inference worker and its ONNX Runtime WebGPU device with CPU fallback disabled. Studio saves normalized boxes on the photo as `hockeyDetections`, reuses them while the graph URL and result version match, and never exports them. Ranking uses them whenever they exist: a confident puck on or within one subject-box size of the main player adds up to 3 points, and a confident goalie who is not the main subject adds 2, both only on sharp photos with a player that are not opponent-dominant. A frame where the player detector sees only officials, one of them on the main subject, is scored and excluded from automatic picks like a photo without a player, unless the operator picked or tagged it. If a detector cannot load or run, Studio stops that detector, restarts the inference worker and continues. When detectors are configured, the progress funnel shows a **Hockey detectors** card between Player Sharp and Action. It shows which detector is running and how many photos it has checked, then how many photos got the puck or goalie bonus. The card is not a gallery filter, because the step never removes photos.
   - **Read jerseys in bursts** (always on). After Player Sharp and burst reconstruction, and before Action, it tracks skaters within each burst. It reads the back numbers of legible, away-facing players with a small local WebGPU text reader, and learns a per-game, per-team list of observed numbers from confident reads that agree. The first time it sees a number, it needs two agreeing reads in one track or the same number in three tracks. Numbers entered by the operator count right away. It abstains on weak, partial or conflicting reads and keeps rejected photos as evidence. It saves suggestions on the photo but never changes ranking, export or manual assignments. The reader runs alone on the GPU and is unloaded before Action loads. If the model cannot load or the reader times out, Studio stops new jersey reads for that run, keeps cached and completed reads, and continues to Action on a fresh worker. There is no CPU fallback.

4. **Layer 3 — Action, panoramic verification, and Distinct**
   - Completes SigLIP Action scoring and panoramic verification after Capture, Pose & Eyes, and Player Sharp, then selects distinct frames for portfolio ranking.
   - Action requires WebGPU. A model load failure can trigger one WebGPU retry after freeing other models, never a CPU/WASM model retry. Action retains its pixel estimate when scoring fails. The first Action failure is available as a category in the issue draft; raw errors stay local.

5. **Layer 4 — portfolio construction**
   - Scores all ranked photos. A main player cut off by the side of the frame, with a hidden head, or buried behind another player lowers the framing score and the rank, and counts as a defect when choosing a burst's best frame.
   - Uses the built-in organization and the per-game jersey color to prioritize its photos. Manual assignments and saved matches remain available without a roster. New runs do not use image-based player identification for ranking or propagate identities to other photos.
   - Fills the game selection while respecting burst limits.

## Photographic calibration

The defaults were calibrated on real hockey photography and Canon EOS 7D Mark II cards, including 14UAA and 18UC games. The exact models, cards, and equipment are not requirements. Other cameras and lenses can work, but ranking quality will vary with focus, exposure, burst behavior, and rink conditions.

## Research proposals

Experimental ranking ideas are isolated from the live pipeline until they have measured benefits. See:

- [Ranking research and rollout plan](hockey-ranking-plan.md)
- [Distinct burst selection proposal](distinct-bursts.md)

