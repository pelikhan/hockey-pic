# RinkRank — Current Pipeline & Evaluation Specification

Authoritative technical specification of the live 5-layer browser pipeline and multi-tier evaluation strategy for `pelikhan/hockey-pic`.

- **Companion specs & research:**
  - [Pose Detection Model Upgrade Specification](pose-model-upgrade.md) — ONNX model candidates, decoder contracts, and M5 GPU benchmarks.
  - [Photo Ranking Research](../docs/hockey-photo-ranking.md) — hockey photojournalism research and domain citations.
  - [Decisive-Frame Design Plan](../docs/hockey-ranking-plan.md) — burst-replay and complete-game blind evaluation methodology.
  - [Distinct Burst Moments Spec](../docs/distinct-bursts.md) — how burst deduplication preserves distinct moments within a burst.
  - [Scripts README](../scripts/README.md) — CLI usage for offline evaluation and photo transfer scripts.

---

## 1. System Architecture & Stage Order

RinkRank runs 100% locally in **Google Chrome / Microsoft Edge (124+)** using **WebGPU**, **Dedicated Web Workers**, **OffscreenCanvas**, **File System Access API**, and **IndexedDB** (namespaced per repository origin). Photos, roster edits, and local learning libraries never leave the user's machine.

### 1.1 Worker Topology & GPU Residency

| Worker | Concurrency | Responsibilities |
|---|---|---|
| **`MetricsWorkerPool`** | 2–4 parallel Dedicated Workers (max 2 files in flight/worker) | Canon CR2/CR3/JPG zero-copy slicing, oriented `768 px` / `320 px` preview rendering, ice exposure, optical motion, foreground-occlusion estimation, 64-bit `dHash`, and post-pose **Player Sharpness** (`measure_player_sharpness`). |
| **`InferenceWorker`** | Serialized single GPU worker | WebGPU vision models, **strictly one active stage resident at a time**: Layer 2 Pose (`Xenova/RTMO-l` + GPU-only `onnx-community/vitpose-plus-base-ONNX`), Layer 3A SigLIP-2 (`onnx-community/siglip2-base-patch16-256-ONNX`), and Layer 3B Qwen3-VL-2B (`onnx-community/Qwen3-VL-2B-Instruct-ONNX`). Switching stages explicitly disposes prior sessions (including ViTPose) before loading the next model so GPU memory stays within a 24 GB unified-memory budget. Downloaded Hugging Face weights are persisted in a scoped IndexedDB cache (`src/lib/modelCache.ts` via `configureTransformersEnv`). |
| **`ComputeWorker`** | Single Dedicated Worker | 14,000+ file SD card scanning, game-session splitting, burst clustering (`assignBursts`), live Layer 4 scoring/re-ranking (coalesced `<20 ms` slider updates), lossless in-place XMP JPEG write-back, and optional `Enhance picks` export. |

### 1.2 Current 5-Layer Funnel Order

```mermaid
flowchart LR
  L0["Layer 0: SD Scanner\nCR2/CR3/JPG Pairing\nSession Split & Fingerprints"]
  --> L1["Layer 1: Capture Previews\n768px/320px Oriented Previews\nExposure, Motion, Occlusion, dHash"]
  --> L2P["Layer 2A: WebGPU Pose\nRTMO-l + GPU ViTPose-Base\nFocus-Aware Subject & Kinematics"]
  --> L2S["Layer 2B: Player Sharp\nOverlapped Worker Pool\nHead/Eye/Torso Acuity & Blur Gate"]
  --> BG["Grouping Bursts\nassignBursts by Player Focus\nTemporal Slot-2 Spacing"]
  --> L3A["Layer 3A: SigLIP-2 v2\n3 Base + 4 Moment Contrast Axes\n10% Action-Cue Reserve"]
  --> L3B["Layer 3B: Qwen3-VL-2B\nProvisional Picks & Roster Recovery\nTeam + Jersey Only (No Face ID)"]
  --> L4["Layer 4: Portfolio Ranker\nShot-Type Weights & Blur Gate\nPass 1/2/3 200-Photo Optimizer"]
```

Key architectural invariants:
Capture burst reconstruction is separate from semantic segments and distinct
survivor selection. Precise camera timestamps use consecutive capture gaps;
ambiguous boundaries may use filename and visual evidence. Timestamp and
experimental adaptive modes share one implementation, and final grouping is
reconciled after capture metadata arrives. The local timestamp evaluator reports
agreement without labels and accuracy only against annotated boundaries; use
held-out complete games to judge promotion. See the scripts README for its
annotation format and limitations.

1. **No Layer 1 frame-sharpness rejection:** Layer 1 prepares previews, exposure, motion, occlusion, and `dHash`, and does **not** reject frames for blur or deduplicate bursts before pose detection. Every frame up to the Layer 2 cap gets real player-focused measurement before blur gating and burst survivor selection.
2. **Overlapped pose, player sharpness and Distinct:** `pipelineController.ts` hands each posed preview to `MetricsWorkerPool` for `measure_player_sharpness` while WebGPU runs pose on the next frame. Distinct processes ready capture-time windows of about 10 seconds, cutting only at gaps larger than `burstGapMs`. `grouping_bursts` finishes the last window and reconciles late edits or overlapping EXIF times before ranking and action scoring.
3. **Manual decisions always win:** Operator picks (`pick`), rejections (`reject`), manual jersey/player assignments, and verified roster coverage rules are never overwritten by automatic gates, burst deduplication, or personalized learning adjustments.
4. **Explicit fallbacks, never silent fabrication:** If a vision model fails to load or decode, `fallbackReason` / `siglipFallbackReason` is recorded and missing evidence is never treated as observed pose keypoints or semantic moments.

---

## 2. Stage-by-Stage Technical Specification

### 2.1 Layer 0 — Canon Container & SD Card Scanner (`src/lib/sdScanner.ts`, `src/lib/canonContainer.ts`)

- Skips macOS AppleDouble stubs (`._*`), hidden files, and `EOSMISC/*.CTG` catalogs.
- Pairs `IMG_xxxx.CR3`/`.CR2` + `IMG_xxxx.JPG` into one logical `PhotoRecord` (`stemKey` scoped per DCIM folder so Canon `9999 → 0001` rollovers never collide).
- Slices only ISOBMFF (`moov`/`CMT1`/`CMT2`/`PRVW`) or TIFF IFD0 headers + camera-rendered embedded JPEG previews (~1–2 MB vs ~35 MB RAW).
- Splits multi-game cards into sessions by capture-time gaps; fingerprints each asset from an 8 KB head/tail slice for instant IndexedDB resume.

### 2.2 Layer 1 — Preview Preparation & Technical Signals (`src/lib/imageMetrics.ts`, `src/pipeline/recoveryPlanner.ts`)

- Produces oriented `768 px` analysis previews and `320 px` gallery thumbnails.
- **Pause capture** stops dispatching new reads for this run. In-flight reads finish, partial windows flush and unused pose quota from deferred windows is redistributed to already-captured photos, and cached and newly captured photos proceed through ranking. Unread records stay in the session so **Resume capture** can reuse those results on the next run. If requested during analysis, resumption waits for the current run to finish.
- Computes:
  - `exposureScore` (`0..100`, ice-aware clipping/underexposure check),
  - `opticalMotionScore` (`0..100`, panning/ice-spray motion and shutter cues),
  - `foregroundOcclusionPenalty` (`0..18` pts, ramping linearly from 15% to 40% soft dark foreground intrusion at frame sides/bottom),
  - `technicalQuality` (exposure/motion summary without frame-sharpness bias),
  - 64-bit perceptual `dHash`.
- **`selectLayer2Candidates(photos, candidateCap)`:** Excludes manual rejects and preview-less items, places manual picks first, then orders burst-agnostically by `0.75 * technicalQuality + 0.25 * opticalMotionScore`.

### 2.3 Layer 2A — WebGPU Two-Stage Pose Estimation (`src/lib/inferenceStack.ts`, `src/lib/poseScoring.ts`, `src/lib/vitposeRefinement.ts`)

#### Default Models & Runtime Fallback

| Stage | Default Model ID | License | COCO AP (Occlusion) | Execution Policy |
|---|---|---|---|---|
| **Stage 1** | `Xenova/RTMO-l` | Apache-2.0 | `74.8` (`83.8` CrowdPose) | WebGPU `fp16` → WebGPU `fp32` → WASM `q8` → WASM `fp32` |
| **Stage 2** | `onnx-community/vitpose-plus-base-ONNX` | Apache-2.0 | `77.0` (`82.6` OCHuman) | **GPU-only** (`gpuOnly: true`): WebGPU `fp16` → WebGPU `fp32`; skipped cleanly on WASM-only devices or when `poseRefinementModelId === null` |

- **Unified output decoding (`decodePoseModelOutputs`):** Supports three ONNX pose contracts automatically:
  1. **RTMO** (`{ dets: [B, N, 5], keypoints: [B, N, 17, 3] }`) via `postProcessRtmoPoseOutput`.
  2. **NMS-free YOLO26** (`[B, 300, 57]`, `[x1, y1, x2, y2, score, cls, 17×(kx, ky, kc)]`) via `postProcessYolo26End2EndPoseOutput`, including automatic detection & rescaling of `onnx-community/yolo26*-pose-ONNX`'s `1/640`-scaled keypoint confidence bug.
  3. **YOLOv8-pose** (`[B, 56, 8400]` / `[B, 56, 34000]`) via `postProcessYoloPoseOutput` + JS NMS.
- **Stage-2 ViTPose Top-Down Refinement (`refineDetectionsWithVitPose`):**
  - Selects top **`maxDetections = 2`** prominent skaters (so the primary player is covered even when a striped referee is largest in frame).
  - Bypasses `@huggingface/transformers@4.3.2`'s broken `VitPoseImageProcessor`: computes a `1.25×` padded `3:4` (`192×256`) pixel-aligned crop (`computeVitPoseCropBox`), crops with `cropRawImagePixelRect`, and decodes `[1, 17, 64, 48]` heatmaps via argmax + quarter-pixel neighbor refinement (`decodeVitPoseHeatmaps`).
  - **Calibrated front-face occlusion guard (`mergeRefinedKeypoints`, `FRONT_FACE_VISIBILITY_FLOOR = 0.12`):** ViTPose's Gaussian heatmaps emit `0.42–0.93` peaks even on backs of helmets, whereas Stage-1 `RTMO-l` emits calibrated visibility (`0.00–0.02` when facing away). For facial keypoints `k ∈ {0: nose, 1: left_eye, 2: right_eye}`, when `orig.score < 0.12`, Stage-1's occluded keypoint is preserved verbatim. Body keypoints (`5..16`), ears (`3..4`), and visible front-face points (`orig.score >= 0.12`) adopt ViTPose's subpixel peak coordinates.

#### Subject Selection, Referee Filtering & Pose Kinematics (`evaluatePoseAndFraming`)

- **Referee filtering:** Tests each detected torso for repeated vertical black-and-white stripes before picking the primary skater; official-only frames yield `playerCount: 0` (`no_subject`) without blocking manual picks.
- **Focus-aware `selectPrimarySubject`:** Scores local pixel acuity across the top geometric candidates so an in-focus skater beats a larger, soft foreground passer-by while preserving geometric priority when candidates are comparably sharp.
- **Outputs:** `faceOrientation` (`frontal` / `three_quarter` / `profile` / `away` / `unknown`), `eyesVisible`, `faceEyeScore`, `poseMovementScore`, `poseArchetype` (`flying`, `celebration`, `goalie_save`, `collision`, `falling`, `shooting_reach`, `skating_stride`, `portrait_upper`, `gliding_upright`, `unknown`), `poseScores`, `poseAestheticScore`, `framingType` (`portrait_closeup`, `three_quarter`, `whole_body`, `wide_crowd`, `no_subject`), `framingScore`, `jerseyColor`, and `playerExposureScore`.

### 2.4 Layer 2B — Shot-Type-Aware Player Sharpness (`evaluatePlayerSharpnessOnRgba`)

Measures framed player sharpness on the `768 px` preview across head/helmet, visible eye neighborhoods (when large enough), and torso/jersey regions separately (`headSharpnessScore`, `eyeDetailScore`, `torsoSharpnessScore`, `subjectFocusRatio`, `playerFocusQuality`):

- **`portrait_closeup`:** Head/eye sharpness receives `0.56–0.64` weight; blurry faces (`headScore < 48`) cannot hide behind sharp jerseys; shallow-DOF `f/2.8` shoulder bokeh (`torso >= 30`) keeps portrait headroom while preserving the wire-cage guard (`torso < 30`).
- **`whole_body` & `three_quarter`:** Whole-body sharpness weighting is preserved so full-ice skating and shooting frames are judged on total player crispness rather than close-up eye texture alone.
- **`back_focused` classification:** Flags frames whose background is markedly sharper than the detected player; aligned in Layer 4 with `backFocusGate = Math.max(50, minSharpnessGate + 6)`.

### 2.5 Burst Grouping & Temporal Spacing (`assignBursts` in `src/lib/sdScanner.ts`)

- Groups photos into bursts using `burstGapMs = 800` and perceptual `dHash` split distance `burstHashSplitDistance = 28`.
- **Capture burst = one tracked play.** Operators hold the shutter half way to keep AI Servo tracking and fire single frames or short taps. Continuous drive gives about 100 ms gaps; taps during a held half-press give 200–1000 ms gaps that belong to the same play. The 800 ms default keeps those taps together (raised from 450 ms after the Tier 3b labels below). Stored settings still carrying the old 450 ms default migrate to 800 ms on load.
- Ranks eligible posed, non-blurry frames within each sub-burst by `measuredPlayerSharpness` descending, then posed flag, then `technicalQuality`.
- **Temporal slot-2 spacing:** When `maxSurvivorsPerSubBurst >= 2` (default `2`) and a sub-burst has `>= 3` sharp frames, slot 1 stays the sharpest leader; if slot 2 is immediately adjacent (`|idx2 - idx1| <= 1`), the best non-adjacent sharp frame (`|candIdx - idx1| >= 2`) within **5 player-focus points** of slot 2 is promoted into slot 2 so downstream SigLIP sees temporally distinct moments from the burst.
- Frames beyond `maxSurvivorsPerSubBurst` are marked `burst_duplicate` unless pinned (`operatorDecision === "pick"`).

### 2.6 Layer 3 — Semantic Reranking & Roster Identification

#### Stage 3A: Pre-SigLIP Selection & SigLIP-2 v2 (`selectPreSiglipCandidates`, `runSiglipInference`)

- **`computePreSemanticPriority`:** Player-sharpness-first priority (`0.36 * playerSharpness + 0.26 * faceEyeScore + 0.16 * poseMovementScore + 0.14 * framingScore + 0.08 * exposureMotion + eye/framing bonuses - softPlayerPenalty`, with `-200` penalty for opponent jerseys when `teamJersey` is set).
- **10% action-cue reserve:** `selectPreSiglipCandidates` reserves `10%` of non-pinned slots round-robin across genuine-keypoint (`!fallbackReason`, real keypoints, non-opponent) rare drama cues (`shootingReach`, `goalieSave`, `celebration >= 45`) so shots, goalie saves, and celebrations survive to SigLIP even when facing sideways.
- **SigLIP-2 (`onnx-community/siglip2-base-patch16-256-ONNX`, `SIGLIP_PROMPT_VERSION = 2`):** Single full-frame forward pass scoring 3 base axes (`siglipActionScore`, `siglipPortraitScore`, `siglipFramingScore`) plus 4 multi-negative hockey moment contrast axes (`siglipMoments`):
  - `effortScore` — loaded shot / release vs pass, poke check, faceoff, coasting.
  - `goalieSaveScore` — active save / pad & glove reach vs idle butterfly / stoppage.
  - `netActionScore` — visible goal net & crease play vs open ice / boards / protective mesh.
  - `reactionScore` — goal celebration / raised arms / bench cheer vs line change / referee signal.
- **`computePeakMomentScore`:** Non-additive `Math.max(clamp(1.25 * effort), goalieSave, 0.65 * netAction + 0.35 * max(shot, goalie), reaction)` prevents moderate routine cues from stacking linearly.

#### Stage 3B: Qwen3-VL-2B Roster Jersey Identification (`selectLayer3VlmCandidates`)

- Runs `onnx-community/Qwen3-VL-2B-Instruct-ONNX` (`q4f16` on WebGPU) **only when a target roster is active**, up to `maxVlmCandidates = 450` (shared across provisional picks and up to 60 targeted shift-recovery checks for unconfirmed roster players).
- Checks our own team's jerseys first (via Layer 2 jersey-color measurement), matches strictly by **team + jersey number** (never biometric facial recognition), and stops as soon as all roster players are confirmed or the budget is exhausted.

### 2.7 Layer 4 — Global Ranking & 200-Photo Portfolio Optimizer (`src/lib/portfolioRanker.ts`)

#### Default Configuration (`src/types.ts`)

- **`DEFAULT_SCORING_WEIGHTS`:** `playerSharpness: 44`, `faceEyes: 16`, `movement: 22`, `framing: 12`, `editorial: 6` (sum = `100`; legacy `playerSharpness: 36` configs auto-migrate while preserving custom user edits).
- **`DEFAULT_PORTFOLIO_CONFIG`:** `targetCount: 200`, `minPortraitsPerPlayer: 1`, `minBodyPerPlayer: 1`, `preferredMinPerPlayer: 2`, `maxPerBurst: 1`, `softMaxPerPlayer: 18`, `minSharpnessGate: 44`.

#### Scoring & Shot-Type Weight Shifts (`computePhotoScores`)

- **Strict blur separation:** Frames failing `minSharpnessGate` (or `back_focused` below `Math.max(50, minSharpnessGate + 6)`) are capped strictly into `0..24.9` (`blurryOrderMetric`), while crisp frames score `>= 25.0`. Soft players below the gate threshold incur a strengthened non-linear `softnessPenalty`. Unmeasured players earn 0 sharpness points without being marked blurry.
- **Shot-type weighting:**
  - `portrait_closeup`: shifts weight toward `faceEyes` and `playerSharpness`.
  - `whole_body` (and non-eye `three_quarter`): shifts 25% of `faceEyes` weight into `movement`.
- **Foreground occlusion penalty:** Subtracts Layer 1's `foregroundOcclusionPenalty` (`0..18` pts) from composite score without altering the blur gate or overriding manual picks.

#### Portfolio Selection Passes (`selectGamePortfolio`)

1. **Manual pins** always enter first.
2. **Pass 1 (Coverage & framing balance):** Reserves `minPortraitsPerPlayer` (1) and `minBodyPerPlayer` (1) per confirmed target-team player, giving every player a first photo before anyone gets a second.
3. **Pass 2 (Complementarity):** Targets `preferredMinPerPlayer` (2) burst-distinct photos per player pairing complementary framings (e.g., portrait + whole-body).
4. **Pass 3 (Editorial fill + decisive-moment tie-break):** Fills remaining slots up to `targetCount` (200) with burst spacing (`maxPerBurst: 1`), soft per-player diminishing returns (`softMaxPerPlayer: 18`), pose archetype diversity (`POSE_TARGET_SHARE`), and 12-bucket timeline coverage. Within Pass 3, if an eligible same-burst, same-identity alternative sits within `PASS3_BURST_MOMENT_SCORE_BAND = 3.0` effective points of the burst winner, maintains player sharpness (`altSharp >= bestSharp - 4`), and delivers `>= 6.0` higher decisive-moment evidence (`PASS3_BURST_MOMENT_MIN_GAIN = 6.0`) with comparable model evidence, the decisive moment wins the burst slot.

---

## 3. Evaluation Strategy

All pipeline changes must be validated across a **four-tier evaluation ladder**. Keep private photos, filenames, player identities, and local filesystem paths out of the repository and PR descriptions.

For optional models, see the [hockey-specific model inventory and WebGPU benchmark](hockey-model-evaluation.md). Hardware compatibility is not a substitute for held-out game evaluation.

### Tier 1 — Automated Unit & Integration Gate (CI Required)

Every PR must pass:
```sh
npm run lint
npm run typecheck
npm run test:fast     # or: npm test (full Vitest suite)
npm run build
node --test scripts/*.test.mjs
```
Key invariants verified deterministically:
- Decoder parity for YOLOv8, NMS-free YOLO26 (including `1/640` confidence scaling), RTMO, and ViTPose heatmap argmax + quarter-pixel refinement.
- Calibrated ViTPose front-face occlusion guard (`orig.score < 0.12` preserves Stage-1 back-of-helmet occlusion) and `gpuOnly` WebGPU candidate ordering.
- Focus-aware primary subject selection, shot-type sharpness/weight shifts, `back_focused` gate alignment, SigLIP v2 multi-negative axes, temporal slot-2 burst spacing, 10% action-cue reserve, and Pass 3 sharpness-guarded tie-breaking.
- Parallel/sequential pipeline scheduler equivalence (`tests/pipelineIntegration.test.ts`), pause/cancel recovery, and quota/roster/export integrity.

### Tier 2 — Offline Pose Model & Dtype Calibration Benchmark (`scripts/eval-pose-models.mjs`)

Run against a local folder of stratified real game photos (e.g., `>= 100` frames balanced across game folders) whenever changing pose models, dtypes, crop padding, or keypoint merge logic:

```sh
node scripts/eval-pose-models.mjs \
  --dir /path/to/local/hockey-photos \
  --limit 120 \
  --models Xenova/yolov8n-pose,Xenova/RTMO-l \
  --refine onnx-community/vitpose-plus-base-ONNX \
  --refine-modes none,calibrated,uncalibrated
```

Also run dtype parity checks (`fp16` vs `fp32` vs `q8`) before promoting any quantized weight file:
```sh
node scripts/eval-pose-models.mjs \
  --dir /path/to/local/hockey-photos \
  --limit 40 \
  --models Xenova/RTMO-l \
  --dtypes fp16,fp32,q8
```

**Tracked metrics & promotion gates:**
- **Player recall & keypoint yield:** Mean detected players/frame and mean visible body keypoints (`5..16`) per primary player must not regress.
- **Back-of-helmet hallucination audit:** Compare `away` count and `eyesVisible %` between Stage 1 and Stage 2 (`calibrated` vs `uncalibrated`); calibrated Stage 2 must not collapse `away` detections or hallucinate eyes on rear helmet views.
- **Action & kinematics lift:** Median `poseMovementScore` and high-drama action-pose rate (`shooting_reach`, `goalie_save`, `celebration`, `collision`, `falling`, `flying`) should improve without degrading median `playerSharpnessScore`.
- **Dtype parity:** `fp16` metrics must track `fp32` within `<= 0.5` points with zero `NaN` / overflow detections.

### Tier 3 — Offline Ranking & Funnel Benchmark (`scripts/eval-ranking.mjs`)

Run against curated keeper collections (false-negative audit) or full-game folders whenever changing sharpness formulas, weights, blur gates, pre-semantic priority, or SigLIP prompts:

```sh
node scripts/eval-ranking.mjs \
  --dir /path/to/local/hockey-photos \
  --limit 300 \
  --pose-model Xenova/RTMO-l \
  --refine onnx-community/vitpose-plus-base-ONNX \
  --siglip
```

**Tracked metrics & promotion gates:**
- **False-blur rejection rate (on curated keepers):** Must decrease or stay flat without loosening `minSharpnessGate` to admit genuinely soft frames.
- **Sharpness alignment:** `corr(playerSharpness, finalScore)` (target `>= 0.75`) and `corr(playerSharpness, preSemPriority)` (target `> 0.25`) must remain strongly positive.
- **Pre-SigLIP 50%-cap survival:** Survival rate of high-drama archetypes (`shooting_reach`, `celebration`, `goalie_save`) must stay high (`>= 85%`) without starving portraits or whole-body shots.
- **Moment separation (with `--siglip`):** Median `finalScore` and `computePeakMomentScore` for active shots, goalie saves, net-front plays, and celebrations must exceed routine upright glides.
- **Shot-type balance:** Inspect per-`framingType` counts, median sharpness, and median final score to ensure neither tight portraits nor full-body skating frames dominate unfairly.

### Tier 3b — Capture Burst Boundary Benchmark (`scripts/eval-burst-timestamps.mjs`)

Run whenever changing `burstGapMs`, the adaptive cadence policy, capture-time resolution, or ambiguous-boundary evidence. Labels are adjacent-frame annotations (`sameBurst`, optional `source: visual|physical`) built with `scripts/burst-labels.mjs` and `scripts/burst-contact-sheets.py`; see the scripts README for the workflow and labelling convention.

```sh
node scripts/eval-burst-timestamps.mjs --dir /path/to/game \
  --compare timestamp,adaptive --gaps 600,800,1000,1200 \
  --labels /private/boundaries.json --out /private/results
```

- **Labelling convention:** `sameBurst: false` only when the photographer moved to another subject or the action cut. Timing alone labels pairs at or below one continuous-drive interval (same) and beyond 3 s (split); everything in between is judged from the pictures.
- **Primary metric:** boundary F1 on the `labelSource:visual` stratum — the physical labels are easy and dominate overall F1. Also track frame-pair F1, exact-burst rate (complete annotations only) and `interval:` strata.
- **Promotion gate:** a new gap or policy must improve visual-stratum F1 on a held-out game (not the game used to pick it) without raising the visual false-merge rate above 0.2, and gallery yield (Tier 4) must not regress because longer bursts leave fewer survivors.
- **Current evidence (7D Mark II, 10 fps):** on the fully labelled tuning game, visual F1 is 0.54 at 450 ms, 0.70 at 800 ms and 0.34 for `adaptive`; on a 96-boundary random sample of a separate card it is 0.51, 0.79 and 0.29. The adaptive cadence cap (≈250 ms) splits nearly every half-press tap and stays experimental.

### Tier 4 — Complete-Game Blind & Burst-Replay Evaluation

Curated keeper folders catch false negatives (wrongly rejected sharp frames and weak moment scores) but **cannot** measure false positives or burst winner accuracy. Before major ranking-policy shifts, evaluate on complete, held-out unseen games following [`docs/hockey-ranking-plan.md`](../docs/hockey-ranking-plan.md):

1. **Shortlist recall:** Share of labeled plays (`~200` complete bursts across `>= 6` games, split by game) where at least one photographer-best frame survives to Layer 2 pose and Layer 3 SigLIP.
2. **Choice quality:** Top-1 automatic winner hit rate and top-3 Loupe candidate hit rate against blind photographer best-sets (separating plays with no keeper).
3. **Gallery yield:** Approved automatic selections out of 200, distinct keeper-worthy plays represented, confirmed roster coverage, and framing quota satisfaction — verifying zero regressions in confirmed player coverage or wrongful player suppression.
4. **Warm runtime budget:** Measure warm elapsed time and WebGPU residency on target Apple Silicon hardware; keep changes within latency budgets unless justified by verified blind quality lift.

### Privacy & Artifact Hygiene

- Never commit real game photos, player names/numbers outside public team rosters, local paths, or raw per-file benchmark dumps to the repository.
- Both `scripts/eval-pose-models.mjs` and `scripts/eval-ranking.mjs` output **aggregate tables only** by default (`--json` omits filenames and directories unless the user explicitly passes `--include-paths` for local debugging outside git).
- Burst-boundary pair lists, visual label files, contact sheets and per-boundary labels contain filenames and thumbnails: keep them outside the repository. `eval-burst-timestamps.mjs` reports aggregates only.
