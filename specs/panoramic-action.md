# Ultra-Wide Shot on Goal — Panoramic Action Photography Specification

Research, architectural, algorithmic, and evaluation specification for `pelikhan/hockey-pic` | Status: **Proposed Specification (No Runtime Changes)** | Baseline revision: `e058e73`

> **Epistemic boundary & calibration notice:** This specification was authored without access to the photographer's original game photographs. Every numeric threshold, scoring weight, pixel floor, and heuristic constant marked as **Proposed** below is an **uncalibrated starting hypothesis** to be benchmarked and calibrated locally on the photographer's laptop against real held-out hockey games. No benchmark accuracy numbers or calibrated thresholds are fabricated here.

- **Companion repository specifications:**
  - [Current Pipeline & Evaluation Specification](pipeline-and-eval.md) — live 5-layer WebGPU browser pipeline, worker topology, and 4-tier evaluation ladder.
  - [Player-Aware Auto-Cropping Specification](enhance-auto-crop.md) — constraint-first cropping (`smartCrop.ts`) and `enhancePicks.ts` integration.
  - [Pose Detection Model Upgrade Specification](pose-model-upgrade.md) — `Xenova/RTMO-l` + calibrated `onnx-community/vitpose-plus-base-ONNX` contracts.
  - [Distinct Burst Moments Specification](../docs/distinct-bursts.md) — `distinct-v1` burst survival diversity design.
  - [Hockey Photo Ranking Research](../docs/hockey-photo-ranking.md) & [Decisive-Frame Design Plan](../docs/hockey-ranking-plan.md).

---

## 1. Motivation & Problem Statement

In ice hockey photography, photographers sometimes deliberately zoom out to tell the complete spatial story of an offensive play in a single frame:

- **The shooter** loading, releasing, or following through on a shot.
- **The action corridor** carrying the puck trajectory, screens, sticks, defenders, deflections, and ice spray.
- **The goalie and goal** reacting in the crease at the destination of the play.

These frames obey fundamentally different compositional physics from tight portraits, three-quarter skating frames, or two-player board battles:

1. **Horizontal narrative band:** The dramatic action typically occupies a narrow horizontal strip (`~20–35%` of frame height) spanning `60–100%` of frame width, while large upper and lower regions contain empty foreground ice, dasher boards, spectators, glass glare, or rafters.
2. **Distributed subjects:** Neither the shooter nor the goalie fills `52–82%` of the frame height; both are intentionally smaller and displaced toward opposite horizontal thirds or flanks.
3. **Intentional negative space:** Open ice between shooter and goalie is **not** dead space — it establishes shot distance, reaction time, and play geometry.

This specification introduces **Panoramic Action** as a first-class photographic composition category orthogonal to individual pose archetypes, with **`shot_on_goal`** prioritized as the initial subtype.

---

## 2. Existing Architecture Audit vs. Proposed Extensions

### 2.1 Existing Capabilities (`main` @ `e058e73`)

Every module below was inspected directly in the repository and forms the foundation to extend — **not** replace with a parallel pipeline:

| Module / Spec | Existing Behavior (`e058e73`) | Exact Gap / Penalty for Panoramic Action |
|---|---|---|
| `src/lib/poseScoring.ts` (`evaluatePoseAndFraming`, `selectPrimarySubject`, `evaluateFraming`, `evaluateHockeyPoseArchetypes`) | Runs on `RTMO-l` + `ViTPose` `PoseDetection[]`. Filters striped referees via `hasRefereeStripes`. Picks one `primarySubject`, persists up to 6 `otherPlayerBoxes` (`{ box, score }`), and **discards all secondary players' 17 keypoints, jersey colors, and pose scores**. Classifies `boxH < 0.18 && headSpanX < 0.08` as `framingType: "distant_wide"` with `framingScore ∈ [15, 35]`. | (1) Loses secondary shooter/goalie skeletons immediately after Layer 2A. (2) Penalizes small distant anchors with `distant_wide` (`15–35`). (3) Does not compute per-player sharpness or jersey color for non-primary players. |
| `src/lib/vitposeRefinement.ts` (`refineDetectionsWithVitPose`) | Refines top `maxDetections = 2` prominent skaters on WebGPU (`gpuOnly: true`) using `1.25×` `3:4` crops and `FRONT_FACE_VISIBILITY_FLOOR = 0.12`. | Top-2 by box prominence may refine a foreground skater + nearby defender rather than a smaller, deeper goalie anchor. |
| `src/lib/inferenceStack.ts` (`runPoseInference`, `runSiglipZeroShot`, `SIGLIP_PROMPT_VERSION = 2`) | Single GPU worker (`InferenceWorker`), strictly one model resident at a time via `serializeInference`. SigLIP-2 (`onnx-community/siglip2-base-patch16-256-ONNX`) runs one full-frame forward pass (`boundRawImageDimensions(224, 512)` -> `256×256`) over 3 base axes + 4 moment axes (`effortScore`, `goalieSaveScore`, `netActionScore`, `reactionScore`) using `scoreSiglipContrastAxis`. | Full-frame `256×256` resize compresses a narrow `4:1` action band into `~60–80` vertical pixels; no panoramic shot-on-goal contrast prompts exist yet. |
| `src/lib/imageMetrics.ts` & `MetricsWorkerPool` | 2–4 parallel workers produce `768 px` analysis previews, `320 px` thumbnails, exposure, optical motion, `foregroundObstructionRatio`, `dHashHex`, and post-pose `measure_player_sharpness` (`evaluatePlayerSharpnessOnRgba` on `768 px` preview). | On a `768 px` preview, a `14%`-tall skater is only `~72 px` tall (head `~12 px`), making sharpness measurement noisy and under-resolved compared to original `5472×3648` pixels. |
| `src/lib/sdScanner.ts` (`assignBursts`) | Clusters bursts by `burstGapMs = 800` and `burstHashSplitDistance = 28`. Ranks survivors by single-player `measuredPlayerSharpness`, keeping `maxSurvivorsPerSubBurst = 2` with slot-2 temporal spacing (`|candIdx - slot1Idx| >= 2` within `5` focus points). Marks rest `burst_duplicate`. | Single-player sharpness alone can drop `release`, `puck_in_flight`, or `goalie_reaction` frames in favor of a slightly sharper `approach` frame. |
| `src/pipeline/recoveryPlanner.ts` (`computePreSemanticPriority`, `selectPreSiglipCandidates`, `selectLayer3VlmCandidates`) | Applies `OPPONENT_JERSEY_PENALTY = 200` when `isMainPlayerOpponentByJersey(photo)` is true. Reserves `10%` of pre-SigLIP non-pinned slots for `shootingReach`, `goalieSave`, `celebration >= 45` (excluding opponent-primary frames). | **Critical defensive-play bug if unchanged:** on a defensive panoramic shot, an opponent shooter closer to the lens becomes `primarySubject`, triggering `-200` and excluding our goalie's save from SigLIP and the action-cue reserve. |
| `src/lib/portfolioRanker.ts` (`computePhotoScores`, `computePeakMomentScore`, `selectGamePortfolio`) | Weighted composite (`44/16/22/12/6` default), `distant_wide` gets `-10` framing penalty, `OPPONENT_JERSEY_PENALTY = 12` in selection, `back_focused` gate `max(50, minSharpnessGate + 6)`, Pass 1/2/3 optimizer with `POSE_TARGET_SHARE`, `maxPerBurst = 1`, and Pass 3 burst tie-break (`3.0` score band / `6.0` moment gain). | Penalizes `distant_wide`, low `faceEyes`, off-center players, and opponent-primary defensive plays; has no panoramic score or composition diversity signal. |
| `src/lib/smartCrop.ts` (`computeSmartCrop`, `computePhotoAutoCrop`) | Constraint-first solver with 7 profiles (`portrait`, `three_quarter`, `full_body`, `shooting`, `goalie_save`, `celebration`, `multi_player`). Hard guards: `team_or_wide_group` aborts when `playerCount >= 4` spans `> 0.65` width; landscape resolution floor requires `MIN_SHORT_EDGE_PX = 1200` & `MIN_LONG_EDGE_PX = 1600`; aspects limited to native/`4:3`/`4:5`. | (1) `team_or_wide_group` blocks cropping wide plays with 4+ players. (2) `MIN_SHORT_EDGE_PX = 1200` rejects `5:1` (`5472×1094`) and `48:9` (`5472×1026`) crops even on 20 MP originals. (3) No ultra-wide aspect range or corridor hull. |
| `src/lib/enhancePicks.ts` (`enhancedJpeg`, `enhancePick`) | Full-frame `measureRinkWhiteBalance()` before crop, `rebalancePixels()`, quality `0.95` JPEG encode, upright `injectOrientedExifApp1(sw, sh)`, flat destination directory. | Ready to reuse almost verbatim once `smartCrop.ts` emits `"panoramic_action"` rects; only optional `Enhanced/Standard/` vs `Enhanced/Panoramic/` routing is new. |
| `src/components/PhotoGrid.tsx`, `LoupeModal.tsx`, `src/lib/operatorEdits.ts` | Fixed-column virtualized grid (`MIN_CARD_WIDTH = 216`), Loupe with skeleton/crop overlays, undo/redo `OperatorHistory` (`MAX_ENTRIES = 1000`), `disableAutoCrop`. | `216 px` card width turns a `4.5:1` panoramic crop into an unreadable `216×48 px` strip; Loupe needs panoramic overlays and anchor/crop controls. |
| `src/learning/features.ts` & `contracts.ts` | `FEATURE_VERSION = "hockey-2"`, 46 numerical features + `missingFeatures` bitmask + SigLIP embeddings + `HistoricalObservation` (`label: "positive"`). Strictly forbids operator/rank/selection leakage into input features. | Needs versioned `hockey-3` panoramic feature extension and operator crop-adjustment decision logging. |
| Group Interaction Spec | **Not yet present on `main` as of `e058e73`.** Closest existing hooks: `findInteractingPeers()` & `multi_player` in `src/lib/smartCrop.ts`, `poseScores.collision` in `src/lib/poseScoring.ts`, `otherPlayerBoxes` in `src/types.ts`. | Both Panoramic Action and any future Group Interaction spec share multi-person `RTMO-l` skeletons and per-player jersey measurements (see §17.3 for clean shared-contract design). |

### 2.2 Architectural Integration Flow (No Parallel Pipeline)

```mermaid
flowchart LR
  L1["Layer 1 (Existing)\n768px Preview, Exposure,\nMotion, dHash, Obstruction"]
  --> L2A["Layer 2A (Extended)\nRTMO-l + ViTPose\nRetain Top-K Candidate Poses\n+ Stage-A Pano Geometry"]
  --> L2B["Layer 2B (Extended)\nPlayer Sharp (768px)\n+ Selective Hi-Res ROI Focus\nfor Pano Shooter & Goalie"]
  --> BG["Grouping Bursts (Extended)\nassignBursts + Distinct\nPreserve Pano Peak Phases"]
  --> L3A["Layer 3A (Extended)\nSigLIP-2 v3 Prompts\n(Full-Frame + Optional Pano\nBand Confirmation)"]
  --> L3B["Layer 3B (Extended)\nQwen3-VL-2B\nTarget-Team Anchor Jersey\n(Shooter OR Goalie)"]
  --> L4["Layer 4 (Extended)\nDual Score + Pano Crop Solver\n+ Soft-Diverse Portfolio"]
```

---

## 3. Photographic Shot Taxonomy & Proposed TypeScript Contracts

### 3.1 Orthogonal Composition Classification

Panoramic Action is **not** a replacement for `HockeyPoseArchetype` or `FramingType`. A single photograph may simultaneously carry:

- An **individual pose archetype** (e.g., `poseArchetype: "shooting_reach"` on the shooter, `goalieSave: 82` on the goalie),
- A **multi-player interaction** (e.g., defender screening or checking inside the slot),
- A **panoramic action composition** (e.g., `panoramicAction.type: "shot_on_goal"`), and
- A **decisive moment** (e.g., `panoramicAction.phase: "release"` or `"puck_in_flight"`).

Shared evidence (pose scores, SigLIP moment axes, anchor sharpnesses) is computed **once** and referenced across classifiers without double-counting the same signal twice in a linear sum.

### 3.2 Proposed Type Contracts (`src/types.ts` additions)

> **Status: Proposed.** Do not modify `src/types.ts` in this spec PR.

```ts
export type PanoramicActionType =
  | "shot_on_goal"
  | "breakaway"
  | "one_timer"
  | "cross_ice_pass"
  | "goalie_save"
  | "goal_scored"
  | "offensive_rush"
  | "unknown";

export type ShotOnGoalPhase =
  | "approach"
  | "windup"
  | "release"
  | "puck_in_flight"
  | "deflection"
  | "goalie_reaction"
  | "save"
  | "goal"
  | "aftermath"
  | "unknown";

export type PanoramicNarrativePerspective =
  | "offensive"      // Target team is shooting on opponent goalie
  | "defensive"      // Opponent is shooting on target team goalie
  | "neutral"        // Team jersey unknown or both/neither clear
  | "opponent_only"; // Both principal anchors confidently identified as opponents

/**
 * Compact per-player summary retained from RTMO-l inside Layer2PoseAnalysis
 * so both Panoramic Action and future Group Interaction avoid re-running pose inference.
 */
export interface CandidatePlayerPose {
  /** Deterministic index within this photo's filtered non-referee detections. */
  detectionIndex: number;
  box: BoundingBoxNormalized;
  score: number;
  isReferee?: boolean;
  /** Compact 17-keypoint array (retained for top 8 non-referee detections). */
  keypoints?: Keypoint2D[];
  jerseyColor?: JerseyColor | null;
  shootingReachScore?: number; // 0..100
  goalieSaveScore?: number;    // 0..100
  facingDirX?: number;         // -1 (left) .. +1 (right), 0 if ambiguous
  /** Optional ROI sharpness measured on 768px preview or hi-res second pass. */
  sharpnessPreview?: number | null;
  sharpnessHiRes?: number | null;
}

export interface PanoramicAnchor {
  role: "shooter" | "goalie" | "goal_structure" | "defender" | "puck";
  detectionIndex?: number | null;
  box: BoundingBoxNormalized;
  confidence: number; // 0..1
  /** Aspect-corrected facing/action vector (-1 left .. +1 right). */
  directionX?: number;
  jerseyColor?: JerseyColor | null;
  isTargetTeam?: boolean | null;
  sharpnessPreview?: number | null;
  sharpnessHiRes?: number | null;
  effectiveHeightPx?: number | null;
  /** Role-specific evidence cues (0..100). */
  roleScore?: number;
  source: "pose_geometry" | "color_geometry" | "specialized_detector" | "operator";
}

export interface ActionCorridor {
  /** Axis-aligned bounding envelope spanning shooter release point to goal mouth/goalie. */
  bounds: BoundingBoxNormalized;
  /** Directed segment in normalized coordinates from shooter anchor to goalie/goal anchor. */
  start: { x: number; y: number };
  end: { x: number; y: number };
  /** +1 = left-to-right play, -1 = right-to-left play. */
  playDirection: 1 | -1;
  /** Horizontal separation |end.x - start.x| in normalized width (0..1). */
  horizontalSpan: number;
  /** Absolute slope |dy_corr / dx_corr| in aspect-corrected coordinates. */
  slopeRatio: number;
  /** Non-anchor defenders/screens intersecting or bordering the corridor. */
  defenderIndices: number[];
  /** Fraction of corridor area that is open ice / unobstructed sightline (0..1). */
  openIceRatio: number | null;
  corridorQualityScore: number; // 0..100
}

export interface PanoramicSiglipSignals {
  /** Full-frame or panoramic-band shot-on-goal contrast axis (0..100). */
  panoShotOnGoalScore: number | null;
  /** Full-frame or panoramic-band complete-play story vs routine wide rink (0..100). */
  panoActionStoryScore: number | null;
  /** Indicates whether confirmation ran on full frame, panoramic band, or both. */
  inferenceMode: "full_frame" | "pano_band" | "both" | "none";
  /** Score delta (panoBand - fullFrame) when both are evaluated in local calibration. */
  bandDelta?: number | null;
}

export interface PanoramicScoreBreakdown {
  shooterQuality: number | null;     // 0..100 (weight hypothesis: 0.20)
  goalieQuality: number | null;      // 0..100 (weight hypothesis: 0.15)
  shootingPosture: number | null;    // 0..100 (weight hypothesis: 0.15)
  goalieReaction: number | null;     // 0..100 (weight hypothesis: 0.10)
  corridorSpatial: number | null;    // 0..100 (weight hypothesis: 0.15)
  decisiveMoment: number | null;     // 0..100 (weight hypothesis: 0.10)
  compositionQuality: number | null; // 0..100 (weight hypothesis: 0.10)
  puckEvidence: number | null;       // 0..100 (weight hypothesis: 0.05)
  jointSharpness: number | null;     // 0..100 (calibrated aggregator)
  jointSharpnessMethod: "weighted_mean" | "harmonic_mean" | "min_gated";
  effectiveWeightCoverage: number;   // 0..1 sum of weights for available components
  panoramicScore: number;            // 0..100 normalized final panoramic score
}

export interface PanoramicActionAnalysis {
  version: number; // Cache invalidation marker (e.g. 1)
  isCandidate: boolean;
  type: PanoramicActionType;
  confidence: number; // 0..1 calibrated panoramic classification confidence
  phase: ShotOnGoalPhase;
  phaseConfidence: number; // 0..1
  perspective: PanoramicNarrativePerspective;
  shooter: PanoramicAnchor | null;
  goalie: PanoramicAnchor | null;
  goalStructure: PanoramicAnchor | null;
  puck: PanoramicAnchor | null;
  corridor: ActionCorridor | null;
  siglip?: PanoramicSiglipSignals;
  hiResVerified: boolean;
  scoreBreakdown?: PanoramicScoreBreakdown;
  /** Deterministic recommended ultra-wide crop (recomputable without re-running vision). */
  recommendedCrop?: AutoCropResult | null;
}

export interface PanoramicOperatorOverride {
  status?: "confirmed" | "rejected";
  shooterDetectionIndex?: number | null;
  shooterBox?: BoundingBoxNormalized | null;
  goalieDetectionIndex?: number | null;
  goalieBox?: BoundingBoxNormalized | null;
  preferredAspect?: number | "auto" | null;
  verticalOffset?: number; // Normalized delta applied to recommended crop y1/y2
  heightScale?: number;    // Multiplier around recommended crop height (e.g. 0.8..1.4)
  disablePanoramicCrop?: boolean;
}
```

**Priority for Phase 1–4:** Implement and calibrate **`shot_on_goal`** first. Subtypes `breakaway`, `one_timer`, `cross_ice_pass`, `goalie_save`, `goal_scored`, and `offensive_rush` share the same anchor/corridor schema and can be enabled incrementally once `shot_on_goal` meets local evaluation gates.

---

## 4. Action Anchors

Every panoramic shot-on-goal candidate is decomposed into three geometric and semantic anchors:

### 4.1 Anchor A — Shooter

The player initiating the offensive shot. Evidence collected from Layer 2A/2B/3:

- **Kinematic posture (`poseScoring.ts`):** `shootingReach` score, stick-side wrist extension relative to torso center (`wristDyNorm` and lower-hand lead from `src/lib/poseIdentity.ts`), elbow separation, knee drive / forward weight transfer (`shoulderMid.x - hipMid.x` in aspect-corrected units), torso rotation (foreshortened shoulder width vs hip width).
- **Direction of action (`dirX_shooter ∈ [-1, +1]`):** Combines head/gaze orientation (`nose` vs `ears`), torso lean (`shoulderMid.x - hipMid.x`), and extended stick-arm vector (`leadWrist.x - torsoCenter.x`), reusing the directional cue design from `smartCrop.ts`.
- **Follow-through / release cues:** High lead wrist or extended arms pointing along the corridor toward Anchor B.
- **Technical & team attributes:** Anchor-specific sharpness (preview + hi-res ROI), effective pixel height, `jerseyColor`, and confirmed `matchedPlayers` target-team membership.

### 4.2 Anchor B — Goalie and Goal Structure

The destination of the offensive action. **Goalie detection and goal-frame detection are modeled as distinct anchors** because either may be partially occluded by net-front screens, goalposts, or dasher boards:

- **Goalie anchor (`goalie`):**
  - Low vertical center-of-mass / butterfly squat (`hipY` close to `kneeY`, wide knee/pad spread `kneeSpanX`), wide shoulder-to-height silhouette ratio caused by chest protector + leg pads (`boxW / boxH` elevated relative to upright skaters), lateral pad split, extended glove/blocker wrist outside shoulder width, crease-facing orientation toward Anchor A (`dirX_goalie` roughly opposite `dirX_shooter`), and `poseScores.goalieSave`.
  - Anchor-specific sharpness (preview + hi-res ROI), `jerseyColor`, and target-team membership (critical for defensive panoramic shots).
- **Goal-structure anchor (`goalStructure`):**
  - Red vertical goalposts, red crossbar, white goal netting / skirt, and blue crease paint when visible.
  - May be inferred optionally by Stage C (§5.3) or inferred as a conservative crease bounding envelope around the goalie when Stage C is disabled.
  - **Partial-occlusion rule:** A valid panoramic candidate requires at least one of `{ goalie, goalStructure }` with sufficient confidence; having both increases classification confidence and sharpens crop safety bounds.

### 4.3 Anchor C — Action Corridor

The spatial bridge connecting Anchor A (shooter release point) and Anchor B (goalie/goal destination):

- **Geometry:** Directed axis from shooter torso/stick-side edge `(x_A, y_A)` to goalie/goal center `(x_B, y_B)`, inflated orthogonally by a corridor half-width `r_corr` (hypothesis: `0.35 × max(h_A, h_B)`) to form both an oriented band and an axis-aligned `bounds` box.
- **Contents:** May contain the puck in flight, stick blades, defending skaters trying to block/intercept, net-front screens, deflections, ice spray, and **open ice** establishing the spatial relationship between shooter and goalie.
- **Preservation invariant:** The crop solver must preserve the entire corridor horizontally and vertically between Anchor A and Anchor B. **Never trim empty ice between shooter and goalie** just to increase subject area fill.

---

## 5. Progressive Detection Strategy (3-Stage, Computationally Bounded)

To respect the browser's single-stage GPU residency and latency budgets, panoramic detection progresses from zero-extra-GPU geometry to existing SigLIP confirmation, with optional specialized detection deferred as a non-mandatory enhancement.

### 5.1 Stage A — Geometric Candidate Generation (Zero Extra GPU Calls)

Runs inside `evaluatePoseAndFraming` (or a pure post-pass in `src/lib/panoramicDetection.ts`) on the detections already returned by `Xenova/RTMO-l`.

1. **Retain candidate poses:** Persist up to `MAX_CANDIDATE_POSES = 8` non-referee players in `Layer2PoseAnalysis.candidatePoses` (box, score, keypoints, per-player `jerseyColor`, per-player `shootingReach` and `goalieSave` cues, `facingDirX`). Keep referees flagged (`isReferee: true`) separately so officials never become shooter/goalie anchors but remain visible to edge-cleanliness checks.
2. **Aspect-ratio-corrected coordinate space:** Given image aspect `A = width / height`, transform every point `(x, y)` to `(x' = x * A, y' = y)` before measuring Euclidean distances, slopes, and pose angles. This ensures a `3:2` frame (`A = 1.5`) and a `16:9` frame (`A = 1.78`) use physically consistent geometry.
3. **Pairwise `(i, j)` candidate scoring** over all ordered pairs of non-referee players (`i ≠ j`, at most `8 × 7 = 56` trivial arithmetic checks per photo):
   - **Horizontal separation (`Δx = |cx_j - cx_i|`):** Hypothesis floor `Δx >= 0.22` (normalized width), sweet spot `0.32–0.78`. Supports both left-to-right (`cx_j > cx_i`, `playDirection = +1`) and right-to-left (`cx_j < cx_i`, `playDirection = -1`) symmetrically.
   - **Relative player scale (`scaleRatio = h_i / h_j`):** Allow perspective foreshortening across wide-angle lenses (hypothesis range `scaleRatio ∈ [0.35, 2.60]`), rejecting extreme mismatches (e.g., giant spectator foreground head paired with tiny background skater).
   - **Vertical alignment & diagonal slope (`slope = |cy'_j - cy'_i| / max(0.01, |cx'_j - cx'_i|)`):** Do **not** assume perfectly horizontal plays! Allow diagonal point-to-crease or corner-to-slot trajectories up to `slope <= 0.55` (`~29°` in pixel space), softly preferring gentler slopes (`<= 0.30`) that yield cleaner ultra-wide crops.
   - **Directional consistency (critical anti-false-positive gate):** Let `u = sign(cx_j - cx_i) ∈ {-1, +1}`.
     - Shooter `i` should face, lean, or extend stick **toward** `j`: `align_shooter = u * dirX_i`. Strongly penalize pairs where the shooter clearly faces/skates *away* from `j` (`align_shooter < -0.35`).
     - Goalie `j` should face or orient defensively toward `i` (or sit square to the shooting lane): `align_goalie = (-u) * dirX_j`.
   - **Role likelihoods:**
     - `P_shooter(i)`: combines `shootingReach`, forward lean, arm extension, and active skating posture (reduced if `i` looks like a stationary upright bench player or goalie in butterfly).
     - `P_goalie(j)`: combines `goalieSave` score, wide low-stance aspect ratio (`boxW / boxH`), crease/end-zone lateral positioning (often nearer left or right flank, though breakaways can be offset), and optionally contrasting jersey color (`jersey_i !== jersey_j` when both are known — **bonus, never hard requirement**, because some goalies wear matching shells or light pads over dark jerseys).
   - **Horizontal band occupancy:** Compute the vertical span `bandH` covering shooter, goalie, and intervening corridor defenders. Plays concentrated in a compact horizontal band (`bandH ∈ [0.16, 0.58]`, spanning width `>= 0.45`) score higher on panoramic geometry than chaotic full-frame vertical scrums.
4. **Stage-A candidate threshold:** Emit `isCandidate = true` when the best pair's geometric score exceeds a conservative recall-oriented threshold (hypothesis: `geomScore >= 0.38`, calibrated locally to achieve high recall on labeled panoramic shots while passing `< 15–25%` of ordinary game frames to Stage B confirmation).
5. **ViTPose refinement coordination:** When Stage A detects a high-scoring panoramic pair (`geomScore >= 0.50`) on WebGPU, prioritize refining **both the shooter and the goalie** in `refineDetectionsWithVitPose` (`maxDetections: 2` can target `[shooterIdx, goalieIdx]` instead of blindly refining the two largest boxes!). This costs **zero** additional ViTPose inferences per photo.

### 5.2 Stage B — Semantic Confirmation (Existing SigLIP-2 Infrastructure)

Reuses `onnx-community/siglip2-base-patch16-256-ONNX` and `scoreSiglipContrastAxis` in `src/lib/inferenceStack.ts`, bumping `SIGLIP_PROMPT_VERSION` from `2` to `3` (backward-compatible with cached v2 records).

#### Candidate Prompt Contrast Axes

**Positive concepts (`panoPos`):**
1. `"a wide hockey photograph showing a player shooting toward a goalie"`
2. `"a hockey puck traveling between a shooter and the goal"`
3. `"a goalie reacting to an incoming shot"`
4. `"a wide photograph capturing an entire scoring opportunity"`
5. `"a hockey player taking a slapshot with the opponent's goal visible"`
6. `"a breakaway showing both the attacking player and goalkeeper"`

**Negative concepts (`panoNeg`):**
1. `"players skating independently across the rink"`
2. `"a distant view of a routine hockey game"`
3. `"a goalie waiting during a stoppage"`
4. `"an empty goal unrelated to the visible action"`
5. `"players changing lines"`
6. `"a faceoff"`
7. `"a crowded bench"`
8. `"a wide photograph without a clear focal event"`

These map into two contrast axes scored via the existing `scoreSiglipContrastAxis` formula (`0.76 * relativeContrast + 0.24 * sqrt(maxPos)`):
- **`panoShotOnGoalScore`:** positive prompts `{1, 2, 3, 5, 6}` vs negative prompts `{1, 2, 3, 4, 5, 6}`.
- **`panoActionStoryScore`:** positive prompts `{4, 1, 6}` vs negative prompts `{1, 2, 5, 7, 8}`.

Existing v2 moment axes (`effortScore`, `goalieSaveScore`, `netActionScore`, `reactionScore`) continue running in the same pass and feed decisive-moment and role scoring without duplicate prompt evaluation.

#### Competing Hypothesis: Full-Frame vs. Proposed Panoramic Crop Inference

Because `SigLIP-2` (`siglip2-base-patch16-256-ONNX`) resizes inputs to `256×256`:
- **Option B1 (Full-frame single pass — lowest cost):** Append the new text prompts to `ALL_SIGLIP_LABELS`. Text embeddings are cached once per session, so adding 14 labels adds negligible latency (~1–2 ms) and **zero** extra vision forward passes. Risk: a narrow `4:1` play band occupies only `~64 px` vertically in a `256×256` full frame.
- **Option B2 (Full-frame + Stage-A-gated panoramic band pass):** Run full-frame SigLIP for all Layer 3A frames, plus one extra forward pass on the **proposed panoramic action band** (padded vertically to `~2:1` or letterboxed with neutral ice/mid-gray padding to avoid extreme horizontal squashing) *only* for Stage-A candidates (`~10–20%` of Layer 3A frames).
- **Option B3 (Two-tile horizontal overlap pass on the panoramic band):** Split the proposed panoramic band into left (shooter + near corridor) and right (far corridor + goalie/goal) square-ish tiles and pool logits.

**Spec decision:** Instrument `inferenceMode: "full_frame" | "pano_band" | "both"` in the local offline evaluator (§16) and compare B1 vs B2 vs B3 on held-out games before committing to extra vision passes in production.

### 5.3 Stage C — Optional Specialized Local Detection (Research & Feasibility)

Specialized detection for hockey goals, goalposts, pucks, sticks, stick blades, and goalie equipment is **explicitly optional and non-mandatory** for the initial implementation. Below is a feasibility review for local browser WebGPU/ONNX execution:

| Target & Approach | Candidate Model / Method | License | ONNX / WebGPU Footprint | Feasibility & Expected Accuracy |
|---|---|---|---|---|
| **Red goalposts & crossbar (zero-ML heuristic)** | Classical HSV/RGB red-saturation + Hough / vertical-horizontal line-segment detector constrained near Anchor B + white-ice contrast | N/A (pure TS) | `0 MB`, `< 2 ms` CPU | **High feasibility for v1 trial.** Red posts against white ice/mesh are high-contrast when unoccluded; fails on red dasher-board kickplates or red opponent jerseys unless spatially gated to Anchor B's vicinity. |
| **Fine-tuned lightweight object detector (goal, puck, stick, goalie gear)** | `onnx-community/rfdetr_small-ONNX` (`57.7 MB` fp16), `onnx-community/dfine_m_obj2coco-ONNX` (`39.6 MB` fp16), or `onnx-community/rtdetr_v2_r50vd-ONNX` (`86.5 MB` fp16) fine-tuned on labeled hockey frames | **Apache-2.0** | `40–87 MB` fp16; pure WebGPU ops (verified in `specs/pose-model-upgrade.md`) | **Strongest long-term Stage C path** if custom hockey training data is curated. Goals & goalie pads are large and learnable (`> 85%` expected AP); tiny motion-blurred pucks (`6–14 px` on `640 px` input) remain hard unless run on hi-res corridor crops. |
| **Ultralytics YOLO small/nano fine-tune** | Custom fine-tuned YOLOv8n/s or YOLO26n/s ONNX | **AGPL-3.0** (copyleft caveat) | `6–25 MB` fp16 | Fast and accurate on goals/sticks/pads, but AGPL-3.0 license conflicts with Apache-2.0 preference established in `specs/pose-model-upgrade.md`. |
| **Open-vocabulary zero-shot detectors** | `OWLv2-base` / `Grounding DINO` / `Florence-2` ONNX | Apache-2.0 / MIT | `300–900 MB` fp16; heavy transformer latency | **Not recommended for default pipeline.** Too heavy for single-stage residency alongside `RTMO-l` + `ViTPose` + `SigLIP-2` + `Qwen3-VL-2B`, and poor recall on small motion-blurred pucks in indoor arena lighting. |

**Puck-absence tolerance invariant:**
- A visible puck in the corridor is a **positive bonus** (up to `5%` hypothesis weight) and enriches Loupe overlays and `puck_in_flight` phase confidence.
- **Failure to detect a puck must never reject or heavily penalize an otherwise exceptional panoramic shot.** In youth/junior hockey at `1/640s–1/1250s`, a black vulcanized puck against dark spectator seats, skate boots, or boards is frequently blurred or occluded even in Pulitzer-caliber frames.

---

## 6. Ultra-Wide Automatic Cropping (`"panoramic_action"`)

Ultra-wide automatic cropping is a core capability of Panoramic Action. It extends `src/lib/smartCrop.ts` with a new `CropShotProfile`: **`"panoramic_action"`**.

### 6.1 Target Aspect Ratio Ladder & Operating Range

Using `16:9` (`1.78:1`) as the conservative reference ratio, panoramic hockey action targets **2× to 3× wider** compositions (`3.56:1` through `5.33:1`):

| Aspect Ratio | Decimal Ratio | Role in Solver |
|---|---:|---|
| `16:9` | `1.78:1` | Reference ratio & conservative fallback (steep diagonal / tall play) |
| `21:9` | `2.33:1` | Moderate panoramic composition |
| `3:1` | `3.00:1` | Wide offensive play |
| **`32:9`** | **`3.56:1`** | **Preferred cinematic action (lower bound of preferred range)** |
| **`4:1`** | **`4.00:1`** | **Strong panoramic composition** |
| **`40:9`** | **`4.44:1`** | **Extended action corridor** |
| **`5:1`** | **`5.00:1`** | **Very wide offensive play** |
| **`48:9`** | **`5.33:1`** | **Extreme panoramic composition (upper bound of preferred range)** |

- **Continuous optimization:** The solver optimizes continuously over `r ∈ [1.78, 5.33]` (e.g., dense grid at `0.05`–`0.10` ratio steps plus the exact 8 reference ratios, with an optional tiny tie-break preference toward clean canonical ratios within `±0.08` so arbitrary `3.97:1` vs `4.00:1` differences snap cleanly when compositionally indistinguishable).
- **No social-media distortion:** Panoramic action **never** applies Instagram `4:5` portrait, `1:1` square, or conventional `4:3` social constraints — even when global `EnhanceCropMode === "adaptive"`.

### 6.2 Reference Pixel Retention (Canon EOS 7D Mark II, `5472 × 3648`, 20.0 MP)

Preserving full horizontal width (`sw = 5472 px`) while aggressively cropping dead vertical space retains high horizontal detail even at `48:9`:

| Crop Ratio | Output Dimensions (`sw × sh`) | Output Megapixels | Vertical Retention | Horizontal Retention |
|---|---:|---:|---:|---:|
| Original (`3:2`) | `5472 × 3648` | `20.0 MP` | `100%` | `100%` |
| `16:9` (`1.78:1`) | `5472 × 3078` | `16.8 MP` | `84.4%` | `100%` |
| `3:1` (`3.00:1`) | `5472 × 1824` | `10.0 MP` | `50.0%` | `100%` |
| `32:9` (`3.56:1`) | `5472 × 1539` | `8.4 MP` | `42.2%` | `100%` |
| `4:1` (`4.00:1`) | `5472 × 1368` | `7.5 MP` | `37.5%` | `100%` |
| `5:1` (`5.00:1`) | `5472 × 1094` | `6.0 MP` | `30.0%` | `100%` |
| `48:9` (`5.33:1`) | `5472 × 1026` | `5.6 MP` | `28.1%` | `100%` |

### 6.3 Panoramic Safety Hull (`S_pano`) & Hard Constraints

Before evaluating any crop rectangle, build an inviolable union hull **`S_pano`** using the same COCO-17 equipment expansion primitives already defined in `specs/enhance-auto-crop.md` §4.1 (`buildSafetyGeometry` in `src/lib/smartCrop.ts`), applied to **every participating anchor**:

1. **Shooter safety box (`S_shooter`):**
   - Helmet crown + wire cage (`eyeMidY - 1.35 * headUnit` or `box.y1 - 0.02 * boxH`).
   - Full skate blades when ankles are unclipped (`maxAnkleY + 0.38 * shinLen`).
   - Extended gloved hands (`+0.40 * |wrist - elbow|`) and **stick-release / windup envelope**: expand horizontally toward the corridor by `+0.25–0.35 * torsoLen` (and behind the shooter by `+0.18 * torsoLen` during `windup` so a cocked slapshot stick blade is not amputated).
2. **Goalie & goal safety box (`S_goalie_goal`):**
   - Goalie mask/helmet top + crossbar clearance (`+0.10–0.14 * goalieH` above mask, or unioned with detected `goalStructure.box.y1`).
   - Extended butterfly pads, blocker, and catching glove (`+0.20–0.25 * goalieW` laterally, plus skate/pad bottom `+0.10 * goalieH`).
   - Relevant goalposts and crossbar whenever `goalStructure` is detected.
3. **Corridor & participants:**
   - Union `S_corridor` spanning `corridor.bounds`, any `puck.box` (padded by `±0.015` normalized margin), and **participating defenders** (`corridor.defenderIndices`, protecting their heads and skates where they vertically fall within `1.25×` of the shooter–goalie vertical envelope; distant upper-rink bystanders outside the play band are excluded so they don't bloat the crop).
4. **Hard invariants (`S_pano` = union of above):**
   - `crop.x1 <= S_pano.x1`, `crop.x2 >= S_pano.x2`, `crop.y1 <= S_pano.y1`, `crop.y2 >= S_pano.y2`.
   - **Never** distort, stretch, or synthetically outpaint/expand image pixels — strictly axis-aligned lossless pixel slicing of the oriented frame.
   - **Avoid** cutting the shooter's stick during release, slicing goalie pads/gloves during a save, removing the goal destination, clipping a detected puck, leaving excessive empty foreground ice or upper spectator clutter, or introducing unnecessary horizontal zoom.
   - **Bypass `team_or_wide_group` skip guard:** In `computeSmartCrop()`, when `panoramicAction.isCandidate && panoramicAction.confidence >= PANO_CROP_MIN_CONFIDENCE` (or operator confirmed), dispatch to `"panoramic_action"` **before** the `playerCount >= 4` `team_or_wide_group` skip rule (which is designed to protect posed team photos, not wide game action). Still respect `actions.includes("team")` posed-team protection.

### 6.4 Adaptive Positioning & Continuous Candidate Solver

Action often occurs high in the frame (shot from the far boards/slot) or low in the frame (near-side rush). The solver tracks the play's vertical centroid dynamically:

1. **Candidate generation:**
   - Horizontal width candidates: start with `w = 1.0` (100% horizontal retention — strongly preferred!), plus bounded horizontal trims `w ∈ {0.96, 0.92, 0.88, 0.84, 0.78}` **only** when `S_pano` leaves large dead margins on the left/right edges (e.g., empty boards or bisecting edge bystanders) and horizontal zoom stays within ISO limits.
   - Continuous aspect candidates: sweep `r` across `{1.78, 2.0, 2.33, 2.67, 3.0, 3.25, 3.56, 3.8, 4.0, 4.2, 4.44, 4.7, 5.0, 5.33}` plus exact `S_pano`-tight ratio `r_hull = (w * nativeAspect) / minValidH_with_margins`, computing `h = (w * nativeAspect) / r`.
   - Vertical placement `y1`: anchor around `S_pano`'s vertical bounds with asymmetric breathing room — slightly more headroom above helmets/crossbar (`~10–14%` of `h`) and clean ice grounding below skates/pads (`~10–14%` of `h`, preserving ice spray & crease lines) — testing small vertical nudges `Δy ∈ {-0.03, -0.015, 0, +0.015, +0.03}` clamped inside `[0, 1 - h]` while strictly satisfying `S_pano`.
   - Horizontal placement `x1` (when `w < 1.0`): center `S_pano` with subtle directional lead room behind the shooter and beyond the goal frame, penalizing edge bisection of non-participating bystanders (`20%..80%` box cut, reusing `smartCrop.ts` edge-cleanliness logic).
2. **Graceful fallback to less extreme aspect ratio:**
   - If the required height `h_min = S_pano.h + minHeadroom + minFootroom` exceeds `(w * nativeAspect) / 3.56` (e.g., on a steep diagonal shot or close-range rush), ultra-wide ratios (`3.56:1..5.33:1`) are automatically infeasible and the solver seamlessly selects the cleanest wider-feasible ratio (`3:1`, `21:9`, or `16:9`) rather than chopping helmets or skates!
3. **Multi-objective candidate score `J_pano(rect)` (weights are starting hypotheses):**

| Objective Term | Hypothesis Weight | What It Measures |
|---|---:|---|
| **Action coverage & anchor preservation** | `0.22` | Full containment of `S_pano` + comfortable headroom (`10–14%`) and skate/pad footroom (`10–14%`) with zero joint/equipment clipping. |
| **Empty-space reduction** | `0.16` | Aggressive removal of non-action vertical dead space (upper arena rafters/crowd, excessive empty foreground ice) while keeping corridor negative space intact. |
| **Horizontal utilization** | `0.15` | Rewards keeping `w` near `1.0` (`penalizes unnecessary horizontal zoom`); favors wide horizontal span of the shooter-to-goalie story (`S_pano.w / w ∈ [0.58, 0.88]`). |
| **Aspect-ratio preference** | `0.14` | Smooth plateau peaking across the preferred panoramic operating band **`[3.56, 5.33]`**, tapering gracefully through `[2.33, 3.56)` down to `16:9` (`1.78`) fallback. |
| **Vertical composition** | `0.10` | Clean vertical centering of the action band (`S_pano` vertical fill `0.62–0.78` of `h`), avoiding awkward upper-bar or bottom-ice imbalance. |
| **Visual balance & edge cleanliness** | `0.09` | Balanced left/right breathing margins outside Shooter and Goalie/Goal; penalizes frame edges bisecting bystanders or officials. |
| **Interaction readability** | `0.08` | Corridor sightline cleanliness and unobstructed relationship between Anchor A, defenders, and Anchor B. |
| **Output resolution headroom** | `0.06` | Smoothly prefers higher output pixel count (`sw × sh`) and larger effective player pixel heights when composition scores tie. |

### 6.5 Dedicated Panoramic Resolution Policy

The existing landscape resolution floor in `src/lib/smartCrop.ts` (`MIN_SHORT_EDGE_PX = 1200`, `MIN_LONG_EDGE_PX = 1600`) **breaks ultra-wide cropping**: on a 20 MP `5472×3648` EOS 7D Mark II frame, `5:1` (`5472×1094`) and `48:9` (`5472×1026`) have `sh < 1200` and would be falsely rejected despite having `5.6–6.0 MP` and crisp 5K horizontal resolution!

**Proposed Panoramic Resolution Policy (applies strictly when `profile === "panoramic_action"` and `aspect >= 2.2`):**

| Constraint | Hard Floor (Reject Tighter Ratio) | Preferred Target | Rationale |
|---|---:|---:|---|
| **Minimum horizontal width (`sw`)** | `2400 px` (originals) / `1920 px` (embedded RAW preview fallback) | `>= 3840 px` (4K+ width) | Preserves panoramic print & widescreen display crispness; never upscale. |
| **Minimum vertical height (`sh`)** | `720 px` (`>= 800 px` if `ISO > 6400`) | `>= 1000 px` | Enables `5:1` (`5472×1094`) and `48:9` (`5472×1026`) on 20 MP bodies while blocking tiny ribbon slivers on low-res previews. |
| **Effective player height (`min(shooterPxH, goaliePxH)`)** | `>= 110 px` | `>= 180 px` | Prevents ultra-distant arena wide shots where players dissolve into unrecognizable blobs. |
| **ISO-scaled max horizontal zoom (`origW / sw`)** | `ISO <= 1600`: `1.45×`<br>`1600 < ISO <= 4000`: `1.30×`<br>`4000 < ISO <= 8000`: `1.18×`<br>`ISO > 8000`: `1.10×` | `1.00×` (full width) | Vertical cropping does **not** enlarge pixel grain at a fixed display width, whereas horizontal cropping magnifies high-ISO rink noise. Decouple horizontal zoom limit from vertical trim! |
| **Minimum megapixel floor** | `>= 2.0 MP` (preview) / `>= 3.5 MP` (full-res original) | `>= 5.5 MP` | Guarantees print/display viability across web banners, 5K monitors, and panoramic prints. |

---

## 7. Specialized Photographic Ranking (`panoramicScore: 0..100`)

### 7.1 Dual-Score Architecture & Experimental Hypothesis Weights

Keep the existing player-centric `finalScore` (`computePhotoScores` in `src/lib/portfolioRanker.ts`) completely intact for baseline comparison, non-panoramic frames, and regression auditing. Add a dedicated **`panoramicScore` (`0..100`)** computed whenever `panoramicAction.isCandidate` is true.

| Component | Hypothesis Weight | Primary Signals |
|---|---:|---|
| **1. Shooter sharpness & technical quality** | `20%` | Shooter hi-res ROI sharpness (or preview fallback), exposure on shooter, effective pixel height |
| **2. Goalie sharpness & technical quality** | `15%` | Goalie hi-res ROI sharpness (or preview fallback), crease exposure, effective pixel height |
| **3. Shooting posture & release** | `15%` | Shooter `shootingReach`, weight transfer, stick-arm extension, SigLIP `effortScore`, follow-through |
| **4. Goalie reaction** | `10%` | Goalie `goalieSave`, lateral pad/glove/blocker reach, SigLIP `goalieSaveScore` |
| **5. Action corridor & spatial relationship** | `15%` | Horizontal separation, directional alignment, corridor readability, defender/screen storytelling, `netActionScore` |
| **6. Decisive-moment evidence** | `10%` | `ShotOnGoalPhase` priority (`release`, `puck_in_flight`, `save`, `deflection`, `goal`), SigLIP `panoShotOnGoalScore`, burst-context peak cue |
| **7. Panoramic composition quality** | `10%` | `J_pano(recommendedCrop)` quality, band compactness, clean margins, aspect suitability |
| **8. Puck visibility & supporting evidence** | `5%` | Detected puck in corridor (Stage C or hi-res edge cue) + ice-spray / puck-release cues |

> **All 8 weights are uncalibrated experimental hypotheses.** On **defensive** panoramic plays (target-team goalie vs opponent shooter, §11), test swapping or balancing the shooter/goalie technical weights (`15% / 20%` vs `20% / 15%`) and posture/reaction weights (`10% / 15%` vs `15% / 10%`) during local calibration so our goalie's save quality leads defensive rankings.

### 7.2 Missing-Evidence Normalization

Optional signals (e.g., Stage C puck detection disabled, or `goalStructure` occluded) must not distort scores or create artificial ceilings:

- **Distinguish "unmeasured / unavailable" from "measured absent":**
  - If **puck detector is not run** (`puckEvidence === null`): do **not** score it `0` (which would cap all v1 panoramic photos at `95`). Instead, renormalize the remaining available weights `w_i / Σ_{j ∈ available} w_j` so `panoramicScore` still spans `0..100`, while recording `effectiveWeightCoverage` (e.g., `0.95`).
  - If **puck detector ran and found a confident puck**: award its `5%` positive contribution directly; if it ran and found no puck, treat puck as neutral baseline (`~40–50`) rather than a harsh penalty, honoring the puck-absence tolerance invariant (§5.3).
  - If **goalie is occluded** (`goalie === null`, only `goalStructure` visible): renormalize or assign a conservative reduced confidence factor (`confidence *= 0.80`) so an unconfirmed empty-net guess cannot outrank a verified dual-anchor shot on goal.

### 7.3 Panoramic Penalty Relaxation & Preserved Technical Quality Gate

When `panoramicAction.confidence >= PANO_RANK_CONFIDENCE_THRESHOLD` (hypothesis: `0.55`):

| Property | Legacy Player-Centric Behavior | Panoramic Action Behavior |
|---|---|---|
| Small individual subject (`boxH < 0.18`) | `distant_wide` (`framingScore 15–35`) + `-10` penalty | **Exempt** from `distant_wide` penalty; scored on panoramic band fill & separation |
| Low face occupancy / no visible eyes | Heavy `faceEyes` loss (16% default weight) | **Exempt** from frontal-eye penalty; side/three-quarter profiles along the shooting lane are ideal |
| Large horizontal separation / off-center subjects | `horizontalBalance` favors `cx ≈ 0.50` | **Rewarded** when anchors sit near opposite flanks/thirds (`Δx ∈ [0.32, 0.78]`) |
| Wide framing & intentional negative space | Penalized as low subject area | **Rewarded** when open ice cleanly links shooter and goalie |
| Multiple participating players | Can reduce single-subject clarity | **Contextualized** — screens & defenders in corridor enrich storytelling |
| **Blurry / out-of-focus participants** | Strict blur gate (`0..24.9` cap below `minSharpnessGate = 44`) | **Strictly preserved!** A blurry wide shot remains capped in `0..24.9` based on **joint subject sharpness** — never promoted just because a shooter and goalie exist in frame. |

### 7.4 Joint Subject Quality (Competing Hypotheses)

Evaluate technical sharpness across **both** principal participants (`S_A` = shooter sharpness, `S_B` = goalie sharpness, preferably from hi-res verification §8):

1. **Hypothesis J1 — Weighted Arithmetic Mean:**
   `S_arith = w_A * S_A + w_B * S_B` (e.g. `w_A = 0.57, w_B = 0.43` offensive; reversed for defensive).
   *Risk:* Allows a tack-sharp shooter (`90`) paired with a completely out-of-focus goalie (`22`) to score `60.8`.
2. **Hypothesis J2 — Weighted Harmonic Mean (Recommended Starting Default):**
   `S_harm = 1 / (w_A / max(1, S_A) + w_B / max(1, S_B))`.
   *Behavior:* Rewards dual sharpness (`90` & `88` -> `89.1`) while strongly penalizing one critically soft anchor (`90` & `22` -> `38.6`, cleanly catching missed-focus frames).
3. **Hypothesis J3 — Minimum-Gated Mean with Consistency Bonus:**
   `S_minGate = 0.70 * S_arith + 0.30 * min(S_A, S_B) + consistencyBonus` where `consistencyBonus` rewards `|S_A - S_B| <= 15`.
4. **Effective detail factor:** Scale or flag when `min(shooterPxH, goaliePxH) < 150 px` at original resolution so high-pixel-density shots beat heavily cropped distant frames of equal edge contrast.
5. **Intentional motion-blur allowance (opt-in / bounded):** In hockey, a `1/640s` slapshot can produce tack-sharp torso/helmet + goalie (`S_goalie >= 75`, `S_shooter_torso >= 68`) with intentional stick/glove/puck motion blur. Because `evaluateFramedPlayerSharpness` measures head + torso (not stick blade), crisp bodies with blurred sticks already pass naturally. For deliberate panning shots where one anchor has moderate motion blur (`S_other >= 36`) while the primary anchor is crisp (`>= 75`) and decisive-moment confidence is high (`>= 0.75`), test a soft floor relaxation (`motionBlurAllowance`) locally rather than disabling the blur gate.

### 7.5 Unified Competition Against Player-Centric Ranking

To let panoramic winners compete fairly in unified game ranking without distorting ordinary photos:
- Non-panoramic photos (`confidence < 0.40`): `effectiveScore = playerFinalScore` (exact zero-regression baseline!).
- High-confidence panoramic photos (`confidence >= 0.55`, passing joint blur gate): evaluate competing arbitration rules locally:
  - **Rule R1 (Max arbitration):** `effectiveScore = Math.max(playerFinalScore, panoramicScore)` (preserves high close-up scores while lifting true panoramic shots).
  - **Rule R2 (Smooth confidence blend):** `α = clamp01((confidence - 0.40) / 0.30)`, `effectiveScore = (1 - α) * playerFinalScore + α * Math.max(playerFinalScore, panoramicScore)`.
- Always persist **both** `finalScore` (player-centric) and `panoramicAction.scoreBreakdown.panoramicScore` so the UI and evaluator can sort or inspect either independently.

---

## 8. High-Resolution Focus Verification (Selective Second Pass)

### 8.1 Why `768 px` Previews Are Insufficient

On a `5472×3648` original downsampled to `768×512`:
- A shooter occupying `14%` of frame height is only **`72 px` tall** (helmet/head `~11 px`).
- A goalie in butterfly at `11%` height is only **`56 px` tall**.
- Downsampling aliases fine jersey-fabric, cage-wire, and skate-edge frequencies, compressing sharp and slightly soft subjects into nearly identical Laplacian/gradient readings.

### 8.2 Selective Bounded ROI Verification Workflow

Triggered **only** for promising Stage-A/B panoramic candidates (e.g., `panoramicAction.isCandidate && geomScore >= 0.45`, capped at `maxHiResVerifyPerGame = 150` candidates per game, sorted by Stage-A/B priority, skipping manual rejects):

1. **Zero full-RAW demosaic:** Reuse `inspectPhotoContainer(file, fileName)` (`src/lib/canonContainer.ts`) to slice the camera's **embedded full-resolution preview JPEG** (for CR3/CR2) or read the paired camera `.JPG` directly — identical to `enhancePicks.ts`.
2. **Bounded ROI extraction in `MetricsWorkerPool`:**
   - Map `shooter.box` and `goalie.box` (each padded by `15%`) into oriented full-frame pixel coordinates `(sx, sy, sw, sh)`.
   - Decode targeted ROIs using `createImageBitmap(previewBlob, sx, sy, sw, sh)` (handling EXIF orientation cleanly via oriented canvas fallback when `orientation !== 1`), capping each ROI canvas at `<= 512 px` on its long edge so memory stays tiny (`<= 1 MB` per ROI vs `80 MB` for a full 20 MP RGBA buffer!).
3. **Independent anchor sharpness measurement:**
   - Run `evaluatePlayerSharpnessOnRgba` (with keypoints remapped into ROI-local `[0, 1]` coordinates) independently on the **shooter ROI** and **goalie ROI**.
   - Optionally extract a `256 px`-tall strip around the corridor midpoint if a candidate puck or stick-blade release region is flagged, measuring local contrast/edge crispness.
4. **Update & cache:**
   - Store `shooter.sharpnessHiRes`, `goalie.sharpnessHiRes`, `hiResVerified: true`, and recompute `jointSharpness` + `panoramicScore` in `ComputeWorker`.
   - Persist ROI sharpness scalars in IndexedDB (`studio-v1`) keyed by photo `fingerprint` so re-ranking or adjusting weights never re-decodes source files.
5. **Architectural safety:**
   - Uses existing `MetricsWorkerPool` (2–4 workers, max 2 files in flight/worker), fully cancelable via `AbortSignal` / pause token.
   - **Never** decodes full-resolution originals for ordinary non-panoramic frames.
   - Local evaluation (§16) must explicitly benchmark incremental wall-clock ms/candidate against Precision@K / keeper-selection lift before enabling by default.

---

## 9. Decisive-Moment Classification (`ShotOnGoalPhase`)

Model the temporal and visual arc of a shot on goal across 10 phases:

| Phase | Visual / Kinematic Evidence | Temporal / Burst Cue | Photographic Priority (Hypothesis) |
|---|---|---|---:|
| **`approach`** | Skater striding toward zone, stick low/carrying, goalie tracking upright | Precedes `windup` / `release` | Low-Medium |
| **`windup`** | High backswing / cocked stick, loaded hip/torso coil, weight on back leg | Peak pre-release `shootingReach` | High |
| **`release`** | Full forward weight transfer, extended shooting arms, stick flex/follow-through, puck leaving blade, ice spray | Follows `windup`; sudden shooter wrist displacement | **Peak** |
| **`puck_in_flight`** | Shooter in follow-through, puck visible mid-corridor, goalie initiating reach | Between `release` and `goalie_reaction`/`save` | **Peak** |
| **`deflection`** | Defender or attacker stick intersecting corridor trajectory, abrupt goalie re-adjustment | Mid-corridor contact frame | Very High |
| **`goalie_reaction`** | Goalie lunging laterally, glove/blocker extending, pads sliding with ice spray | Follows `release` by `1–3` frames (`100–350 ms`) | **Peak** |
| **`save`** | Glove/blocker/pad contact stopping puck, rebound spray, goalie fully stretched | Peak goalie extension + high `goalieSaveScore` | **Peak** |
| **`goal`** | Puck clearly crossing goal line / inside net mesh + net bulge/ripple | Must be corroborated (see guard below!) | **Peak** |
| **`aftermath`** | Raised arms / celebration, goalie glancing back, players dispersing | High SigLIP `reactionScore` following shot frames | Medium-High |
| **`unknown`** | Insufficient kinematic/semantic/temporal evidence | Default fallback | Neutral |

### Goal-Assertion Epistemic Guard

**Never assert `phase: "goal"` from a single ambiguous frame.** In still hockey photography, a dramatic save and a goal look nearly identical at the crease. Require **either**:
1. High-confidence visual evidence of the puck inside the goal net / behind the goal line (from optional Stage C or operator label), **OR**
2. Corroborated burst sequence evidence: a shot/crease frame followed within `<= 2.5 s` by a verified `aftermath` / celebration spike (`siglipMoments.reactionScore >= 70` or `poseScores.celebration >= 55` on the attacking team).

Without such corroboration, classify ambiguous net-front outcomes conservatively as `"save"`, `"goalie_reaction"`, or `"unknown"`.

---

## 10. Burst-Aware Action Analysis

A panoramic shot-on-goal sequence commonly spans 6–10 frames at 10–14 fps (`Canon EOS 7D Mark II` = 10 fps, `~100 ms` per frame):

| Frame | Event | Photographic Significance |
|---|---|---|
| **A** | Shooter approaches | Establishes play |
| **B** | Shooter winds up | Anticipation |
| **C** | Stick fully loaded | Peak athletic posture |
| **D** | Puck released | Decisive instant |
| **E** | Puck in flight | Complete spatial story |
| **F** | Goalie extends | Defensive reaction |
| **G** | Save or goal | Outcome |
| **H** | Players react | Emotional resolution |

### 10.1 Coordination with `assignBursts` and `docs/distinct-bursts.md` (`distinct-v1`)

Preserve `docs/distinct-bursts.md`'s core scope invariant: **do not split `burstId` artificially to manufacture diversity** (splitting `burstId` alters Loupe comparisons, identity propagation, learning groups, and portfolio burst caps).

Instead, extend local burst survival cleanly in `assignBursts` (`src/lib/sdScanner.ts`) + `src/lib/burstSelection.ts`:

1. **Detect before burst elimination:** Because Stage A panoramic geometry runs inside Layer 2A (`layer2_pose`), **before** `grouping_bursts`, every posed frame in a sub-burst already carries `panoramicAction.isCandidate`, `geomScore`, anchor boxes, and preliminary phase cues when `assignBursts` executes!
2. **Panoramic phase-preserving survival policy:** When a sub-burst contains `>= 2` eligible (non-rejected, non-blurry) Stage-A panoramic candidates:
   - **Slot 1 (Protected technical leader):** Keep the highest joint-sharpness panoramic frame (or control leader if non-panoramic) — never lose the technically crispest shot.
   - **Slot 2 (Decisive phase / Distinct slot):** Coordinate directly with `distinct-v1`'s pose-novelty guard: if Slot 2 repeats Slot 1's phase/pose, promote the best sharp alternative representing a **distinct decisive phase** (e.g., if Slot 1 is `windup` Frame C, promote `release`/`puck_in_flight` Frame D/E or `goalie_reaction`/`save` Frame F/G) provided its joint sharpness sits within a strict tolerance margin (`jointSharpness >= slot2Sharpness - 6`, matching `distinct-v1`'s focus margin!).
   - **Optional bounded Slot 3 (Competing Hypothesis B-S3):** For bursts containing *both* a strong shooting peak (`windup`/`release`) AND a strong crease peak (`goalie_reaction`/`save`) separated by `>= 2` frames, test allowing up to `3` local survivors (bounded globally by a small panoramic SigLIP reserve so total SigLIP cost stays within `<= 10%` overhead) vs keeping the strict `2`-slot budget.
3. **Lightweight adjacent-frame corroboration (No Full Video Tracker):**
   - Within the same `burstId`, compare `(frame[t-1], frame[t], frame[t+1])` using already-computed anchor coordinates (zero extra image decoding!):
     - **Shooting direction confirmation:** If shooter wrist moves toward Anchor B from `t-1 -> t` and torso shifts forward, boost `release` confidence.
     - **Goalie reaction confirmation:** Lateral shift of Anchor B's box/wrists (`|Δx_goalie|` or arm spread increase from `t -> t+1`) corroborates `goalie_reaction`/`save`.
     - **Phase ordering consistency:** Monotonic progression `approach -> windup -> release -> goalie_reaction -> aftermath` resolves ambiguous single-frame classifications without optical flow or video tracking.
4. **Sharpness vs. decisive-moment trade-off in Pass 3:**
   - Mirror `portfolioRanker.ts`'s existing `PASS3_BURST_MOMENT_SCORE_BAND = 3.0` / `PASS3_BURST_MOMENT_MIN_GAIN = 6.0` pattern: within a panoramic burst, a decisive `release`/`puck_in_flight`/`save` frame can beat an `approach`/`aftermath` frame when its joint sharpness stays within `<= 4–5` points and decisive-moment evidence is clearly superior (`>= +6` pts).
5. **No redundant final selections:** In `selectGamePortfolio()`, enforce `maxPerBurst = 1` (plus a short play-level temporal deduplication window of `~2.0 s` for panoramic shots of the same scoring opportunity) unless the photographer explicitly pins multiple frames of the sequence.

---

## 11. Target-Team Relevance (Offensive & Defensive Narratives)

Hockey Pic Studio supports **both** sides of a scoring play as first-class narratives:

| Perspective | Anchor Roles | Ranking Emphasis | Target-Team Roster Check (Qwen3-VL) |
|---|---|---|---|
| **`offensive`** | Shooter = Target Team (`teamJersey`); Goalie = Opponent | Shooting technique, release mechanics, scoring threat, shooter sharpness (`20%`) | Crop & read **Shooter's** jersey number |
| **`defensive`** | Goalie = Target Team (`teamJersey`); Shooter = Opponent | Goalie positioning, butterfly/glove extension, save difficulty, goalie sharpness (`20%`) | Crop & read **Goalie's** jersey number (or goalie roster backfill) |
| **`neutral`** | `teamJersey` unset, or anchor jersey unclear | Balanced default weights; no opponent penalty | Inspect both anchors if within VLM budget |
| **`opponent_only`** | Both Shooter and Goalie confidently identified as Opponents | Eligible for standard opponent penalty (`OPPONENT_JERSEY_PENALTY`), never overriding manual pins | Deprioritized behind target-team frames |

### Fixing Premature Opponent Suppression

Today, `isMainPlayerOpponentByJersey(photo)` (`src/lib/teamJersey.ts`) inspects **only** `photo.layer2.jerseyColor` of the single `primarySubjectBox`. On a defensive panoramic shot where an opposing skater is closer to the camera (larger box -> becomes `primarySubject`) while our goalie makes a diving save across the crease:
- `computePreSemanticPriority` (`src/pipeline/recoveryPlanner.ts`) subtracts `OPPONENT_JERSEY_PENALTY = 200`, starving the photo before SigLIP ever runs.
- `selectPreSiglipCandidates` excludes it from the `10%` action-cue reserve (`hasGenuinePoseCueEvidence` checks `!isMainPlayerOpponentByJersey(photo)`).
- `selectGamePortfolio` (`src/lib/portfolioRanker.ts`) applies `OPPONENT_JERSEY_PENALTY = 12`.

**Proposed fix:**
1. Measure `jerseyColor` per anchor (`shooter.jerseyColor`, `goalie.jerseyColor`) during Layer 2A using existing `measureJerseyColor()`.
2. Add helper `hasTargetTeamPanoramicAnchor(photo)`: returns `true` if `teamJersey` is set and **either** `shooter.jerseyColor === teamJersey` **or** `goalie.jerseyColor === teamJersey` (or either matches a confirmed target-team `MatchedPlayer`).
3. When `panoramicAction.isCandidate && hasTargetTeamPanoramicAnchor(photo)`:
   - Suppress the `-200` pre-SigLIP opponent penalty and admit the photo into the panoramic / action-cue reserve.
   - Suppress `OPPONENT_JERSEY_PENALTY = 12` in Layer 4 selection.
   - Point Layer 3B `Qwen3-VL-2B` (`jerseyCropBox`) at the **target-team anchor** (shooter on offensive plays, goalie on defensive plays), preserving existing verified roster attribution rules (`isConfirmedMatch`, never promoting unverified pose guesses to confirmed roster coverage).

---

## 12. Portfolio Integration (`selectGamePortfolio`)

Integrate Panoramic Action into Layer 4 (`src/lib/portfolioRanker.ts`) without breaking Pass 1/2 roster coverage guarantees:

1. **Composition category:** Treat verified panoramic action frames (`confidence >= 0.55` or operator-confirmed) as a distinct composition category alongside existing `FramingType` and `HockeyPoseArchetype` buckets.
2. **Pass 1 & Pass 2 protection:** Confirmed target-team player minimums (`minPortraitsPerPlayer = 1`, `minBodyPerPlayer = 1`, `preferredMinPerPlayer = 2`) remain inviolable. A panoramic action photo with a confirmed target-team shooter or goalie counts cleanly as a whole-body/action photo for that player without replacing their close-up portrait minimum.
3. **Pass 3 soft diversity bonus (no hard quotas in v1):**
   - **Avoid mandatory panoramic quotas** until local game evaluation proves both prevalence and yield (some games may contain 0 true panoramic shots; others may contain 15).
   - Instead, add a **soft diminishing-returns diversity bonus** in Pass 3 (analogous to `POSE_TARGET_SHARE`) targeting balanced representation of both `offensive` and `defensive` panoramic plays when high-quality panoramic candidates exist (e.g., `+3` to `+5` effective points for the first few distinct offensive/defensive panoramic plays, tapering to `0` past ~`8–10%` of the 200-photo album).
4. **Play-level deduplication:** Prevent multiple frames of the same scoring opportunity from consuming multiple Pass 3 slots by deduplicating across `burstId` and adjacent bursts within `<= 2.0 s` sharing the same `(playDirection, perspective)` unless manually pinned.

---

## 13. Gallery, Loupe & Operator Experience

### 13.1 Gallery Filters, Sorting & Variable-Height Layout (`PhotoGrid.tsx`)

- **New filters (integrated into `GalleryFilter` / `photoPresentation.ts`):**
  - `Panoramic Action` (all confirmed/high-confidence panoramic photos)
  - `Shot on Goal` (subtype filter)
  - `Offensive Pano` & `Defensive Pano` (perspective filters)
  - Phase chips (`Windup`, `Release`, `In Flight`, `Save`, `Goal`, `Aftermath`)
- **New sort option (`GallerySort`):**
  - `Panoramic score` (sorts by `panoramicAction.scoreBreakdown.panoramicScore` descending, keeping non-panoramic frames below)
- **Full-width / multi-column variable-height gallery presentation:**
  - *Problem with current `PhotoGrid.tsx`:* Uniform `MIN_CARD_WIDTH = 216 px` columns render a `4.44:1` panoramic crop at `216 × 49 px` — unreadable for focus or action evaluation.
  - *Proposed layout:* In standard gallery view (and especially in the Panoramic filter view), allow panoramic-cropped cards (`aspectRatio >= 2.3`) to **span multiple grid columns** (e.g., `2` columns for `2.3:1–3.2:1`, `3–4` columns or full row width for `>= 3.5:1`) with a bounded row height (`~180–260 px` on desktop) so ultra-wide compositions read cinematically while preserving arrow-key navigation, selection badges, and virtualized scrolling performance.

### 13.2 Loupe Overlays & Inspection (`LoupeModal.tsx`)

Extend `LoupeModal.tsx`'s existing SVG overlay and crop preview controls:

- **View modes:** `Panoramic Crop` (default for active panoramic photos), `Original Full Frame`, and `Split / Before-After Compare` toggle (keyboard shortcut).
- **Toggleable technical overlay layers:**
  - **Shooter box** (accent badge + role label + target/opponent tag + preview/hi-res sharpness pill).
  - **Goalie & Goal boxes** (distinct color + sharpness pill).
  - **Action corridor band & trajectory arrow** (semi-transparent band connecting Anchor A -> Anchor B, highlighting participating defenders).
  - **Puck marker** (rendered **only** when confidently detected; never guessed).
  - **Crop frame rectangle** on the full-frame view showing exact top/bottom trim regions.
- **Metadata strip:** Displays `Panoramic Score`, `Shot Phase`, `Perspective` (`Offensive` / `Defensive`), `Aspect Ratio` (e.g. `4.00:1 (4:1)`), and exact output pixel dimensions & megapixels (e.g. `5472 × 1368 · 7.5 MP · Hi-res focus verified`).

### 13.3 Operator Controls & Reversible Persistence (`operatorEdits.ts`)

All panoramic adjustments are first-class `OperatorFields` patches routed through `recordEdits` / `undoEdits` / `redoEdits` (`OperatorHistory`), preserved across re-runs via `livePhotoFields`, and never overwritten by automatic re-scoring:

1. **Confirm panoramic classification** / **Reject panoramic classification** (overrides automatic detection cleanly).
2. **Select Shooter** / **Select Goalie** (click any detected candidate box in Loupe or draw a manual box; immediately recomputes corridor + crop in `< 5 ms` with zero GPU re-inference!).
3. **Adjust vertical crop position** (drag crop band vertically or nudge slider `verticalOffset`).
4. **Adjust crop height** (expand/tighten `heightScale` within image bounds).
5. **Select preferred panoramic aspect ratio** (`Auto`, `16:9`, `21:9`, `3:1`, `32:9`, `4:1`, `40:9`, `5:1`, `48:9`).
6. **Disable automatic cropping** (reuses existing `disableAutoCrop` toggle) & **Restore recommended crop** (clears `PanoramicOperatorOverride` geometry fields in one undoable step).

---

## 14. Enhanced JPEG Export (`src/lib/enhancePicks.ts`)

Panoramic Action plugs directly into the existing `enhancedJpeg()` and `enhancePick()` pipeline:

1. **Full-frame rink white balance first:** Measure `measureRinkWhiteBalance(fullFrame.data)` on the complete oriented frame *before* slicing the ultra-wide crop, preserving accurate ice neutrality even when a tight panoramic band is dominated by dark boards/jerseys.
2. **Existing tone & contrast curve:** Apply `rebalancePixels(cropped.data, whiteBalance)` identically to standard picks.
3. **Horizontal resolution preservation:** Slice exact integer pixels `(sx, sy, sw, sh)` via `normalizedRectToPixelRect()`, retaining `sw ≈ canvas.width` whenever practical.
4. **Upright EXIF APP1 metadata:** Call `injectOrientedExifApp1(rawBytes, sw, sh)` so Finder, Apple Photos, Lightroom, and print tools read `Orientation = 1` and exact cropped panoramic dimensions (e.g. `5472 × 1368`).
5. **Bypass standard social constraints:** Never force `"panoramic_action"` photos into `4:5` portrait or `1200 px` short-edge landscape clamps.
6. **Non-destructive regeneration:** Original RAW/JPEG files are never modified; panoramic crops can be regenerated deterministically at any time from cached geometry + operator overrides.
7. **Optional dedicated folder structure (opt-in export toggle, default off to preserve existing flat `Enhanced/` compatibility):**
   ```text
   Enhanced/
     Standard/
       R0001_IMG_1234.jpg
     Panoramic/
       R0002_IMG_1240_4x1.jpg
   ```
   (Roster names remain excluded from shareable export filenames, honoring `availableName` in `src/lib/enhancePicks.ts`.)

---

## 15. Personalized Learning Integration (`src/learning/`)

### 15.1 Versioned Feature Schema (`FEATURE_VERSION = "hockey-3"`)

Extend `measurements()` in `src/learning/features.ts` with a version bump (`"hockey-2"` -> `"hockey-3"`) so legacy libraries remain cleanly separated and migratable. **Strict anti-leakage invariant preserved:** numerical input features are derived *only* from deterministic image/pipeline measurements, never from the operator's edits, rank, selection, or trained model outputs on that same photo.

**Proposed panoramic numerical features (14 image-derived features + missingness flags in `missingFeatures`):**

1. `panoConfidence` (`0..1`)
2. `panoSubtypeShotOnGoal` / subtype one-hot indicators (`shot_on_goal`, `breakaway`, `one_timer`, `goalie_save`, `offensive_rush`)
3. `panoPhaseOrdinal` / decisive phase indicators (`windup`, `release`, `puck_in_flight`, `goalie_reaction`, `save`, `goal`)
4. `panoShooterQuality` (`0..1`)
5. `panoGoalieQuality` (`0..1`)
6. `panoJointSharpness` (`0..1`)
7. `panoHorizontalSeparation` (`0..1`, `corridor.horizontalSpan`)
8. `panoCorridorQuality` (`0..1`)
9. `panoPuckVisibility` (`0..1`, missing when detector absent)
10. `panoGoalVisibility` (`0..1`)
11. `panoCropAspectNorm` (normalized over `[1.78, 5.33]`)
12. `panoVerticalCropCenter` (`0..1`, vertical midpoint of recommended crop)
13. `panoFrameRetentionRatio` (`0..1`, `(sw * sh) / (origW * origH)`)
14. `panoPerspectiveOffensive` & `panoPerspectiveDefensive` (binary indicators)

### 15.2 Operator Crop Adjustments & Historical Positive Evidence

- **Operator crop & classification feedback (item 15):** Record manual panoramic actions (`confirm_pano`, `reject_pano`, `adjust_pano_crop` with `{ recommendedAspect, chosenAspect, deltaY, deltaHeightScale }`, `reassign_anchor`) as explicit `CullingDecision` entries in `src/learning/contracts.ts` — **not** as input features of the same photo! Aggregate across past games to learn:
  - Whether the photographer prefers tighter (`4.44:1–5.33:1`) vs more conservative (`3:1–3.56:1`) panoramic aspect ratios,
  - Preferred action phases (`release` vs `save` vs `windup`),
  - Preferred perspective balance (offensive vs defensive).
- **Historical retained panoramic photographs:** Import retained wide/panoramic exports as `HistoricalObservation` (`label: "positive"`, `source: "edited_export" | "published_export" | "retained_original"`). Their output aspect ratio (`width / height >= 2.2`) provides positive-only prior evidence for preferred panoramic aspect-ratio distribution without ever treating un-imported frames as negatives.

---

## 16. Local Laptop-Only Evaluation Protocol

All real-photograph calibration, threshold tuning, and ablation testing **must run locally on the photographer's laptop**. Keep all photographs, annotations, local paths, and derived visual artifacts strictly **outside** the repository.

### 16.1 Required Local Datasets

Assemble a local evaluation corpus split **strictly by game** (never splitting burst siblings or edited derivatives across train/dev/test):

1. Historical retained panoramic hockey photographs (positive-only reference set).
2. Complete unfiltered game directories (natural class imbalance — tests false-positive control!).
3. Multi-frame shooting sequences (`6–12` frames per play).
4. Breakaway sequences.
5. Goalie save sequences (both offensive and defensive perspectives).
6. Goals and immediate celebration/aftermath sequences.
7. Wide photographs containing unrelated skaters (neutral-zone skates, line changes, bench/penalty-box edges).
8. Routine wide-angle rink photographs without a focal scoring event.
9. Difficult real-world conditions: net-front occlusion, plexiglass stanchions, high ISO (`6400–12800`), low rink light, diagonal corner-to-crease plays.

### 16.2 Local Annotation Schema (Stored Outside Git)

```json
{
  "schemaVersion": 1,
  "gameId": "game_2026_local_01",
  "photos": [
    {
      "photoId": "stem_key_or_local_hash",
      "isPanoramicAction": true,
      "panoramicType": "shot_on_goal",
      "perspective": "offensive",
      "shooterBox": { "x1": 0.14, "y1": 0.34, "x2": 0.25, "y2": 0.62 },
      "goalieBox": { "x1": 0.78, "y1": 0.41, "x2": 0.87, "y2": 0.61 },
      "goalBox": { "x1": 0.82, "y1": 0.36, "x2": 0.94, "y2": 0.63 },
      "puckPoint": { "x": 0.48, "y": 0.47, "visible": true },
      "phase": "puck_in_flight",
      "burstPlayId": "play_014",
      "preferredBurstFrame": true,
      "preferredCrop": { "x1": 0.0, "y1": 0.27, "x2": 1.0, "y2": 0.66 },
      "acceptableAlternativeCrops": [
        { "x1": 0.0, "y1": 0.24, "x2": 1.0, "y2": 0.70 },
        { "x1": 0.04, "y1": 0.28, "x2": 0.98, "y2": 0.65 }
      ],
      "shooterSharpnessLabel": "sharp",
      "goalieSharpnessLabel": "sharp",
      "overallKeeper": true,
      "cropAcceptanceRating": "accept_as_is"
    }
  ]
}
```

### 16.3 Evaluation Metrics & Crop-Acceptance Independence

| Area | Quantitative Metrics |
|---|---|
| **Detection** | Precision, Recall, F1 (overall & stratified by `offensive` vs `defensive` and occlusion difficulty) |
| **Anchor identification** | Shooter IoU `>= 0.5` accuracy; Goalie IoU `>= 0.5` accuracy; role-swap error rate |
| **Ranking** | Precision@K, Recall@K, NDCG@K (`K ∈ {10, 25, 50, 200}`) on panoramic keepers and full-game albums |
| **Burst selection** | Photographer-best frame Top-1 & Top-2 agreement; decisive-phase survival rate through `assignBursts` and SigLIP |
| **Action classification** | `ShotOnGoalPhase` accuracy & confusion matrix (especially `save` vs `goal` false-goal rate = target `0%`) |
| **Crop geometry** | Anchor preservation rate (`0%` helmet/skate/stick/pad/goalpost truncation target); corridor containment rate |
| **Crop quality** | **Photographer acceptance rate** (`accept_as_is`, `minor_nudge`, `reject`) & median adjustment magnitude — **measured independently of rectangle IoU**, because multiple vertical positions or aspect ratios (`32:9` vs `4:1`) can be equally photographically valid! |
| **Composition** | Distribution of chosen vs photographer-preferred aspect ratios (`16:9` through `48:9`) |
| **Portfolio** | Panoramic keeper yield in Top 200, offensive/defensive balance, zero regression in ordinary portrait/close-up quality and confirmed roster coverage |
| **Performance** | Incremental wall-clock ms/photo (Stage A, Stage B, Hi-Res ROI verification), peak GPU memory, extra image decodes/game |

### 16.4 Experimental Variants (Controlled Ablation Ladder)

Evaluate all 6 variants on the same frozen, game-split held-out dataset and complete bursts:

1. **V0 — Existing Baseline:** Live `main` pipeline (`e058e73`) unmodified.
2. **V1 — Geometric Panoramic Detection:** V0 + Stage-A `RTMO-l` multi-player anchor & corridor geometry.
3. **V2 — Geometry + Semantic Confirmation:** V1 + Stage-B SigLIP-2 v3 panoramic contrast axes (comparing full-frame vs pano-band).
4. **V3 — Specialized Panoramic Ranking:** V2 + `panoramicScore`, penalty relaxation, anchor-level target-team relevance, and joint sharpness aggregator comparison (J1 vs J2 vs J3).
5. **V4 — Specialized Ranking + High-Resolution Focus Verification:** V3 + selective `MetricsWorkerPool` ROI sharpness verification on original/embedded full-res JPEGs.
6. **V5 — Full Panoramic System:** V4 + burst-aware phase survival, ultra-wide continuous auto-crop (`"panoramic_action"`), and soft-diverse portfolio integration.

**Mandatory regression audit on every variant:** Report delta on (a) ordinary portraits, (b) close-up & full-body single-player action photos, (c) confirmed roster coverage & framing minimums, and (d) warm end-to-end game runtime.

### 16.5 Proposed Local Evaluation CLI & Private HTML Contact Sheet

Consistent with `scripts/eval-ranking.mjs` and `scripts/eval-auto-crop.ts`, future local scripts print **aggregate tables only** by default (no filenames/paths in stdout/JSON unless explicitly requested for local debugging outside git):

```sh
# Ablation benchmark across variants V0..V5 on local game directories
node scripts/eval-panoramic-action.mjs \
  --dir /path/to/hockey-games \
  --annotations /path/to/annotations.json \
  --compare-variants \
  --json

# Multi-ratio panoramic crop geometry & visual contact sheet generator
node scripts/eval-panoramic-crop.mjs \
  --dir /path/to/hockey-games \
  --ratios 3,3.56,4,4.44,5,5.33 \
  --output /path/to/local-report
```

**Private local HTML contact sheet (`/path/to/local-report/contact-sheet.html`, strictly outside git):**
- Renders each candidate side-by-side: (1) original full frame with SVG overlays for Shooter, Goalie, Goal, Action Corridor, Puck, and proposed crop rectangle; (2) live cropped preview at the solver's chosen aspect ratio plus thumbnail strips at candidate ratios (`3:1`, `32:9`, `4:1`, `40:9`, `5:1`, `48:9`); (3) component score breakdown (`shooterSharp`, `goalieSharp`, `hiResVerified`, `phase`, `panoramicScore` vs `finalScore`); and (4) one-click local JSON export of `accept_as_is` / `minor_nudge` / `reject` ratings to accelerate calibration.

---

## 17. Performance, Caching & Cross-Spec Constraints

### 17.1 Preserved System Invariants

- **100% local browser execution** (Chrome/Edge 124+ WebGPU + OffscreenCanvas + File System Access API); zero cloud uploads.
- **Single-stage GPU residency:** Never load a second heavyweight vision model concurrently with `RTMO-l`/`ViTPose`, `SigLIP-2`, or `Qwen3-VL-2B`.
- **Bounded worker concurrency:** Reuse `MetricsWorkerPool` (2–4 workers, max 2 files in flight/worker), `InferenceWorker` (serialized), and `ComputeWorker` (single worker, `< 20 ms` live re-ranking).
- **Explicit fallbacks & cancelability:** Respect pause/cancel tokens at every stage; never fabricate detections when a model falls back.
- **Deterministic ranking & manual overrides:** Identical inputs yield byte-identical scores/crops; manual picks, rejects, roster edits, and panoramic overrides always win.

### 17.2 Decoupled Geometry Caching

Persist `Layer2PoseAnalysis.candidatePoses` and `PanoramicActionAnalysis` (anchors, corridor, SigLIP scores, preview + hi-res ROI sharpness scalars) in IndexedDB (`studio-v1`, keyed by asset `fingerprint` + `panoramicVersion`).

Result: changing preferred panoramic aspect ratio, nudging vertical crop position, reassigning Shooter/Goalie among detected candidates, or adjusting scoring weights runs **purely in `ComputeWorker` in milliseconds** with zero GPU re-inference and zero image re-decoding.

### 17.3 Shared Contracts with Future Group Interaction

Although no standalone Group Interaction specification is yet present on `main`, both features share the same multi-person foundation:

- **Shared `candidatePoses` store:** Both consume the top-8 non-referee `RTMO-l` poses (`box`, `keypoints`, `jerseyColor`, `facingDirX`) retained in Layer 2A — zero duplicate pose inference.
- **Clean compositional boundary:**
  - *Group Interaction / Battle (`multi_player`):* Tight spatial proximity (`IoU >= 0.08` or horizontal gap `<= 0.25×` avg width, per `findInteractingPeers()` in `smartCrop.ts`) -> conventional `3:2` / `4:3` framing.
  - *Panoramic Action (`panoramic_action`):* Wide horizontal separation (`Δx >= 0.22`, spanning `>= 45%` frame width) linking an offensive shooter to a goalie/goal across an action corridor -> ultra-wide `3.56:1–5.33:1` framing.
  - A frame can contain a tight 2-player screen *inside* the corridor of a wider panoramic shot-on-goal; the corridor model includes those participating defenders without triggering conflicting crop profiles (`"panoramic_action"` takes precedence when `confidence >= threshold`).

---

## 18. Worked Examples, Failure Cases & Competing Hypotheses

> **Illustrative worked examples only:** All coordinates and scores below are synthetic Canon EOS 7D Mark II (`5472 × 3648`, `nativeAspect = 1.50`) walkthroughs demonstrating exact algorithm mechanics — **not** empirical results from real photographs.

### 18.1 Worked Example 1 — Offensive Slapshot on Goal (`shot_on_goal`, `release`)

- **Scene:** Target team (navy jerseys) skater releasing a slapshot from left circle; opponent (white) goalie dropping into butterfly on the right; one defender near slot. `ISO 1600`, `1/1000s`, `f/2.8`.
- **Stage A detections (`RTMO-l`):**
  - Player 0 (Shooter): `box = [0.10, 0.36, 0.22, 0.62]` (`h = 0.26`), `shootingReach = 84`, `dirX = +0.85`, `jersey = "color"` (target team).
  - Player 1 (Goalie): `box = [0.80, 0.42, 0.90, 0.61]` (`h = 0.19`), `goalieSave = 79`, `dirX = -0.80`, `jersey = "white"` (opponent).
  - Player 2 (Defender): `box = [0.48, 0.39, 0.57, 0.62]` (`h = 0.23`), inside corridor.
- **Geometry check:**
  - `Δx = 0.85 - 0.16 = 0.69` (strong horizontal separation); `playDirection = +1` (left-to-right).
  - `scaleRatio = 0.26 / 0.19 = 1.37` (valid depth); `slope = |0.515 - 0.49| / (0.69 * 1.5) = 0.024` (nearly level).
  - Shooter faces goalie (`+1 * +0.85 = +0.85`); Goalie faces shooter (`-1 * -0.80 = +0.80`).
  - Perspective: **`offensive`** (Shooter = target team).
- **Stage B + Hi-Res Verification:**
  - `panoShotOnGoalScore = 86`, `effortScore = 82`, `goalieSaveScore = 76`, `netActionScore = 79`.
  - Hi-res ROIs: `shooterSharpHiRes = 86` (`948 px` tall at original resolution vs `133 px` on a `768×512` preview), `goalieSharpHiRes = 81` (`693 px` tall vs `97 px` on preview).
  - Weighted harmonic mean `S_harm = 1 / (0.57/86 + 0.43/81) = 83.8`.
- **Panoramic Crop (`"panoramic_action"`):**
  - Expanded safety hull `S_pano = [0.06, 0.33, 0.95, 0.65]` (`hullH = 0.32`, `hullW = 0.89`).
  - Retaining full width `w = 1.0` (`5472 px`): at `r = 4.00:1`, `h = 1.0 * 1.5 / 4.0 = 0.375` (`1368 px`, `7.5 MP`).
  - Vertical placement `y1 = 0.302, y2 = 0.677` gives `~7.5%`–`12%` clean headroom/footroom, removes `62.5%` dead upper rafters & lower foreground ice, and satisfies all resolution floors (`5472 >= 2400`, `1368 >= 720`, `7.5 MP >= 3.5 MP`).
- **Ranking comparison:**
  - *Legacy player-centric score:* Player 0 is off-center (`cx = 0.16`), `boxH = 0.26` (below `whole_body` `0.34` threshold -> classified as `three_quarter` / low framing), profile face (`eyesVisible = false`), dragged down to `~61`.
  - *Panoramic score:* With all components sharp & decisive (`release` phase, corridor clean, `4:1` composition), `panoramicScore ≈ 84.5` -> properly surfaces into Top 200!

### 18.2 Worked Example 2 — Defensive Breakaway Save (`shot_on_goal`, `save`)

- **Scene:** Opponent (white) forward shooting from right foreground (`boxH = 0.31`, largest box -> legacy `primarySubject`); Target-team (navy) goalie diving across crease on left (`boxH = 0.21`). Right-to-left (`playDirection = -1`).
- **What happens today (`e058e73`):** `primarySubject` is opponent -> `isMainPlayerOpponentByJersey() === true` -> `-200` penalty in `computePreSemanticPriority` -> photo is starved before SigLIP and excluded from action-cue reserve!
- **With Panoramic Action:**
  - Anchor-level jersey check sees `goalie.jerseyColor === teamJersey` -> `perspective = "defensive"`, `hasTargetTeamPanoramicAnchor = true` -> **zero opponent penalty!**
  - `ViTPose` refines both shooter and goalie; `Qwen3-VL` crops the **goalie's** jersey.
  - Extended butterfly pads + raised glove push `S_pano.h = 0.36`; solver selects **`32:9` (`3.56:1`, `5472 × 1539`, `8.4 MP`)** to protect every millimeter of pad and glove while removing `57.8%` empty vertical clutter.

### 18.3 Worked Example 3 — Vertically Offset Diagonal Play (Graceful Fallback)

- **Scene:** Shooter high at the left point (`y ∈ [0.18, 0.38]`); goalie low on the right crease (`y ∈ [0.46, 0.68]`). `Δx = 0.62`, `slope = 0.29` (valid diagonal).
- **Crop geometry:** `S_pano.y1 = 0.16`, `S_pano.y2 = 0.71` -> `hullH = 0.55`.
- At `w = 1.0`, `4:1` (`h = 0.375`) and `32:9` (`h = 0.422`) **cannot** enclose `hullH = 0.55` without amputating the shooter's helmet or goalie's skates.
- Solver gracefully steps down to **`21:9` (`2.33:1`, `h = 0.643`, `5472 × 2345`, `12.8 MP`)** (or `~2.45:1` continuous), positioned asymmetrically at `y ∈ [0.12, 0.76]` to follow the offset play cleanly with zero truncation.

### 18.4 Worked Example 4 — True Negative Rejection (Routine Neutral-Zone Skate)

- **Scene:** 4 players spread across center ice (`x = 0.12, 0.38, 0.61, 0.86`), all upright (`goalieSave < 18`, `shootingReach < 30`), facing mixed directions, no goal net visible (`netActionScore = 14`, `panoShotOnGoalScore = 19`).
- **Outcome:** Stage A fails both goalie-role and directional-alignment checks (`isCandidate = false`). Photo routes unchanged through the standard player-centric pipeline; `smartCrop.ts` applies its existing `team_or_wide_group` protection. Zero false panoramic promotion.

### 18.5 Failure Cases & Mitigations

| # | Failure Case | Root Cause | Concrete Mitigation |
|---|---|---|---|
| **1** | **Wrong-direction false pair:** Skater near left boards shoots toward left end-boards while a distant goalie is visible on the right | Pairing any shooter + any goalie ignoring orientation | Hard directional alignment check (`u * dirX_shooter >= -0.35`) + SigLIP `panoShotOnGoalScore` negative prompts ("empty goal unrelated to visible action"). |
| **2** | **Occluded goalie behind net-front screen** | 2–3 defenders block `RTMO-l` from seeing goalie's legs/butterfly | Decouple `goalStructure` from `goalie` anchor; allow `shooter + goalStructure` + high `netActionScore` candidates at moderated confidence (`0.80×`), and let operator manually designate Goalie in Loupe. |
| **3** | **High-ISO rink noise (`ISO 8000–12800`)** | Grain inflates Laplacian sharpness & horizontal crop magnifies noise | Reuse noise-resistant edge acuity from `evaluateFramedPlayerSharpness`; enforce strict ISO-scaled horizontal zoom floor (`<= 1.10×` at `ISO > 8000`, `sh >= 800 px`). |
| **4** | **Steep diagonal corner-to-crease play** | Vertical span exceeds `3.56:1` height | Continuous aspect sweep automatically falls back through `3:1 -> 21:9 -> 16:9` rather than violating `S_pano`. |
| **5** | **Bench / penalty-box players or officials mimicking wide spread** | Seated players along upper boards trigger `playerCount >= 4` | Filter officials via `hasRefereeStripes`; penalize upper-frame bench clusters (clipped legs along horizontal board line + static upright torsos) + SigLIP negative prompt `"a crowded bench"` / `"players changing lines"`. |
| **6** | **Plexiglass stanchion or spectator blocking corridor** | Dark vertical post or foreground head interrupts sightline | Reuse Layer 1 `foregroundObstructionRatio` and check vertical dark-column obstruction across the corridor; down-rank obstructed corridors instead of discarding clean shots. |
| **7** | **Motion-blurred puck or stick blade** | Shutter `1/640s` blurs fast slapshots | Puck-absence tolerance invariant (§5.3); judge sharpness on shooter head/torso + goalie head/torso/pads, not stick tip. |
| **8** | **Tight crease scrum mistaken for panoramic shot** | Shooter and goalie separated by `< 15%` width | Minimum horizontal separation floor (`Δx >= 0.22`) routes tight net-front battles to existing `multi_player` / `goalie_save` profiles instead. |

### 18.6 Competing Hypotheses to Resolve via Local Calibration

| Decision Fork | Competing Options | How Local Laptop Evaluation Decides |
|---|---|---|
| **H1: Stage-B SigLIP input** | **(A)** Full-frame only (`+0` GPU passes) vs **(B)** Full-frame + Stage-A-gated pano band (`+1` pass on ~15% frames) vs **(C)** 2-tile band | Compare F1 on wide plays & ms/game overhead in `eval-panoramic-action.mjs` (V2). Promote (B)/(C) only if F1 rises meaningfully (`>= +4` pts) within runtime budget. |
| **H2: Joint sharpness aggregator** | **(J1)** Weighted arithmetic vs **(J2)** Weighted harmonic vs **(J3)** Min-gated mean | Compare Precision@25 and false-blur/soft-goalie leakage on held-out games (V3). |
| **H3: Aspect-ratio snapping** | **(A)** Pure continuous `[1.78, 5.33]` vs **(B)** Soft snap (`±0.08`) to 8 canonical presets vs **(C)** Strict discrete presets | Measure photographer crop acceptance rate & manual adjustment rate in `eval-panoramic-crop.mjs`. |
| **H4: Goal detection** | **(A)** Pose + SigLIP `netActionScore` only vs **(B)** Classical red-post geometry heuristic vs **(C)** Fine-tuned Apache-2.0 `dfine_m` / `rfdetr_small` ONNX | Measure goalpost truncation rate and latency; keep (C) strictly opt-in unless (A)+(B) leave unacceptable goalpost clipping. |
| **H5: Burst survivor budget** | **(A)** `distinct-v1` 2-slot phase swap vs **(B)** Bounded 3-slot survival for dual-peak panoramic bursts | Measure photographer-best frame recall & extra SigLIP frame count on labeled shooting sequences. |
| **H6: Unified ranking arbitration** | **(R1)** `max(player, pano)` vs **(R2)** Confidence-weighted blend vs **(R3)** Dedicated gallery lane only | Blind-review 200-photo portfolios comparing panoramic keeper yield vs zero regression on ordinary keepers. |

---

## 19. Proposed Implementation Phases

Each phase is scoped to be independently testable, reversible, and validated through the 4-tier ladder (`specs/pipeline-and-eval.md` §3):

| Phase | Scope & Target Modules | Verification Gate |
|---|---|---|
| **Phase 1 — Detection & Representation** | Add proposed types to `src/types.ts`. Persist top-8 `candidatePoses` (including per-player `jerseyColor`, `shootingReach`, `goalieSave`, `facingDirX`) in `src/lib/poseScoring.ts`. Create pure `src/lib/panoramicDetection.ts` (Stage-A aspect-corrected anchor pairing, corridor builder, offensive/defensive perspective). Update `vitposeRefinement.ts` to prioritize `[shooter, goalie]` on strong panoramic pairs. | Tier 1 Vitest unit tests (left-to-right & right-to-left symmetry, diagonal tolerance, wrong-direction rejection, defensive anchor preservation); zero regression on existing pose tests. |
| **Phase 2 — Panoramic Crop Solver** | Add `"panoramic_action"` profile, union hull `S_pano`, continuous `[1.78, 5.33]` solver, graceful fallback, and panoramic resolution policy to `src/lib/smartCrop.ts`. Add synthetic panoramic scenarios to `scripts/eval-auto-crop.ts`. | Tier 1 deterministic tests covering 7D Mark II (`5472×3648`) ratios (`32:9`–`48:9`), ISO zoom caps, offset diagonal fallback, zero anchor/stick/pad truncation, and zero change to existing 7 profiles. |
| **Phase 3 — Local Evaluation Tooling** | Build `scripts/eval-panoramic-action.mjs`, `scripts/eval-panoramic-crop.mjs`, local annotation schema validator, and private out-of-repo HTML contact sheet generator. | Run offline on photographer's laptop across held-out games & complete bursts; establish baseline V0 numbers and calibrate Stage-A thresholds before any live ranking changes. |
| **Phase 4 — Specialized Ranking (Shadow Mode)** | Add SigLIP-2 v3 panoramic contrast axes (`src/lib/inferenceStack.ts`), selective `MetricsWorkerPool` hi-res ROI verification (`src/workers/metricsWorker.ts`), `ShotOnGoalPhase` classifier, `panoramicScore`, and anchor-level target-team checks (`src/pipeline/recoveryPlanner.ts`, `src/lib/portfolioRanker.ts`) in **shadow mode** first. | Local V1 -> V4 ablation comparison proving Precision@K / Recall@K / NDCG@K gains and zero regression on ordinary portraits, close-ups, and confirmed roster coverage. |
| **Phase 5 — Pipeline, UI & Export Integration** | Wire burst-aware phase survival (`src/lib/sdScanner.ts`), Pass 3 soft panoramic diversity (`src/lib/portfolioRanker.ts`), variable-height multi-column panoramic cards (`src/components/PhotoGrid.tsx`), Loupe overlays & undoable operator controls (`src/components/LoupeModal.tsx`, `src/lib/operatorEdits.ts`), IndexedDB geometry caching (`src/lib/storage.ts`), and optional `Enhanced/Panoramic/` export (`src/lib/enhancePicks.ts`). | Tier 1–4 full validation + Playwright/browser UI verification with synthetic photos (including PR screenshots per `AGENTS.md`). |
| **Phase 6 — Personalized Preferences** | Bump `FEATURE_VERSION` to `"hockey-3"` in `src/learning/features.ts`, add panoramic features + operator crop-adjustment decision logging in `src/learning/contracts.ts`, and train aspect-ratio / phase / perspective preferences alongside positive-only historical panoramic imports. | Out-of-game temporal cross-validation verifying positive lift over unpersonalized V5 without violating anti-leakage or manual-override invariants. |
