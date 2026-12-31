# Multi-Player Interaction Detection, Group Celebrations & Shared Portraits

Technical Specification for Hockey Pic Studio (`pelikhan/hockey-pic`) · Issue [#15](https://github.com/pelikhan/hockey-pic/issues/15)

> **Status:** Specification only (no runtime changes in this PR). All numeric weights, thresholds, and scoring formulas introduced in this document are **experimental hypotheses** unless explicitly marked as **current repository behavior**. Calibration, ablation, and promotion must be performed locally on the photographer's laptop against real game photographs and retained albums.

- **Companion specifications & design docs:**
  - [Pipeline & Evaluation Specification](pipeline-and-eval.md) — live 5-layer WebGPU pipeline, worker topology, and 4-tier evaluation ladder.
  - [Player-Aware Auto-Cropping Specification](enhance-auto-crop.md) — constraint-first safety hull, joint-cut rules, and adaptive `4:5` / landscape crop solver.
  - [Pose Detection Model Upgrade Specification](pose-model-upgrade.md) — `Xenova/RTMO-l` + `onnx-community/vitpose-plus-base-ONNX` contracts and Apple Silicon benchmarks.
  - [Distinct Burst Moments Proposal](../docs/distinct-bursts.md) — `distinct-v1` burst-level moment diversity policy and local replay protocol.
  - [Photo Ranking Research](../docs/hockey-photo-ranking.md) & [Decisive-Frame Design Plan](../docs/hockey-ranking-plan.md) — hockey photojournalism domain principles and blind full-game evaluation design.

---

## 1. Motivation & Scope

### 1.1 Photographic Motivation

Some of the strongest ice hockey photographs are defined not by a single isolated skater, but by the **relationship between two or three players sharing a decisive moment**:

- Two teammates celebrating a goal.
- Three players embracing after a victory or overtime winner.
- Two teammates smiling together during a stoppage or warmup.
- A goalie and an attacking forward contesting a shot at the crease.
- Two opposing players battling physically for puck possession.
- Multiple teammates reacting simultaneously to the same play.
- A teammate congratulating the goalie after a big save.

The current Hockey Pic pipeline evaluates a single dominant subject (`selectPrimarySubject` in `src/lib/poseScoring.ts`), persists keypoints and sharpness only for that primary player (`primaryKeypoints`, `playerSharpnessScore`), and treats all other detections as minimal bounding boxes (`otherPlayerBoxes`). As a result:

1. A frame with two or three sharp, expressive teammates celebrating can lose to a routine single-player skating frame whose primary subject has marginally higher individual focus.
2. Multi-player bursts can discard the peak embrace or shared-smile frame before semantic scoring because burst survival ranks strictly by primary-subject sharpness.
3. Shared portraits with a tack-sharp primary player and a severely out-of-focus secondary teammate cannot currently be distinguished from shots where both participants share the focal plane.
4. Auto-cropping can protect nearby peers heuristically via box proximity (`findInteractingPeers`), but lacks per-participant keypoints, roles, and interaction context to preserve embraces, visible faces, and visual balance across 2–3 subjects.

### 1.2 Scope & Implementation Priority

This specification introduces a bounded **multi-subject photographic quality and interaction dimension** (up to **3 photographically significant players per frame**) that integrates cleanly into the existing local-first 5-layer pipeline.

- **First implementation priority:** `group_celebration` and `shared_portrait` (highest editorial value, cleanest geometric/facial evidence, lowest ambiguity).
- **Second priority:** `player_connection` (goalie congratulations, bench/stoppage acknowledgment) and competitive action interactions (`duel`, `goal_mouth_action`, `coordinated_play`, `group_reaction`).
- **Explicit non-goals for v1:**
  - No biometric facial identification (jersey color + deferred VLM jersey number + operator assignment remain the only identity mechanisms).
  - No cross-frame multi-object tracker in v1 (subject identities are frame-local; cross-frame tracking is left as a separate future proposal).
  - No new large neural network model until existing `RTMO-l`, `ViTPose-Base`, and `SigLIP-2` have been benchmarked locally.
  - No runtime code changes, dependency additions, or fabricated evaluation numbers in this specification PR.

---

## 2. Existing Architecture & Integration Points

All observations in this section reflect the current repository implementation and establish the constraints this feature must respect.

### 2.1 Verified Current Capabilities & Constraints

| Subsystem | Source Files | Current Behavior (Verified in Code) | Constraints & Gaps for Group Interaction |
|---|---|---|---|
| **Layer 2A Pose Detection** | `src/lib/inferenceStack.ts`, `src/lib/poseScoring.ts` | `Xenova/RTMO-l` produces multi-person `PoseDetection[]` (`box`, `score`, 17 COCO keypoints) in one pass (`postProcessRtmoPoseOutput`, `decodePoseModelOutputs`). | `evaluatePoseAndFraming` retains keypoints, face/eye evaluation, jersey color, exposure, and pose kinematics **only for `primary`**. Other players' keypoints are discarded immediately. |
| **Stage-2 ViTPose Refinement** | `src/lib/vitposeRefinement.ts`, `src/lib/inferenceStack.ts` | GPU-only (`gpuOnly: true`) `onnx-community/vitpose-plus-base-ONNX` refines top-K prominent detections using `1.25×` padded `3:4` crops and `FRONT_FACE_VISIBILITY_FLOOR = 0.12` to prevent back-of-helmet eye hallucinations. | `runPoseInference` passes `maxDetections: 2` (`vitposeRefinement.ts` defaults to `3`). Refining a 3rd player must be conditional to avoid +50% ViTPose cost on single-player frames. |
| **Secondary Detections & Referees** | `src/lib/poseScoring.ts`, `src/lib/teamJersey.ts`, `src/types.ts` | `hasRefereeStripes` filters striped officials out before `selectPrimarySubject`. `otherPlayerBoxes?: SecondaryPlayerBox[]` persists up to 6 non-primary boxes sorted by `score * area`. | Although `SecondaryPlayerBox` declares `isReferee?: boolean` in `src/types.ts` and `smartCrop.ts` checks it, `evaluatePoseAndFraming` currently builds `otherPlayerBoxes` only from non-referee `players`, dropping detected referees before smart crop sees them. Group interaction should also persist filtered referees with `isReferee: true` in `otherPlayerBoxes` so edge cleanliness works as intended. |
| **Layer 2B Player Sharpness** | `src/lib/poseScoring.ts`, `src/workers/metricsWorker.ts` | `MetricsWorkerPool` (2–4 workers, max 2 files/worker) runs `evaluatePlayerSharpnessOnRgba` on the oriented `768 px` preview, overlapped with GPU pose on the next frame. Produces shot-type-aware `playerSharpnessScore`, `headSharpnessScore`, `eyeDetailScore`, `torsoSharpnessScore`, `subjectFocusRatio`, `playerFocusQuality`. | Runs only once per frame on `primarySubjectBox` + `primaryKeypoints`. Reusing the already-decoded `rgba` buffer in `handleMetricsWorkerRequest` allows scoring 2–3 subjects with **zero extra image decodes**. |
| **Jersey Color & Deferred Roster ID** | `src/lib/teamJersey.ts`, `src/lib/vlmPrompt.ts`, `src/pipeline/recoveryPlanner.ts` | Layer 2 measures `jerseyColor` (`"white" \| "color" \| null`) on `primary` via `measureJerseyColor` + `locateTorso`. Definitive jersey numbers arrive late in Layer 3B via `Qwen3-VL-2B-Instruct-ONNX` (`maxVlmCandidates = 450`, shared with recovery). | `measureJerseyColor` is not yet run on secondary/tertiary detections, and `applyTeamJersey` uses measured torso color only for `player.isPrimary`. Group selection must operate in two stages (provisional at Layer 2, confirmed after Layer 3B / operator edits). |
| **Layer 3A SigLIP-2 Scoring** | `src/lib/inferenceStack.ts` | `onnx-community/siglip2-base-patch16-256-ONNX` (`SIGLIP_PROMPT_VERSION = 2`) runs one full-frame pass (`224..512 px`) over 22 labels (`ALL_SIGLIP_LABELS`: 9 base + 13 `siglipMoments` contrast prompts) via `scoreSiglipContrastAxis`. | Full-frame prompts already contain a `reactionScore` axis (`"celebrating a goal with raised arms, hugging teammates..."`), which risks double-counting if combined naively with a group celebration score. |
| **Burst Grouping & Pre-SigLIP Funnel** | `src/lib/sdScanner.ts`, `src/pipeline/recoveryPlanner.ts`, `docs/distinct-bursts.md` | `assignBursts` clusters by `burstGapMs = 450` and `dHash` distance `<= 28`, keeps `maxSurvivorsPerSubBurst = 2` ordered by primary `measuredPlayerSharpness`, with temporal slot-2 spacing within 5 focus points. `selectPreSiglipCandidates` reserves 10% of non-pinned slots round-robin for `shootingReach`, `goalieSave`, `celebration >= 45`. | Neither `assignBursts` nor `computePreSemanticPriority` sees multi-player sharpness or group composition changes. `distinct-v1` explicitly limits itself to `playerCount === 1`. |
| **Layer 4 Portfolio Ranker** | `src/lib/portfolioRanker.ts` | `computePhotoScores` separates blurry frames (`<= 24.9`) from crisp (`>= 25.0`), shifts weights by `framingType`, applies `foregroundOcclusionPenalty` (`0..18`) and `softnessPenalty`. `selectGamePortfolio` runs Pass 0 (manual/blur), Pass 1 (portrait/body minimums per confirmed player), Pass 2 (`preferredMinPerPlayer = 2`), Pass 3 (fill to 200 with `POSE_TARGET_SHARE`, 12 timeline buckets, and `PASS3_BURST_MOMENT_SCORE_BAND = 3.0` / `PASS3_BURST_MOMENT_MIN_GAIN = 6.0` burst tie-break). | `showsPlayerAs` checks `mp.isPrimary` for framing quotas; `computePhotoScores` has no group quality dimension. |
| **Smart Auto-Crop** | `src/lib/smartCrop.ts`, `src/lib/enhancePicks.ts` | `computeSmartCrop` builds an anatomical + hockey-gear safety hull (`buildSafetyGeometry`), snaps out of forbidden joint bands, merges `findInteractingPeers` (scale ratio `0.65..1.55`, `IoU >= 0.08` or gap `<= 0.25×` width), and selects aspect ratio (`3:2`, `4:3`, or Instagram `4:5` portrait for solo subjects with `1080×1350` floor; `1200×1600` landscape floor). | `findInteractingPeers` has only boxes (no peer keypoints/heads/arms/faces) and forces `4:5` off whenever `interactingPeers.length > 0`, even for tight vertical 2-player hugs/shared portraits. |
| **UI, Edits & Learning** | `src/components/LoupeModal.tsx`, `src/components/PhotoGrid.tsx`, `src/lib/operatorEdits.ts`, `src/learning/features.ts`, `src/learning/ranking.ts` | `LoupeModal` renders `primarySubjectBox` and `disableAutoCrop`; `operatorEdits.ts` tracks undo/redo (`OperatorHistory`) and `CullingDecision` intents. `features.ts` persists `FEATURE_VERSION = "hockey-2"` (`NUMERICAL_FEATURE_NAMES`, 47 scalar features + SigLIP embeddings). `ranking.ts` caps personalized adjustment at `MAX_ADJUSTMENT = 8`. | No group filters, multi-box overlays, group feedback intents, or multi-subject learning features exist yet. |
| **GPU Memory & Concurrency** | `src/lib/inferenceStack.ts`, `src/pipeline/pipelineController.ts` | Serialized `InferenceWorker` enforces **strictly one resident vision stage at a time** (`unloadOtherSessions` before loading Pose / SigLIP / VLM) within a 24 GB unified-memory budget. | Group features must preserve single-stage residency and avoid spawning extra GPU workers or retaining uncompressed preview bitmaps across frames. |

### 2.2 Integration Architecture Overview

```mermaid
flowchart LR
  L2A["Layer 2A: RTMO-l + Conditional ViTPose\nRetain top M<=6 candidate poses\nConditional 3rd-player ViTPose"]
  --> GS1["Provisional Group Selection\nDeterministic pair/triple search\nJersey color + geometry + pose"]
  --> L2B["Layer 2B: Multi-Player Sharpness\nSame 768px preview RGBA in MetricsWorkerPool\nPer-subject head/eye/torso/body acuity"]
  --> BG["Burst & Pre-SigLIP Funnel\nGroup-aware slot-2 preservation\nCelebration / group-portrait reserve"]
  --> L3A["Layer 3A: SigLIP-2 v3\nFull-frame interaction prompts\n(+ optional gated group-crop ablation)"]
  --> L3B["Layer 3B: Qwen3-VL-2B & Operator Edits\nConfirmed Group Upgrade\nTarget-team confirmation (no face ID)"]
  --> L4["Layer 4: Ranker & Smart Crop\nBounded group bonus + guardrails\nGroup crop profiles & Loupe overlays"]
```

---

## 3. Multi-Subject Representation

### 3.1 Separating All Detected People from Selected Photographic Subjects

Every frame must explicitly distinguish three populations so background crowds, officials, and incidental foreground obstructions never pollute group scoring:

1. **All detected people (`rawDetectionCount`):** Every valid person detection emitted by Stage-1 pose (`RTMO-l` / `YOLO26` / `YOLOv8-pose`), including referees, bench players, coaches, and spectators.
2. **Filtered on-ice player candidates (`eligibleCandidateCount`):** Non-referee detections passing minimal visibility/scale sanity filters (`boxH >= 0.12`, `score >= 0.25`, not classified as an official by `hasRefereeStripes`, not an obvious seated/glass-behind spectator, not a severely out-of-focus border-clipped foreground obstruction).
3. **Selected photographic subjects (`subjects`, length `1..3`):** The bounded set of 1, 2, or 3 players participating in the frame's photographic story.

| Role | Slot Index | Requirement |
|---|---:|---|
| **`primary`** | `0` | **Must belong to the target team for a confirmed group.** Under provisional detection (before team confirmation), holds the highest-value anchor subject; if later confirmed to be an opponent, confirmed target-team group status is withheld. |
| **`secondary`** | `1` | **Either team, with preference for the target team.** Required for any 2-player or 3-player interaction group (`duel` and `goal_mouth_action` naturally admit an opponent here; `group_celebration`, `shared_portrait`, `player_connection`, and `coordinated_play` strongly prefer a target teammate). |
| **`tertiary`** | `2` | **Either team, with preference for the target team.** Included only when a 3rd player genuinely participates in the shared moment and meets minimum scale, proximity, and visibility criteria. |

**Exclusions (default policy):**
- **Officials:** Detections matching `hasRefereeStripes` are excluded from `subjects` and `playerCount`, and persisted in `otherPlayerBoxes` with `isReferee: true` for crop edge-cleanliness checks.
- **Spectators & bench crowds:** Detections with small vertical scale (`boxH < 0.14`, or `< 0.50 × primaryBoxH`), seated upper-frame clusters above the dasher-board line, or extreme background depth ratio are excluded from `subjects`.
- **Background players:** Skaters in a different depth plane (`heightRatio ∉ [0.55, 1.80]` relative to primary) or spatially isolated from the active cluster are retained only in `otherPlayerBoxes` (up to 6) for bystander-bisection avoidance.
- **Incidental foreground obstructions:** Large, heavily truncated border detections (`>= 2` clipped edges or `>= 25%` off-frame) whose local focus score is severely soft (`< 30` while another candidate is `>= 55`) are excluded from `subjects` so passing skaters/spectators never hijack a group.

### 3.2 Frame-Local Identity Policy

Each selected subject receives a **frame-local identifier** (`"s0"`, `"s1"`, `"s2"`, ordered by role `primary`, `secondary`, `tertiary`). Subject IDs are valid only within their `PhotoRecord`. Cross-frame multi-object tracking across bursts or shifts is explicitly out of scope for v1 and may be specified separately once per-frame selection and sharpness are calibrated locally.

### 3.3 Proposed TypeScript Data Contracts

These interfaces define the target contract for `src/types.ts` during implementation. Missing measurements **must remain `null`** (never defaulted to `0`) so unmeasured dimensions stay distinct from measured blur or low confidence.

```ts
export type GroupSubjectRole = "primary" | "secondary" | "tertiary";

export type TeamAffiliation = "target" | "opponent" | "unknown";

export type TeamAffiliationSource =
  | "manual"
  | "vlm"
  | "jersey_color"
  | "goalie_backfill"
  | "burst_propagation"
  | "none";

export type GroupConfirmationState =
  | "none"         // Single-subject frame or no qualifying group
  | "provisional"  // Stage 1: jersey color + geometry + focus + pose only
  | "confirmed";   // Stage 2: target-team membership confirmed via VLM/operator/game jersey

export type GroupInteractionCategory =
  | "group_celebration"
  | "shared_portrait"
  | "player_connection"
  | "duel"
  | "coordinated_play"
  | "goal_mouth_action"
  | "group_reaction"
  | "incidental_group"
  | "unknown";

export interface SubjectTeamAffiliation {
  affiliation: TeamAffiliation;
  /** 0..1 calibrated confidence; null when no evidence is available. */
  confidence: number | null;
  source: TeamAffiliationSource;
  measuredJerseyColor: JerseyColor | null;
  jerseyNumber: string | null;
  playerName: string | null;
}

export interface SubjectSharpnessMetrics {
  headSharpnessScore: number | null;       // 0..100 head/helmet/eye-plane acuity
  eyeDetailScore: number | null;           // 0..100 close-up eye neighborhood (null if unresolved)
  torsoSharpnessScore: number | null;      // 0..100 shoulder-to-hip jersey acuity
  playerSharpnessScore: number | null;     // 0..100 overall shot-type-aware player sharpness
  subjectSharpnessScore: number | null;    // 0..100 pose-masked skeleton sharpness
  subjectFocusRatio: number | null;        // subject vs background SNR ratio
  playerFocusQuality: PlayerFocusQuality | null;
}

export interface SubjectVisibilityMetrics {
  faceOrientation: Layer2PoseAnalysis["faceOrientation"];
  /** 0..1 composite face visibility from nose/eye/ear confidence & cage cues. */
  faceVisibilityScore: number;
  eyesVisible: boolean;
  faceEyeScore: number;                    // 0..100
  /** Estimated fraction of subject box occluded by foreground/peers (0..1, null if unknown). */
  occlusionRatio: number | null;
  truncatedEdges: Array<"top" | "bottom" | "left" | "right">;
  /** 0..1 truncation severity (0 = unclipped, 1 = heavily cut off). */
  truncationSeverity: number;
  visibleKeypointCount: number;            // count of COCO-17 keypoints with score >= 0.30
}

export interface SubjectProminenceMetrics {
  /** Normalized area fraction of frame (0..1). */
  frameAreaRatio: number;
  /** Ratio of subject box height to primary subject box height (1.0 for primary). */
  relativeHeightToPrimary: number;
  /** Ratio of subject box area to primary subject box area (1.0 for primary). */
  relativeAreaToPrimary: number;
  centrality: number;                      // 0..1
  prominenceScore: number;                 // 0..100
}

export interface SubjectInteractionParticipation {
  /** True when this subject actively participates in the selected interaction. */
  participating: boolean;
  /** 0..1 confidence that this subject belongs to the shared moment. */
  participationConfidence: number;
  /** Frame-local IDs of other subjects with direct geometric interaction links. */
  linkedSubjectIds: string[];
  /** Coarse behavioral role within the moment (e.g. "celebrant", "goalie", "contender", "portrait_peer"). */
  momentRole: string | null;
}

export interface GroupSubjectRecord {
  /** Frame-local identifier: "s0" | "s1" | "s2". */
  subjectId: string;
  role: GroupSubjectRole;
  box: BoundingBoxNormalized;
  eyeFocusBox: BoundingBoxNormalized | null;
  jerseyCropBox: BoundingBoxNormalized | null;
  keypoints: Keypoint2D[];                 // Length 17 (COCO-17)
  detectionConfidence: number;             // Stage-1 RTMO/YOLO box score (0..1)
  /** Mean confidence of ViTPose-refined keypoints, or null if not refined by ViTPose. */
  refinementConfidence: number | null;
  keypointSource: "stage1" | "vitpose_refined";
  team: SubjectTeamAffiliation;
  sharpness: SubjectSharpnessMetrics;
  /** 0..100 lighting quality on head & torso via measurePlayerExposure; null if unmeasurable. */
  exposureScore: number | null;
  visibility: SubjectVisibilityMetrics;
  prominence: SubjectProminenceMetrics;
  poseArchetype: HockeyPoseArchetype;
  poseScores: PoseArchetypeScores;
  poseMovementScore: number;               // 0..100
  participation: SubjectInteractionParticipation;
}

export interface GroupCategoryEvidence {
  category: GroupInteractionCategory;
  confidence: number;                      // 0..1
  geometricScore: number | null;           // 0..100
  semanticScore: number | null;            // 0..100
}

export interface GroupGeometrySummary {
  /** Normalized center-to-center distance between primary & secondary (in torso lengths). */
  primarySecondaryDistNorm: number | null;
  /** Minimum pairwise normalized distance across all selected subjects. */
  minPairDistNorm: number | null;
  /** Maximum pairwise normalized distance across all selected subjects. */
  maxPairDistNorm: number | null;
  /** Mean normalized head-to-head distance across participating pairs. */
  meanHeadDistNorm: number | null;
  /** 0..1 score for mutual orientation / facing one another or shared camera gaze. */
  mutualOrientationScore: number;
  /** 0..1 score for physical contact / arm-wrap / hand-to-shoulder cues. */
  physicalContactScore: number;
  /** 0..1 score for embrace-like configuration. */
  embraceScore: number;
  /** Fraction of selected subjects with raised arms (0..1). */
  raisedArmsRatio: number;
  /** 0..1 alignment of head/gaze/lean directions toward a shared target or camera. */
  sharedAttentionScore: number;
  /** 0..1 convergence of reach/lean vectors toward a shared action point (e.g. puck/crease). */
  actionConvergenceScore: number;
  /** Min-to-max height ratio across selected subjects (0..1; near 1 = same depth plane). */
  scaleConsistency: number;
  /** Union bounding box enclosing all selected subjects. */
  groupUnionBox: BoundingBoxNormalized;
}

export interface GroupSharpnessSummary {
  /** Proposed primary weighted sharpness aggregate (0..100, null if unmeasured). */
  weightedSharpness: number | null;
  /** Minimum measured playerSharpnessScore among selected subjects. */
  minSubjectSharpness: number | null;
  /** Harmonic mean of measured subject sharpness scores. */
  harmonicMeanSharpness: number | null;
  /** Population variance of measured subject sharpness scores. */
  sharpnessVariance: number | null;
  /** Number of selected subjects passing the sharpness gate. */
  sharpSubjectCount: number;
  /** Number of selected subjects with eyesVisible and sharp head/face detail. */
  sharpVisibleFaceCount: number;
  /** Number of selected subjects whose sharpness was actually measured (not null). */
  measuredSubjectCount: number;
}

export interface GroupInteractionAnalysis {
  schemaVersion: 1;
  confirmationState: GroupConfirmationState;
  rawDetectionCount: number;
  eligibleCandidateCount: number;
  /** Ordered [primary], [primary, secondary], or [primary, secondary, tertiary]. */
  subjects: GroupSubjectRecord[];
  primaryCategory: GroupInteractionCategory;
  /** All categories clearing display/classification thresholds (allows controlled overlap). */
  categories: GroupCategoryEvidence[];
  /** 0..1 confidence in primaryCategory. */
  interactionConfidence: number;
  geometry: GroupGeometrySummary | null;
  sharpness: GroupSharpnessSummary;
  /** 0..100 composite group interaction quality score (null when subjects.length < 2). */
  groupInteractionScore: number | null;
  /** Bounded delta applied to Layer 4 finalScore (0 in shadow mode or low confidence). */
  appliedRankingBonus: number;
  /** Concise machine-generated reasons for UI explanation & audit trace. */
  explanationTags: string[];
}
```

*Storage integration:* `Layer2PoseAnalysis` gains an optional `groupInteraction?: GroupInteractionAnalysis | null` field (absent on legacy cached records, maintaining full backwards compatibility with IndexedDB sessions).

---

## 4. Subject Selection & Two-Stage Team Identification

### 4.1 Why "Three Largest Detections" Fails

Selecting the 3 largest bounding boxes in a hockey frame routinely fails on real game photographs:
- A large, motion-blurred opposing defender skating across the foreground edge has a bigger bounding box than two sharply focused teammates celebrating near the crease.
- A standing referee near the camera often out-scales two smaller players locked in a puck battle.
- Background bench players or spectators close to the glass can produce large upper-body detections unrelated to the on-ice play.

Therefore, selection must evaluate **candidate pairs and triples jointly** using focus, team evidence, shared depth, proximity, and interaction cues rather than independent box area.

### 4.2 Deterministic Pair & Triple Selection Algorithm

All weights and thresholds below are **initial experimental hypotheses** to be calibrated in Phase 3.

1. **Candidate Pool Extraction (bounded `M <= 6`):**
   - Start from all valid Stage-1 detections (`boxW > 1e-4`, `boxH > 1e-4`, `score >= 0.25`).
   - Filter out officials via `hasRefereeStripes(rgba, width, height, det.keypoints)`.
   - Filter out non-viable candidates: `boxH < 0.12`, fewer than `4` keypoints with `score >= 0.25`, or severe soft foreground obstruction (`truncationSeverity >= 0.50` AND quick focus estimate `< 30` while another candidate has focus `>= 55`).
   - Compute per-candidate quick focus (`estimateCandidateFocusScore`), provisional jersey color (`measureJerseyColor`), face/eye visibility (`evaluateFaceAndEyes`), and pose archetype (`evaluateHockeyPoseArchetypes`).
   - Rank remaining candidates by focus-aware saliency (`geoSaliency * focusWeight * teamPrior`, where `teamPrior = 1.15` for provisional target jersey, `1.0` for unknown, `0.85` for provisional opponent) and retain at most the top **`M = 6`** candidates.
   - If `candidates.length < 2`: emit a single-subject representation (`subjects = [primary]`, `confirmationState = "none"`, `groupInteractionScore = null`).

2. **Anchor Eligibility:**
   - Every candidate pair `(i, j)` and triple `(i, j, k)` must nominate a `primary` subject.
   - **Rule:** If at least one candidate in the group has target-team evidence (confirmed or provisional), `primary` must be chosen from target-team candidates in that group (highest `focus * prominence * faceVisibility`). If no candidate has target-team evidence yet (uncertain team state), choose the highest focus-aware saliency candidate as provisional `primary`, and mark `confirmationState = "provisional"` with `0` target-team bonus.

3. **Pairwise Compatibility Gate (`(i, j)`):**
   A pair `(i, j)` is evaluated only if:
   - **Shared depth plane:** `min(h_i, h_j) / max(h_i, h_j) >= 0.55`.
   - **Spatial reachability:** normalized center-to-center distance `centerDistNorm <= 4.5` torso lengths (or bounding boxes overlap / edge gap `<= 1.8` torso lengths).
   - **Minimum sharpness viability:** neither subject is catastrophically blurred relative to the focal plane (`focus >= 25` when measurable; missing focus does not disqualify).

4. **Candidate Pair & Triple Scoring (Hypothesis):**
   For each eligible pair `P = (p0, p1)` (at most `C(6, 2) = 15`) and triple `T = (p0, p1, p2)` where every member links to `p0` or to another member within `centerDistNorm <= 4.5` (at most `C(6, 3) = 20`):

   ```text
   candidateSelectionScore(G) =
       0.24 * meanIndividualQuality(G)     // focus, exposure, non-truncated visibility
     + 0.22 * geometricInteraction(G)      // proximity, orientation, contact, shared action
     + 0.16 * targetTeamRelevance(G)       // target primary + teammate preference
     + 0.14 * scaleAndDepthCoherence(G)    // min/max height ratio & vertical alignment
     + 0.12 * groupCompositionQuality(G)   // union box balance, headroom, non-edge-jammed
     + 0.12 * relativeProminence(G)        // mean prominence vs frame (bounded so tiny background pairs don't win)
   ```

   **2-player vs. 3-player tie-breaking (anti-bloat rule):**
   A triple `T = (p0, p1, p2)` replaces its best constituent pair `P = (p0, p1)` **only if**:
   - `p2` is an active participant (`participationConfidence >= 0.55`) rather than an unrelated bystander;
   - `p2` does not severely degrade group sharpness (`sharpness(p2) >= min(45, sharpness(p0) - 22)` when measured); and
   - `candidateSelectionScore(T) >= candidateSelectionScore(P) + 2.0` (experimental margin preventing incidental 3rd players from being dragged into clean 2-player moments).

5. **Determinism Guarantee:**
   All ties are broken deterministically by `(candidateSelectionScore desc, meanFocus desc, primaryArea desc, primaryCenterX asc, primaryCenterY asc)`.

### 4.3 Two-Stage Team Identification & Uncertainty Handling

Because Layer 3B (`Qwen3-VL-2B-Instruct-ONNX`) runs late in the funnel and only on up to `maxVlmCandidates = 450` photos, team membership must be handled in two explicit stages **without any facial identification**:

| Stage | Pipeline Point | Available Evidence | Output State | Ranking Effect |
|---|---|---|---|---|
| **Stage 1: Provisional Group Selection** | End of Layer 2A / Layer 2B | `photo.teamJersey` (if operator set `"white"` or `"color"`), per-subject `measureJerseyColor`, geometry, focus, pose archetypes, goalie posture. | `confirmationState = "provisional"` | May preserve burst candidates, run multi-player sharpness, guide group-aware safety cropping, and log shadow scores. **Does NOT award a confirmed target-team group bonus** unless target-team membership is confirmed. |
| **Stage 2: Confirmed Group Selection** | Post-Layer 3B (VLM jersey read, burst propagation, goalie backfill) and on any operator assignment (`manualJerseyNumber`, `manualPlayerName`, `teamJersey` toggle) | VLM `detectedPlayers` mapped to subject boxes (spatial IoU / primary alignment) + `applyTeamJersey` + roster lookup + operator manual assignments. | `confirmationState = "confirmed"` when `primary.team.affiliation === "target"` with `confidence >= 0.65` (or explicit manual assignment). | Eligible for bounded target-team group ranking bonus and confirmed-group filters. |

**Strict Uncertainty & Re-evaluation Rules:**
1. **Uncertain team membership:** If `photo.teamJersey` is unset AND no VLM/manual target-team confirmation exists for `primary`, `confirmationState` remains `"provisional"` (or `"none"` if no interaction exists). Existing single-subject `finalScore` and portfolio ranking are **preserved unchanged** (zero target-team group bonus).
2. **Primary revealed as opponent:** If Stage 2 VLM or `teamJersey` reveals that the provisional `primary` wears the opponent jersey while `secondary` or `tertiary` is a confirmed target-team player, **re-run role assignment deterministically** to promote the highest-quality target-team participant to `primary` (e.g., target goalie + opposing shooter → goalie becomes `primary`, shooter becomes `secondary`).
3. **All-opponent group:** If all selected subjects are confirmed opponents, `confirmationState` is `"none"` for target-team bonus purposes; existing `OPPONENT_JERSEY_PENALTY` continues to govern selection.
4. **No biometric face recognition:** Team and player attribution uses **only** jersey color, jersey number, goalie/roster matching, and explicit operator tags.

---

## 5. Interaction Taxonomy

### 5.1 Initial Interaction Categories

| Category | Description | Typical Team Mix | Key Visual & Geometric Cues | Implementation Priority |
|---|---|---|---|---|
| **`group_celebration`** | Teammates celebrating a shared achievement (goal, win, shutout, big play). | 2–3 target teammates | Raised arms, embraces/hugs, skates/heads converging, smiles/visible faces, celebratory posture, SigLIP reaction/celebration cue. | **Priority 1 (v1)** |
| **`shared_portrait`** | Multiple recognizable players posing or sharing a calm/joyful photographic moment (stoppage smiles, warmup, goalie + teammate portrait). | 2–3 target teammates (occasionally mixed during handshake) | Co-facing camera (`frontal`/`three_quarter`), visible eyes on `>= 2` players, close side-by-side or arm-around-shoulder spacing, upright/relaxed stance, high facial sharpness. | **Priority 1 (v1)** |
| **`player_connection`** | Congratulations, encouragement, acknowledgment, or emotional exchange (helmet tap, glove bump, congratulating the goalie after a save). | 2–3 target teammates | Mutual orientation or hand-to-helmet / hand-to-shoulder proximity, close head distance, goalie gear + skater reaching in, emotional engagement without full raised-arm goal celebration. | **Priority 2** |
| **`duel`** | Opposing players directly contesting puck possession, body check, stick battle, or race. | Target + opponent (2 players; occasionally 3rd support) | Close torso proximity or overlap, opposing jersey colors, athletic skating crouch / lean, converging stick/arm reach, physical contact or checking posture. | **Priority 2** |
| **`coordinated_play`** | Teammates participating in a common offensive or defensive play (give-and-go pass, screening, 2-on-1 rush). | 2–3 target teammates | Shared direction of attention/skating lean, active stride or shooting/passing reach, moderate spatial separation (`1.5–4.0` torso lengths), synchronized momentum. | **Priority 2** |
| **`goal_mouth_action`** | Goalie and skater(s) participating in the same scoring opportunity or crease scramble. | Target goalie + opponent/teammate, OR opposing goalie + target shooter | At least one subject with `goalie_save` / butterfly / crease stance, converging skater reach/shot vector, SigLIP `netActionScore` / `goalieSaveScore` support. | **Priority 2** |
| **`group_reaction`** | Multiple players reacting simultaneously to the same on-ice event (near-miss, big hit, buzzer, bench cheer). | 2–3 teammates | Synchronized gaze/head orientation toward a shared off-axis focus point, animated upper-body posture, simultaneous reaction cues. | **Priority 2** |
| **`incidental_group`** | Multiple visible players in frame without meaningful interaction (skaters crossing paths, bench lineups, routine faceoff wait, background overlap). | Any | Divergent orientations, neutral upright glide/wait postures, no physical contact or shared convergence, high negative semantic match (bench / passing / whistle). | **Priority 1 (Negative Class)** |
| **`unknown`** | Insufficient geometric or semantic evidence (heavy occlusion, severe truncation, missing keypoints, fallback pose). | Any | Low keypoint visibility, ambiguous geometry, low model confidence, or conflicting signals. | **Priority 1 (Abstention Class)** |

### 5.2 Overlapping Classifications

Real hockey moments frequently span two closely related categories. The representation therefore supports a single **`primaryCategory`** (used for category-specific weight profiles and crop defaults) plus an ordered list **`categories`** of all tags clearing a confidence floor (experimental default `>= 0.45`):

- **Allowed natural overlaps:**
  - `group_celebration` + `player_connection` (teammates hugging and tapping helmets after a goal).
  - `group_celebration` + `shared_portrait` (two teammates smiling directly toward the camera with arms around each other during post-game celebration).
  - `goal_mouth_action` + `duel` (forward and defender battling for a rebound directly in front of a diving goalie).
  - `player_connection` + `goal_mouth_action` (skater skating into the crease to congratulate the goalie after a save).
  - `coordinated_play` + `group_reaction` (teammates simultaneously tracking a puck toward the net).
- **Mutual-exclusion rules:**
  - `incidental_group` and `unknown` are mutually exclusive with positive interaction categories (`group_celebration`, `shared_portrait`, `player_connection`, `duel`, `coordinated_play`, `goal_mouth_action`, `group_reaction`).
  - Whenever `interactionConfidence < 0.35` (experimental threshold), `primaryCategory` falls back to `unknown` and no positive bonus is awarded.

---

## 6. Interaction Detection

Interaction detection fuses **deterministic pose geometry** (cheap, available at Layer 2 on all posed frames, works on WASM) with **SigLIP-2 semantic evidence** (available at Layer 3A on surviving candidates).

### 6.1 Body-Dimension Normalization

To behave consistently across focal lengths (`70 mm` wide corner shots vs `300 mm` telephoto tight crops) and distances to the ice, all spatial distances are computed in **aspect-corrected pixel coordinates** and normalized by the pairwise reference body scale:

```text
torsoLen(i) =
    locateTorso(kp_i, W, H).length                        // preferred when shoulders + hips visible
    ?? (shoulderSpanPx(i) * 1.50)                         // fallback for upper-body portraits
    ?? (0.32 * boxHeightPx(i))                            // fallback when torso keypoints occluded

bodyScale(i, j) = max(16 px, 0.5 * (torsoLen(i) + torsoLen(j)))
```

### 6.2 Geometric Features Derived from Existing Pose Detections

All 12 geometric features are computed deterministically from COCO-17 keypoints (`score >= 0.30`) and normalized boxes:

| # | Geometric Feature | Mathematical Definition (Aspect-Corrected, Normalized by `bodyScale`) | Primary Categories Informed |
|---:|---|---|---|
| 1 | **Normalized inter-player distance** | `centerDistNorm = hypot(cx_i - cx_j, cy_i - cy_j) / bodyScale`, plus `shoulderDistNorm` and `boxEdgeGapNorm`. | All categories; tight (`< 1.4`) favors embrace/duel/portrait; medium (`1.4–3.5`) favors connection/coordinated play. |
| 2 | **Relative head positions** | `headDistNorm = hypot(head_i - head_j) / bodyScale` and vertical alignment `headLevelDiffNorm = \|headY_i - headY_j\| / bodyScale`. | `shared_portrait` (level heads, `headLevelDiffNorm < 0.55`), `group_celebration` (heads clustered close). |
| 3 | **Shoulder orientation** | Per-player yaw proxy from projected shoulder span vs torso length (`shoulderSpan / torsoLen`) and signed `(leftShoulder.x - rightShoulder.x)` order (camera-facing vs away vs turned sideways). | `shared_portrait` (both camera-facing), `duel` / `player_connection` (turned toward each other). |
| 4 | **Relative body orientation** | Angular agreement between player `i`'s estimated facing/gaze horizontal vector `dirX_i` (reusing `smartCrop.ts`'s gaze/lean cue) and vector `p_i → p_j`: distinguishes **mutual facing** (`dirX_i` points toward `j` and `dirX_j` points toward `i`), **co-facing camera** (both `frontal`/`three_quarter`), and **divergent/passing** (pointing away from each other). | `player_connection`, `duel` (mutual facing); `shared_portrait` (co-facing); `incidental_group` (divergent). |
| 5 | **Arm extension toward another player** | Cosine alignment of forearm/arm vector `(wrist_i - shoulder_i)` with unit vector toward peer `j`'s shoulder midpoint or head, weighted by arm reach length `/ bodyScale`. | `player_connection`, `group_celebration`, `duel` (checking/stick reach). |
| 6 | **Hand-to-shoulder / hand-to-helmet proximity** | Minimum distance from either visible wrist of player `i` to player `j`'s shoulders or head center, divided by `bodyScale` (strong cue when `< 0.45`). | `group_celebration` (arm around shoulder), `player_connection` (helmet tap / goalie pat), `shared_portrait` (arms around teammates). |
| 7 | **Raised arms** | Fraction of selected subjects with at least one wrist above shoulder height (`wrist.y < shoulderMid.y - 0.15 * torsoLen`) or `poseScores.celebration >= 45`. | `group_celebration`, `group_reaction`. |
| 8 | **Embrace-like configurations** | Composite cue: `shoulderDistNorm <= 1.25` AND (`boxIoU >= 0.08` OR `boxEdgeGapNorm <= 0.25`) AND at least one arm wrapping/crossing into peer's torso/shoulder zone (`handToShoulderNorm <= 0.50`) AND `headDistNorm <= 1.15`. | `group_celebration`, `player_connection`. |
| 9 | **Shared direction of attention** | Cosine similarity between subjects' gaze/head vectors (or torso-lean vectors when in profile) plus check whether both face the camera (`frontal`/`three_quarter`) or look toward the same off-frame side. | `shared_portrait` (shared camera attention), `group_reaction`, `coordinated_play`. |
| 10 | **Relative player scale** | `scaleConsistency = min(h_i, h_j) / max(h_i, h_j)` (also checked with `torsoLen` ratio). Values `>= 0.70` indicate co-planar depth; `< 0.55` flags foreground/background mismatch. | Filters out background passers-by; validates all positive groups. |
| 11 | **Overlapping or adjacent body regions** | Pairwise `boxIoU`, torso-region overlap, and vertical overlap ratio. Differentiates side-by-side contact (high vertical overlap, low torso occlusion) from stacked front/back occlusion (one torso hides peer's head/chest). | `group_celebration`, `duel`, `shared_portrait`; penalizes accidental overlap where one player blocks another. |
| 12 | **Convergence toward a shared action region** | Intersection/proximity of players' forward stick-reach/lean rays (`wrist` extension + torso lean) within a bounded radius (`<= 1.6 * bodyScale`) in front of the cluster (especially near a goalie stance). | `duel`, `goal_mouth_action`, `coordinated_play`. |

### 6.3 Semantic Evidence (Extending SigLIP-2 Prompt Infrastructure)

Before considering any additional vision-language model, extend the existing `onnx-community/siglip2-base-patch16-256-ONNX` zero-shot pipeline (`src/lib/inferenceStack.ts`, bumping `SIGLIP_PROMPT_VERSION` from `2` to `3`) with interaction-specific positive and negative contrast axes scored via `scoreSiglipContrastAxis`.

**Proposed Interaction Prompt Set (`SIGLIP_GROUP_LABELS`, Hypothesis):**

| Semantic Axis | Positive Descriptions | Negative Descriptions |
|---|---|---|
| **`celebrationGroupScore`** | `"hockey teammates celebrating a goal together with raised arms or hugs"`, `"ice hockey players embracing and smiling excitedly after a score or victory"` | `"unrelated hockey skaters passing each other on open ice"`, `"a crowded hockey team bench waiting for a line change"`, `"a striped hockey referee standing between players"` |
| **`sharedPortraitScore`** | `"two or three ice hockey teammates smiling and posing together facing the camera"`, `"close-up shared sports portrait of hockey teammates with visible faces through cages"` | `"background hockey players unrelated to the main action"`, `"players standing around waiting for a faceoff"`, `"backs of hockey players' helmets turned away from the camera"` |
| **`connectionGroupScore`** | `"ice hockey players congratulating their goalie with helmet taps or glove bumps after a save"`, `"hockey teammates encouraging or acknowledging each other emotionally on the ice"` | `"routine hockey line change at the bench"`, `"a referee breaking up players or signaling during a whistle"`, `"unrelated skaters gliding apart"` |
| **`duelGroupScore`** | `"two opposing ice hockey players competing intensely for the puck in a physical battle"`, `"hockey forward and goalie contesting a close-range shot at the goal crease"` | `"players waiting calmly for a faceoff drop"`, `"unrelated skaters passing each other without puck contact"`, `"a crowded bench or warm-up drill"` |

**Full-Frame vs. Group-Crop Semantic Ablation (Required Local Experiment):**
- **Variant A (Single full-frame pass):** Append the interaction labels to `ALL_SIGLIP_LABELS` in the existing full-frame `runSiglipZeroShot` call. Because SigLIP computes the image embedding once per frame (`[1, 768]`) and text embeddings are tiny/cacheable, adding ~14 labels adds minimal GPU overhead.
- **Variant B (Conditional group-crop pass):** For frames where provisional geometry identifies a 2–3 player candidate group (`eligibleCandidateCount >= 2` and `geometricInteractionScore >= 35`) occupying `< 55%` of the frame area, run a second SigLIP pass on a `1.15×` padded crop around `groupUnionBox` (`cropRawImageNormalized`).
- **Hypothesis to test locally:** Cropping to the candidate group should suppress rink-wide distractions (distant benches, crowds, referees elsewhere on the ice) and sharpen discrimination between genuine 2-player interactions and `incidental_group` — especially on wide-angle shots. Adopt Variant B only if local Phase 3 evaluation shows a measurable F1 gain that justifies the conditional 2nd image-encoder pass.

### 6.4 Geometric–Semantic Fusion & Abstention

- **When both geometry and SigLIP v3 are available (experimental starting blend):**
  - `categoryScore(c) = 0.55 * geometricScore(c) + 0.45 * semanticScore(c)` for `group_celebration`, `shared_portrait`, `player_connection`, and `duel`.
  - **Conflict damping:** If geometry strongly indicates interaction (`>= 70`) while SigLIP negative concepts dominate (`semanticScore < 30`) — or vice versa — attenuate `interactionConfidence` by `0.65×` and flag the conflict in `explanationTags` rather than over-claiming certainty.
- **When SigLIP is unavailable (WASM-only, pre-SigLIP burst phase, or `siglipFallbackReason != null`):**
  - Fall back cleanly to **geometry-only** scoring with capped confidence (`interactionConfidence <= 0.70`), preserving full functionality in pre-semantic burst selection and low-power environments.
- **When `layer2.fallbackReason` is set (pixel silhouette fallback):**
  - Never run group detection; emit `subjects = []`, `primaryCategory = "unknown"`, `groupInteractionScore = null`.

---

## 7. Multi-Player Sharpness

### 7.1 Extending Pose-Guided Sharpness to Every Selected Subject

Extend `evaluatePlayerSharpnessOnRgba` / `evaluateFramedPlayerSharpness` (`src/lib/poseScoring.ts`) so that Layer 2B (`MetricsWorkerPool` in `src/workers/metricsWorker.ts`) evaluates **each selected subject `s_k` (`k ∈ {0, 1, 2}`)** from the **exact same decoded `768 px` oriented RGBA buffer**:

- For each subject `s_k`, compute:
  - `headSharpnessScore`, `eyeDetailScore` (when `eyesVisible` and head short side `>= 24 px`), `torsoSharpnessScore`, `playerSharpnessScore`, `subjectSharpnessScore`, `subjectFocusRatio`, `playerFocusQuality`.
- **Background mask hygiene for groups:** When measuring `subjectFocusRatio` and back-focus (`isBackFocused`) for subject `s_k`, exclude the union bounding box of **all selected subjects** (not just `s_k`) from the background bands so a crisp participating teammate standing beside `s_k` is never mistaken for sharp rink boards!
- **Incidental background isolation:** Blurry bystanders outside `subjects` are never included in `GroupSharpnessSummary` and have **zero effect** on group sharpness.
- **Missing vs. blurry:** If a subject's box or head patch is too small (`< 6 px`) or pixels are unavailable, record `null` for that measurement rather than `0`. Never treat missing measurements as measured blur.

### 7.2 Shot-Type & Interaction-Category Sharpness Priorities

| Interaction Family | Sharpness Evaluation Priority | Tolerance for Depth-of-Field / Motion Spread |
|---|---|---|
| **Shared portraits & celebrations** (`shared_portrait`, `group_celebration`, `player_connection`) | Prioritize **visible facial detail**, `eyeDetailScore` (where resolved), `headSharpnessScore`, recognizable expressions, and **consistent focus across participants**. Use portrait-weighted head emphasis (`wHead ~ 0.50–0.64`) whenever a participant's face is resolved. | **Low tolerance for soft secondary faces:** A tack-sharp primary (`88`) must NOT fully compensate for an unusably blurry secondary (`28`) in a `shared_portrait`. Apply a soft-peer penalty / minimum-focus floor. |
| **Action groups** (`duel`, `coordinated_play`, `goal_mouth_action`, `group_reaction`) | Prioritize **player-level sharpness** (`playerSharpnessScore`), athletic movement, torso/body detail, visibility of the interaction, and equipment/action context. | **Moderate tolerance:** Slight motion blur on a swinging stick, skate spray, or secondary opponent is acceptable provided the primary target-team subject is crisp and the secondary participant remains clearly recognizable (`>= 42`). |

### 7.3 Proposed Collective Sharpness Hypotheses (Require Local Calibration)

Let `s0`, `s1`, `s2` be the measured individual sharpness scores (`0..100`) for `primary`, `secondary`, and `tertiary` (ordered by role).

1. **Primary Weighted Hypothesis:**
   - **Two-player group:**
     ```text
     groupSharpness = 0.60 * primarySharpness + 0.40 * secondarySharpness
     ```
   - **Three-player group:**
     ```text
     groupSharpness = 0.50 * primarySharpness + 0.30 * secondarySharpness + 0.20 * tertiarySharpness
     ```
   *(If any participant's sharpness is `null`, re-normalize weights over measured participants only if `primary` is measured and at least 2 subjects are measured; otherwise set `weightedSharpness = null`.)*

2. **Additional Candidate Measures to Benchmark Locally in Phase 3:**
   - **Minimum participating sharpness:** `minSubjectSharpness = min(s_i)` — directly catches the "one sharp + one ruined" failure mode in `shared_portrait`.
   - **Harmonic mean:** `harmonicMeanSharpness = n / sum(1 / max(1, s_i))` — smooth penalization of weak links without a hard discontinuity.
   - **Sharpness variance / spread:** `sharpnessVariance = var(s_i)` (and `max(s_i) - min(s_i)`) — measures focal-plane consistency across participants.
   - **Simultaneously sharp player count:** `sharpSubjectCount = count(s_i >= minSharpnessGate)` (default gate `44`).
   - **Simultaneously sharp visible face count:** `sharpVisibleFaceCount = count(eyesVisible_i && headSharpness_i >= 50)`.

3. **Shared-Portrait Weak-Link Guardrail (Hypothesis):**
   For `shared_portrait` (and face-forward `group_celebration`), investigate capping `effectiveGroupSharpness` when `minSubjectSharpness < minSharpnessGate`:
   ```text
   // Experimental hypothesis: prevent sharp primary from hiding an unusable secondary portrait peer
   if (primaryCategory === "shared_portrait" && minSubjectSharpness !== null && minSubjectSharpness < minSharpnessGate) {
     effectiveGroupSharpness = min(weightedSharpness, minSubjectSharpness + 12);
   }
   ```
   Local evaluation against photographer ratings will determine whether weighted mean, harmonic mean, or minimum-capped weighted mean best predicts keeper decisions.

---

## 8. Group Interaction Score & Portfolio Ranking Integration

### 8.1 Normalized Group Interaction Score (`0..100`)

Define `groupInteractionScore ∈ [0, 100]` (null when `subjects.length < 2` or `primaryCategory ∈ {"incidental_group", "unknown"}`) as a weighted combination of six normalized `0..100` sub-components:

| Component | Initial Experimental Default Weight | Signal Inputs |
|---|---:|---|
| **Multi-player sharpness** | **30%** | `weightedSharpness` + harmonic/min-focus consistency (category-aware). |
| **Interaction evidence** | **25%** | Fused geometric + SigLIP semantic score for `primaryCategory` (damped by disagreement). |
| **Facial visibility & expression** | **15%** | Mean `faceEyeScore` across participants, `sharpVisibleFaceCount / n`, smiling/celebration expression cues. |
| **Group composition** | **15%** | `groupUnionBox` balance, headroom, spacing harmony, non-edge-jammed framing, low bystander clutter. |
| **Target-team relevance** | **10%** | Share of confirmed/provisional target-team participants (with primary target-team requirement). |
| **Subject visibility & occlusion** | **5%** | Inverse of mean `occlusionRatio` and `truncationSeverity` across selected subjects. |

### 8.2 Category-Specific Experimental Weight Profiles (Hypotheses)

Different hockey moments emphasize different photographic qualities. Phase 3 local evaluation should compare the default weights above against category-specific profiles:

| Component | Default | `group_celebration` | `shared_portrait` | `player_connection` | `duel` | `goal_mouth_action` | `coordinated_play` | `group_reaction` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Multi-player sharpness | 30% | 25% | **35%** | 28% | 30% | 30% | 30% | 28% |
| Interaction evidence | 25% | **30%** | 15% | **28%** | **30%** | **30%** | **28%** | **28%** |
| Facial visibility & expression | 15% | **20%** | **25%** | **20%** | 8% | 10% | 10% | **18%** |
| Group composition | 15% | 12% | 13% | 12% | 15% | 14% | 15% | 13% |
| Target-team relevance | 10% | 10% | 8% | 8% | 10% | 10% | 11% | 8% |
| Subject visibility & occlusion | 5% | 3% | 4% | 4% | 7% | 6% | 6% | 5% |

### 8.3 Bounded Contribution to Layer 4 `finalScore`

To preserve the carefully calibrated existing single-subject ranking in `src/lib/portfolioRanker.ts`, group quality enters Layer 4 **only as a bounded, confidence-gated additive bonus** (`appliedRankingBonus`), never replacing the base 5-dimension `ScoringWeights`:

```text
// Proposed experimental formula (evaluated in Shadow mode first in Phase 4)
MAX_GROUP_RANKING_BONUS = 6.0   // experimental ceiling (points on 0..100 scale)

eligible =
    !isBlurry                                         // strict primary sharpness gate preserved
 && primarySharpness >= minSharpnessGate
 && confirmationState === "confirmed"                 // requires confirmed target-team primary
 && primaryCategory !== "incidental_group"
 && primaryCategory !== "unknown"
 && interactionConfidence >= 0.45
 && groupInteractionScore !== null
 && groupInteractionScore >= 55

rawBonus = MAX_GROUP_RANKING_BONUS
  * clamp01((groupInteractionScore - 55) / 45)
  * clamp01((interactionConfidence - 0.35) / 0.55)

// Anti-double-counting damping against existing Layer 2/3 celebration & action boosts:
alreadyCreditedBoost =
    max(
      existingCelebrationBoost(photo),    // from poseScores.celebration & siglipMoments.reactionScore
      existingHighIntensityActionBoost(photo) // +6 movementSubScore from HIGH_INTENSITY_ACTIONS
    )
appliedRankingBonus = clamp(rawBonus - 0.50 * alreadyCreditedBoost, 0, MAX_GROUP_RANKING_BONUS)
```

*(Note: When `appliedRankingBonus > 0`, `finalScore = min(100, baseFinalScore + appliedRankingBonus)`. In Phase 4 Shadow mode, `appliedRankingBonus` is recorded as `shadowGroupBonus` while `finalScore` stays strictly equal to baseline.)*

### 8.4 Guardrails (Hard Invariants)

1. **Preserve primary-player sharpness requirements:** Frames failing `minSharpnessGate` or `back_focused` (`backFocusGate = max(50, minSharpnessGate + 6)`) remain strictly capped in `0..24.9` and receive `appliedRankingBonus = 0`.
2. **Avoid rewarding unrelated crowds:** `incidental_group`, `unknown`, and wide crowds (`playerCount >= 4` without a tightly cohesive 2–3 player interaction core) receive `appliedRankingBonus = 0`.
3. **Avoid double-counting celebration and action scores:** Explicitly discount `rawBonus` when `movementSubScore` already absorbed high `poseScores.celebration`, `siglipMoments.reactionScore`, or `HIGH_INTENSITY_ACTIONS` credit, so a routine single-player fist-pump with a bystander cannot double-dip.
4. **No automatic 3-player bias over 2-player shots:** All 6 sub-components are normalized to `[0, 100]` independently of whether `subjects.length` is `2` or `3`. A sharp, expressive 2-player celebration outranks a mediocre 3-player huddle.
5. **Preserve exceptional individual portraits:** Solo photos (`subjects.length === 1`) incur `0` penalty, and the `<= 6.0` ceiling ensures a `92`-point tack-sharp solo portrait is never displaced by a mediocre `75`-point group shot.
6. **Preserve manual operator decisions:** Operator `pick`, `reject`, `operatorBlurry`, star ratings, manual jersey/player assignments, and manual group overrides always take precedence.
7. **Preserve confirmed roster coverage:** Pass 1 (`minPortraitsPerPlayer`, `minBodyPerPlayer`) and Pass 2 (`preferredMinPerPlayer`) continue to guarantee confirmed coverage for every roster player. Confirmed target-team `secondary`/`tertiary` players matched by VLM already appear in `photo.matchedPlayers` (contributing to player coverage counts) while `showsPlayerAs` preserves primary framing checks so a tiny background cameo never satisfies a player's solo portrait minimum.
8. **Zero degradation under low confidence:** Whenever `interactionConfidence < 0.45` or team identity is unconfirmed (`confirmationState !== "confirmed"`), `appliedRankingBonus = 0` and ranking reproduces the baseline identically.

---

## 9. Burst Selection Integration

### 9.1 Canonical Celebration Burst Example

Consider a 5-frame burst captured at 10 fps immediately after a goal:

| Frame | Observation | Primary Sharp | Group Sharp (`2–3p`) | Visible Sharp Faces | Category / Phase | Desired Outcome |
|---|---|---:|---:|---:|---|---|
| **A** | One sharp skater gliding toward teammates | `86` | `null` (1 player) | `1` | Solo approach | Current burst leader (highest solo focus). |
| **B** | Two players beginning to embrace (side profile) | `84` | `80` (2 players) | `1` | `group_celebration` (entry) | Transition frame; superseded by Frame C. |
| **C** | **Three players celebrating with visible faces** | `83` | **`82` (3 players)** | **`3`** | `group_celebration` (peak) | **Must survive burst pruning and win/challenge burst slot.** |
| **D** | Three players celebrating, one face obscured by glove | `83` | `78` (3 players) | `2` | `group_celebration` (occluded) | Redundant & inferior to Frame C; mark `burst_duplicate`. |
| **E** | Players separating, turning away | `84` | `68` (incidental) | `0` | `incidental_group` (exit) | Inferior to A & C; mark `burst_duplicate`. |

Under the current `assignBursts` (`maxSurvivorsPerSubBurst = 2`, ordered solely by primary `measuredPlayerSharpness`), Frame A (`86`) takes slot 1 and Frame B or E (`84`) takes slot 2 — **dropping Frame C (`83`) as `burst_duplicate` before SigLIP ever evaluates it**.

### 9.2 Preserving Promising Group Candidates Before Semantic Scoring

Without altering `burstId` boundaries (`burstGapMs = 450`, `dHash` split `<= 28`):

1. **Burst Slot-2 Group Preservation (inside `assignBursts` / `burstSelection.ts`):**
   - Keep **Slot 1** strictly protected as the sharpest eligible leader (Frame A in the example above), preserving baseline sharpness guarantees.
   - When `maxSurvivorsPerSubBurst >= 2`, there are `>= 3` eligible sharp frames, and the group has no overriding manual pins, inspect whether a non-leader candidate `C` exhibits a **meaningful group composition upgrade** over Slot 1 and Slot 2:
     - `C` has `subjects.length >= 2` with provisional geometric interaction (`primaryCategory ∈ {group_celebration, shared_portrait, player_connection, goal_mouth_action, duel}` and `geometricScore >= 55`);
     - `C` meets sharpness guardrails: `primarySharp(C) >= primarySharp(slot2) - 6` AND `weightedGroupSharpness(C) >= minSharpnessGate + 8` (hypotheses);
     - `C` represents a distinct composition from Slot 1 (e.g., `subjects.length` increased from `1 → 2/3`, OR `sharpVisibleFaceCount` increased by `>= 1`, OR interaction phase transitioned from non-embrace → embrace).
   - If multiple group candidates qualify (e.g., B, C, D), choose the one with highest **pre-semantic group quality** (`0.45 * weightedSharpness + 0.30 * geometricInteraction + 0.25 * visibleFaceQuality`), so **Frame C beats B and D**, while D is marked `burst_duplicate` as redundant.

2. **Pre-SigLIP Action/Group Reserve (`selectPreSiglipCandidates` in `src/pipeline/recoveryPlanner.ts`):**
   - Extend the existing 10% round-robin `cueKeys` (`shootingReach`, `goalieSave`, `celebration`) to include a **`groupMoment` cue queue** (eligible when `subjects.length >= 2`, `!fallbackReason`, `weightedSharpness >= minSharpnessGate + 6`, provisional `geometricScore >= 55`, and primary is not a confirmed opponent).
   - This **reuses the existing global SigLIP cap** without increasing the inference budget or letting group shots starve solo shots/saves.

### 9.3 Comparing Group Quality Within a Burst & Avoiding Redundancy

- **Redundancy suppression within a burst:** Two frames in the same `burstId` showing the same `subjects.length`, same `primaryCategory`, `|sharpVisibleFaceCount_1 - sharpVisibleFaceCount_2| == 0`, and normalized `groupUnionBox` IoU `>= 0.70` are treated as redundant celebration variants; only the highest-quality frame (typically Frame C over Frame D) should be retained as a survivor or chosen in Pass 3.
- **Pass 3 Burst Tie-Break Extension (`src/lib/portfolioRanker.ts`):**
  Extend the existing sharpness-guarded Pass 3 burst tie-breaker (`PASS3_BURST_MOMENT_SCORE_BAND = 3.0`, `PASS3_BURST_MOMENT_MIN_GAIN = 6.0`) so that within the same `burstId`:
  - A confirmed group alternative `alt` (Frame C) can win the burst slot over a slightly sharper solo leader `bestCand` (Frame A) when:
    - `alt` maintains primary sharpness (`altPrimarySharp >= bestSharp - 4`) AND strong group sharpness (`altWeightedGroupSharp >= minSharpnessGate + 10`),
    - `alt` sits within an expanded experimental band (e.g., `bestEff - altEff <= 4.0` or already outscores `bestCand` once `appliedRankingBonus` is included),
    - `alt` delivers confirmed multi-player interaction (`confirmationState === "confirmed"`, `groupInteractionScore >= 70`, `sharpVisibleFaceCount >= 2` for celebrations/portraits), and
    - `alt` does not violate confirmed opponent-tier guardrails.

### 9.4 Coordination with the Existing `Distinct` Moment-Diversity Proposal

[`docs/distinct-bursts.md`](../docs/distinct-bursts.md) defines `distinct-v1` with an explicit scope restriction: `playerCount === 1` (`Comparability` rule 1) so subject switches in traffic cannot trigger false pose-change swaps.

To keep both proposals clean and non-conflicting:
- **Do not modify `distinct-v1` for solo bursts** (`playerCount === 1` remains governed by single-player normalized joint displacement `D`).
- **Disjoint scope partition:** Group-composition slot-2 selection operates strictly on bursts containing at least one multi-subject frame (`subjects.length >= 2` with provisional interaction evidence) — bursts that `distinct-v1` already classifies as `outside_scope`.
- **Shared contracts:** Both policies share the same pure `burstSelection.ts` decision boundary, preserve `burstId` / `burstIndex` / `burstSize` / `isBurstLeader`, respect operator pins, support `control` / `shadow` / active policy switching, and never run extra model passes during shadow comparison.

---

## 10. Group-Aware Automatic Cropping

Extend `src/lib/smartCrop.ts` (`computeSmartCrop`) and [`specs/enhance-auto-crop.md`](enhance-auto-crop.md) to consume `layer2.groupInteraction` when a valid multi-subject group (`subjects.length >= 2` and `primaryCategory ∉ {"incidental_group", "unknown"}`) is present and `photo.disableGroupAutoCrop !== true`.

### 10.1 New Group Crop Profiles

| Crop Profile | Trigger Signals | Target Group Fill (Height) | Headroom / Footroom | Horizontal & Interaction Margins | Preferred Aspect |
|---|---|---:|---|---|---|
| **`group_portrait`** | `primaryCategory === "shared_portrait"` (2–3 subjects) | Group union fills `70–86%` height | Top: `9–13%` above **highest helmet crown** across all subjects. Bottom: clean snap at shared **mid-chest / waist / mid-thigh** plane (never bisecting any participant's joint). | `12–18%` breathing room outside outermost shoulders; balanced left/right symmetry around group centroid. | `3:2` / `4:3` landscape; **`4:5` portrait allowed** for tight 2-player vertical portraits when full group fits (`groupHullPixelAspect < 0.90`, `>= 1080×1350`). |
| **`group_celebration`** | `primaryCategory === "group_celebration"` or `"player_connection"` (2–3 subjects) | Group union fills `62–78%` height | Top: **`14–22%` above highest raised wrist or helmet crown** across all participants. Bottom: full skates + `8–12%` footroom if any participant has unclipped ankles; else waist/mid-thigh snap. | Preserve full embraces, arm wraps, glove bumps, and helmet taps; symmetric breathing room (`10–16%` each side). | Landscape (`3:2` or `4:3`); **`4:5` portrait allowed** only for tight 2-player hugs fitting cleanly without clipping raised arms or faces. |
| **`two_player_interaction`** | `subjects.length === 2` with `duel`, `goal_mouth_action`, `coordinated_play`, or `group_reaction` | Group union fills `58–76%` height | Top: `9–13%` above highest helmet/mask. Bottom: `8–14%` below lowest skate blade / goalie pad when unclipped. | Preserve stick-blade / puck-contest zone between or ahead of players (`+15–22%` torso-length buffer on active stick side; goalie pad expansion `+20%` if either subject is a goalie). | Landscape (`3:2` or `4:3`). |
| **`three_player_interaction`** | `subjects.length === 3` with `duel`, `goal_mouth_action`, `coordinated_play`, or `group_reaction` | Group union fills `56–74%` height | Same as `two_player_interaction` across all 3 participants. | Wide horizontal framing (`>= 10%` outer margin each side) preserving crease, sticks, and outer elbows of all 3 players. | Landscape (`3:2` or `4:3`); never `4:5` portrait. |

### 10.2 Multi-Subject Safety Hull & Composition Rules

1. **Per-participant anatomical hull union:** Run `buildSafetyGeometry`'s helmet crown, eye box, shoulder pad, glove-extrapolation (`wrist + 0.40 * (wrist - elbow)`), and skate-blade rules independently for **each selected subject `s_k`**, then take the union `S_group = union(S_0, S_1[, S_2])`.
2. **Face & arm-interaction protection:** Explicitly union all participating `eyeFocusBox`es and all forearm/wrist segments involved in detected embraces, helmet taps, or stick contests into `S_group`.
3. **Collective anti-amputation joint guards:** Build the union of `forbiddenBands` across all selected subjects (`neck`, `elbows/wrists`, `knees`, `ankles/blades`). Snap the bottom edge downward first (to preserve all unclipped skates) or upward only if a clean plane exists above forbidden bands for **every** participant.
4. **Visual balance & whitespace control:**
   - Place the horizontal centroid of `S_group` near `0.48–0.52` for symmetric moments (`group_celebration`, `shared_portrait`, head-to-head `duel`), or shift gently (`0.42–0.58`) for directional `coordinated_play` / `group_reaction` with strong shared `dirX`.
   - Prefer cropping out excess empty ice/boards outside `S_group` while maintaining the edge-cleanliness penalty against bisecting non-participating bystanders and `isReferee: true` officials across `20%..80%` of their box width.
5. **Aspect ratio & fallback rules:**
   - Evaluate candidate ratios (`3:2`, `4:3`, and `4:5` when eligible) against the **entire `S_group`**.
   - **Never force `4:5` portrait** if doing so clips a participant's shoulder/arm, violates headroom/footroom, drops below `1080×1350 px`, or reduces horizontal breathing room below `8%`.
   - Enforce all existing ISO-scaled max zoom caps (`2.0×` at `<=1600`, `1.75×` at `<=4000`, `1.50×` at `<=8000`, `1.30×` at `>8000`), sharpness cap (`1.35×` when `weightedSharpness < 58`), and landscape pixel floor (`1200×1600 px`).
   - If no candidate satisfies `S_group` + resolution + zoom constraints (or trims `< 15%` area on an already well-framed group), **fall back cleanly to a wider crop or the original full frame (`applied: false`)**.

---

## 11. Gallery & Loupe Experience

### 11.1 Gallery Filtering & Sorting (`PhotoGrid.tsx` / Filter Bar)

Proposed additive controls that integrate with existing funnel/roster filters without cluttering the default review flow:

- **Filters:**
  - `Group interactions` (any photo with `subjects.length >= 2` and `primaryCategory ∉ {"incidental_group", "unknown"}`)
  - `Celebrations` (`categories` includes `"group_celebration"`)
  - `Shared portraits` (`categories` includes `"shared_portrait"`)
  - `Sharp players`: `Any` | `2+ sharp` | `3 sharp` (`sharpness.sharpSubjectCount >= N`)
- **Sort option:** `Group interaction score` (descending, placing non-group frames cleanly after scored groups).

### 11.2 Loupe Inspection Overlays (`LoupeModal.tsx`)

When inspecting a frame with `groupInteraction.subjects.length >= 2` (toggleable overlay, defaulting to clean photo view or matching the existing subject overlay toggle):

- **Role-coded bounding boxes:** Render `primary` (solid border + badge `P1`), `secondary` (dashed border + badge `P2`), and `tertiary` (dotted border + badge `P3`) using both distinct line styles/labels and high-contrast colors for accessibility.
- **Per-player sharpness & team chips:** Beside each subject badge (and in the Loupe metadata sidebar), display:
  - Individual sharpness (`Player 84 · Head 87 · Sharp` or `Unmeasured`),
  - Team affiliation & source (`Target · Jersey color`, `Target · #14 (VLM)`, `Opponent`, or `Team uncertain`).
- **Interaction summary & promotion explanation:** Display `primaryCategory` (+ overlapping tags), `interactionConfidence`, `groupInteractionScore`, and a one-line explanation derived from `explanationTags` (e.g., *"Promoted +3.8 pts · Confirmed 3-player goal celebration · 3 sharp visible faces · Mutual embrace"* or *"Shadow only · Team membership unconfirmed"*).
- **Group crop preview:** Show the computed group crop rectangle and profile label (`group_celebration`, `group_portrait`, etc.) on the Loupe canvas alongside a toggle to compare full frame vs. group crop.

### 11.3 Lightweight Operator Feedback & Undo/Redo Integration

Extend `OperatorFields` and `OperatorIntent` in `src/lib/operatorEdits.ts` so every group action participates in `recordEdits`, `undoEdits`, `redoEdits`, and `CullingDecision` persistence:

| Operator Action | Effect on `PhotoRecord` | Undoable? | Learning Signal (`CullingDecision` Intent) |
|---|---|---|---|
| **Confirm / correct interaction** | Stores `manualGroupCategory` (override or confirm `primaryCategory`). | Yes | Records `"group_confirm"` or `"group_relabel"` with old/new category. |
| **Mark incorrect interaction** | Sets `manualGroupCategory = "incidental_group"`, zeroes `appliedRankingBonus`. | Yes | Records `"group_reject"` (strong negative example for calibration). |
| **Remove incidental subject** | Adds `subjectId` to `manualExcludedSubjectIds`, triggers deterministic recompute of 1- or 2-subject group & crop. | Yes | Records `"group_remove_subject"`. |
| **Change primary subject** | Sets `manualPrimarySubjectId`, promotes selected participant to `primary`, re-evaluates group & crop. | Yes | Records `"group_set_primary"`. |
| **Mark exceptional group photo** | Applies favorite (`pick` + `starRating >= 4`) and tags `exceptionalGroup: true`. | Yes | Records `"pick"` + `"group_exceptional"` intent. |
| **Disable group-aware cropping** | Sets `disableGroupAutoCrop: true` (falls back to single-subject crop or full frame if `disableAutoCrop` is also set). | Yes | Records `"group_crop_disable"` (audit signal for crop acceptance). |

---

## 12. Personalized Learning Integration

### 12.1 Versioned Feature Schema (`FEATURE_VERSION = "hockey-3"`)

Preserve the core anti-leakage invariant in `src/learning/features.ts`: **never derive numerical features from operator edits, roster assignments, selection status, global ranks, or model predictions**. Only immutable analysis measurements from Layer 1–3 enter `PhotoFeatures`.

Bump `FEATURE_VERSION` from `"hockey-2"` to **`"hockey-3"`** and append the following normalized `[0, 1]` group features (with corresponding bits in `missingFeatures: Uint8Array` whenever absent, e.g., on single-player shots or migrated `"hockey-2"` records):

| Feature Group | Proposed Columns in `NUMERICAL_FEATURE_NAMES` | Encoding / Range |
|---|---|---|
| **Interaction category** | `groupCatCelebration`, `groupCatSharedPortrait`, `groupCatConnection`, `groupCatDuel`, `groupCatCoordinatedPlay`, `groupCatGoalMouth`, `groupCatReaction`, `groupCatIncidental` | `0..1` category confidence (`0` if absent; missing bit `1` if group analysis not run). |
| **Interaction confidence** | `groupInteractionConfidence` | `0..1` (`interactionConfidence`). |
| **Subject & sharpness counts** | `groupSubjectCount`, `groupSharpSubjectCount`, `groupVisibleFaceCount`, `groupTargetTeamCount` | Divided by `3` (`0..1`). *(Note: `groupTargetTeamCount` uses only Layer 2 jersey-color / Layer 3 VLM evidence, never manual roster edits.)* |
| **Individual subject sharpness** | `groupPrimarySharpness`, `groupSecondarySharpness`, `groupTertiarySharpness` | Divided by `100` (`0..1`; missing bit `1` when slot absent or unmeasured). |
| **Collective sharpness stats** | `groupWeightedSharpness`, `groupMinSharpness`, `groupSharpnessVariance` | Sharpness `/ 100`; variance `/ 1000` clamped `0..1`. |
| **Relative subject prominence** | `groupSecondaryRelHeight`, `groupSecondaryRelArea`, `groupTertiaryRelHeight`, `groupScaleConsistency` | `0..1` ratios. |
| **Interaction geometry** | `groupPrimarySecondaryDist`, `groupMutualOrientation`, `groupPhysicalContact`, `groupEmbraceScore`, `groupRaisedArmsRatio`, `groupSharedAttention`, `groupActionConvergence` | Distance clamped `min(1, dist / 5.0)`; all others `0..1`. |
| **Group crop characteristics** | `groupCropApplied`, `groupCropFillHeight`, `groupCropIsPortrait` | Indicator / `0..1` ratio. |

### 12.2 Investigating Photographer Preferences & Historical Compatibility

- **Preference hypotheses to test locally:** Does the photographer systematically prefer (a) `group_celebration` over solo goals, (b) `shared_portrait` stoppage smiles, (c) frames with `>= 2` sharp target teammates, (d) emotional facial expressions in groups, (e) competitive `duel`/`goal_mouth_action` contact, or (f) tight 2-player vs. 3-player compositions?
- **Historical retained-only album compatibility (`HistoricalObservation`):**
  - Existing `"hockey-2"` historical records remain readable without forcing immediate re-extraction: the training engine aligns schemas via `featureVersion` and marks newly added `"hockey-3"` columns as missing (`missingFeatures[i] = 1`) until the user optionally refreshes historical features on their laptop.
  - Because retained-only albums provide positive-only observations (`label: "positive"`), group-feature weights should be learned primarily from **explicit culling decisions and burst preferences** (`CullingDecision` + pairwise `burstPreference` in `src/learning/engine.ts`) while historical albums contribute affinity priors only when group features are re-extracted consistently across retained and live pools.
- **Bounded influence preserved:** Personalized adjustments remain capped by `MAX_ADJUSTMENT = 8` (`src/learning/ranking.ts`) and never override manual decisions or blur gates.

---

## 13. Local Evaluation Protocol (Laptop-Only)

> **Environment Boundary:** All evaluation involving real hockey photographs **must run locally on the photographer's laptop**, where original game directories, retained albums, and SD cards reside. Cloud development agents have zero access to these files and **must never fabricate evaluation results**.

### 13.1 Evaluation Dataset Tiers

Local benchmarking should assemble six clearly separated pools outside the git repository:

1. **Historical retained photographs:** Curated past-season keepers (useful for recall / false-negative checks and preference analysis, not false-positive rates).
2. **Complete unfiltered game directories:** Full raw/JPEG game shoots (`2,000–14,000` frames/game) to measure realistic precision, false positives, burst behavior, portfolio yield, and latency.
3. **Representative celebration & shared-portrait bursts:** Complete contiguous bursts spanning approach → peak → exit (including frames like A–E in Section 9.1).
4. **Manually annotated interaction photographs:** Stratified local sample covering all 9 taxonomy categories across multiple lighting conditions, arenas, and both white/dark jersey games.
5. **Hard negative examples:** Crowded benches, line changes, faceoff waits, referees standing between skaters, skaters gliding past each other, foreground blurry photobombers, and back-focused crowds.
6. **Held-out unseen games (strict validation lockbox):** At least 2–3 complete games never inspected during threshold tuning or prompt iteration.

**Strict Anti-Leakage Rule:** Always split development and validation **by game** (never by frame or burst). Sibling burst frames, same-shift sequences, and cropped/edited derivatives must stay strictly within one game partition.

### 13.2 Lightweight Local Annotation Schema (`group-annotations.v1`)

Store annotations outside the repository (e.g., `~/hockey-pic-eval/annotations.json`) as a lightweight JSON document:

```json
{
  "schemaVersion": "group-annotations.v1",
  "createdAt": "2027-01-15T00:00:00Z",
  "games": [
    {
      "gameId": "game_001",
      "split": "dev",
      "targetTeamJersey": "color",
      "photos": [
        {
          "photoId": "sha256-or-local-opaque-id",
          "burstGroupLabel": "play_012",
          "interactionCategory": "group_celebration",
          "secondaryCategories": ["player_connection"],
          "participatingSubjects": [
            {
              "labelId": "p1",
              "box": { "x1": 0.22, "y1": 0.18, "x2": 0.44, "y2": 0.86 },
              "isPrimary": true,
              "team": "target",
              "focusQuality": "tack_sharp"
            },
            {
              "labelId": "p2",
              "box": { "x1": 0.41, "y1": 0.20, "x2": 0.63, "y2": 0.85 },
              "isPrimary": false,
              "team": "target",
              "focusQuality": "sharp"
            }
          ],
          "groupFocusQuality": "sharp",
          "interactionSignificance": "high",
          "preferredBurstFrame": true,
          "cropAcceptable": true,
          "keeperDecision": "keep",
          "notes": "Three-player hug after second-period goal"
        }
      ]
    }
  ]
}
```

Field values:
- `interactionCategory` / `secondaryCategories`: values from `GroupInteractionCategory`.
- `team`: `"target" | "opponent" | "unknown"`.
- `focusQuality` / `groupFocusQuality`: `"tack_sharp" | "sharp" | "soft" | "blurry" | "unknown"`.
- `interactionSignificance`: `"high" | "medium" | "low" | "none"`.
- `preferredBurstFrame`: `boolean | null` (marks best set within `burstGroupLabel`; ties allowed).
- `cropAcceptable`: `boolean | null`.
- `keeperDecision`: `"keep" | "reject" | "blurry" | "uncertain"`.

### 13.3 Evaluation Metrics

| Area | Primary Metrics | Notes / Failure Modes Caught |
|---|---|---|
| **Subject selection** | Primary accuracy (`IoU >= 0.50`), participating-subject precision & recall (`IoU >= 0.50`), official/bystander intrusion rate | Verifies blurry foreground opponents and referees are excluded. |
| **Interaction classification** | Per-category precision, recall, F1 (macro & Priority-1 `group_celebration` / `shared_portrait`), hard-negative false-positive rate | Separates true celebrations/portraits from benches, faceoffs, and passing skaters. |
| **Sharpness** | Spearman rank correlation & ordinal agreement (`quadratic weighted kappa`) between `weightedSharpness` / `harmonicMean` / `minSubjectSharpness` and photographer `groupFocusQuality` | Tests whether weighted mean, harmonic mean, or min-capped formula best matches human eyes. |
| **Ranking** | `Precision@K`, `Keeper Recall@K`, `NDCG@K` (`K ∈ {50, 100, 200}`) on complete games | Confirms group promotion lifts album quality without hurting solo keepers. |
| **Burst selection** | Preferred-frame agreement (Top-1 and Top-2 survivor recall on labeled celebration/interaction bursts) | Verifies Frame C survives before SigLIP and beats redundant/approach frames. |
| **Composition** | Group crop acceptance rate, participant head/face/limb truncation rate (`0%` target for helmet/face cuts), `4:5` portrait error rate | Ensures "do no harm" across 2- and 3-player crops. |
| **Portfolio** | Celebration yield, shared-portrait yield, group diversity, confirmed roster coverage (`met`/`partial`/`missing` counts — zero regression gate) | Prevents group promotion from crowding out scarce roster players or solo portraits. |
| **Performance** | Photos/sec, peak WebGPU memory / buffer residency, additional per-frame ms (RTMO retention, 3rd-player ViTPose rate, multi-subject sharpness, SigLIP v3 full vs crop) | Guards local browser responsiveness on 8,000–14,000 photo cards. |

### 13.4 Required Ablation Matrix & Statistical Reporting

Compare five frozen variants on identical inputs, model versions, and settings:

1. **V0 — Current baseline** (unmodified live pipeline).
2. **V1 — Geometry-only interaction detection** (3-subject selection + 12 pose-geometry features, no multi-player sharpness or new SigLIP prompts).
3. **V2 — Geometry + multi-player sharpness** (adds per-subject sharpness & collective sharpness aggregates).
4. **V3 — Geometry + semantic classification** (adds SigLIP-2 v3 interaction prompts; separately ablate full-frame vs. conditional group-crop).
5. **V4 — Full group-aware ranking & cropping** (adds bounded `appliedRankingBonus`, burst slot-2 preservation, Pass 3 group tie-break, and group crop profiles).

**Uncertainty & Paired Reporting:** Report per-game paired deltas (`V_k - V0`), denominators, and 95% bootstrap confidence intervals resampled across games where `>= 5` games are available. Do not promote a variant whose gain comes from a single outlier game or fails on unseen validation games.

### 13.5 Proposed Future Local Evaluation CLI Interface

Consistent with `scripts/eval-ranking.mjs`, `scripts/eval-pose-models.mjs`, and `scripts/eval-lib.mjs` (proposed interfaces for Phase 3 implementation):

```sh
node scripts/eval-group-interaction.mjs \
  --input /path/to/game \
  --annotations /path/to/annotations.json \
  --baseline \
  --json

node scripts/eval-group-interaction.mjs \
  --input /path/to/retained-albums \
  --compare-variants \
  --report /path/to/local-report
```

**Privacy & Repository Hygiene (Mandatory):**
- Keep all photographs, annotation JSON files, extracted embeddings, and generated evaluation reports **strictly outside the repository** (never commit them or paste private filenames/paths into PR descriptions).
- Default `--json` output must emit **aggregate metrics only**, omitting file paths, photo filenames, and player names unless an explicit local-only debug flag (e.g., `--include-paths`) is passed.

---

## 14. Performance Constraints & Complexity Analysis

Preserve Hockey Pic's 100% local-first browser architecture, single-stage WebGPU residency, and bounded worker concurrency.

### 14.1 Resource Reuse & Computational Budget

| Operation | Strategy to Bound Cost | Complexity / Estimated Overhead | Hardware Measurement Needed Locally |
|---|---|---|---|
| **Stage-1 multi-person detections** | Reuse `Xenova/RTMO-l` detections already decoded per frame. Retain top `M <= 6` candidates instead of discarding after `selectPrimarySubject`. | `O(1)` extra GPU cost (`0 ms` GPU); tiny JS memory (`< 4 KB/frame` transient). | Verify negligible GC pressure across `8,000–14,000` photos. |
| **Conditional 3rd-player ViTPose** | Keep `maxDetections = 2` for standard frames. Trigger a 3rd ViTPose crop **only** when a 3rd non-referee candidate passes scale (`>= 0.55 × primaryH`), proximity (`<= 3.5` torso lengths), and focus gates. | `0%` extra ViTPose calls on solo/2-player frames; `+1` `192×256` crop only on qualifying 3-player candidates. | Measure trigger rate (`%` of frames) and per-crop ms on M-series WebGPU (`fp16`). |
| **Pair & triple search + 12 geometric features** | Hard-cap candidate pool to `M <= 6` → at most `15` pairs + `20` triples (`<= 35` evaluations/frame). | `O(M³)` with `M <= 6` → `< 0.2 ms/frame` pure JS. | Confirm `< 1%` of Layer 2 wall time in `ComputeWorker` / `InferenceWorker`. |
| **Multi-player sharpness (Layer 2B)** | Pass `subjects` (1–3 boxes + keypoints) inside the **existing** `measure_player_sharpness` request to `MetricsWorkerPool`. Measure all 1–3 subjects on the **same decoded `768 px` RGBA buffer** (zero extra image decoding). | `~1.6–2.4×` sharpness CPU loop on 2–3 player frames only; overlapped with GPU pose on next frame. | Verify `MetricsWorkerPool` (2–4 workers) stays ahead of GPU pose throughput without becoming the bottleneck. |
| **SigLIP-2 v3 semantic scoring** | Single full-frame pass adds ~14 text labels (cached text embeddings, same 1 image forward pass). Conditional group-crop pass (if adopted after ablation) fires only on geometrically promising small-union groups. | Full-frame: near-zero extra image-encoder cost. Optional crop pass: `+1` `256×256` pass on gated subset only. | Measure full-frame ms/photo delta and gated crop trigger rate + total Layer 3A time. |
| **Single-stage GPU residency** | No new models loaded concurrently. `unloadOtherSessions` continues disposing Pose + ViTPose before SigLIP, and SigLIP before Qwen3-VL. | Zero increase in peak resident model count (stays within 24 GB unified memory). | Monitor Chrome WebGPU peak allocation across a full 10,000-photo run. |
| **WASM-only device degradation** | `vitposeRefinement` remains `gpuOnly: true` (skipped cleanly on WASM). Pair/triple geometry and multi-player sharpness run identically on RTMO keypoints; interaction detection degrades gracefully to geometry-only if SigLIP is disabled/slow. | Bounded CPU work; no browser tab freeze or OOM. | Smoke-test on WASM-only path (`webgpuAvailable: false`). |

### 14.2 Persistence Footprint

Persist only compact normalized summaries in IndexedDB (`Layer2PoseAnalysis.groupInteraction` — roughly `1.5–2.5 KB` JSON per multi-subject frame, `0` extra bytes for solo frames when `null`/omitted). Never persist raw crops, RGBA patches, or redundant candidate lists.

---

## 15. Proposed Implementation Phases

Each phase has clear boundaries so a local coding agent can implement, test, and benchmark incrementally without destabilizing the live pipeline:

### Phase 1 — Multi-Subject Representation
- **Deliverables:** Add data contracts (`GroupSubjectRecord`, `GroupInteractionAnalysis`, etc.) to `src/types.ts`; fix `otherPlayerBoxes` to persist detected referees with `isReferee: true`; retain top `M <= 6` RTMO candidates through `evaluatePoseAndFraming`; add conditional 3rd-player ViTPose refinement trigger in `src/lib/vitposeRefinement.ts` / `src/lib/inferenceStack.ts`; compute per-subject jersey color (`measureJerseyColor`), exposure (`measurePlayerExposure`), face/eye visibility, and multi-subject sharpness in `MetricsWorkerPool` from the single decoded preview.
- **Verification:** Unit tests in `tests/poseAndInference.test.ts` and `tests/vitposeRefinement.test.ts` covering referee exclusion, blurry-foreground rejection, missing-vs-blurry `null` semantics, and single-decode multi-subject sharpness. Zero ranking behavior change.

### Phase 2 — Interaction Detection
- **Deliverables:** New pure module `src/lib/groupInteraction.ts` implementing body-scale normalization, all 12 geometric features, deterministic pair/triple selection, provisional team handling, and Priority-1 classifiers (`group_celebration`, `shared_portrait`, `incidental_group`, `unknown`), plus Priority-2 categories; extend SigLIP-2 prompts (`SIGLIP_PROMPT_VERSION = 3`) in `src/lib/inferenceStack.ts` behind a versioned contract; wire Stage-2 confirmed group upgrade post-VLM and on operator jersey edits.
- **Verification:** Deterministic unit fixtures for all 9 categories, scale invariance across `70 mm` vs `300 mm` synthetic crops, conflict damping, and uncertain-team abstention.

### Phase 3 — Local Evaluation Tooling & Calibration
- **Deliverables:** Implement `scripts/eval-group-interaction.mjs` supporting `--input`, `--annotations`, `--baseline`, `--compare-variants`, `--json`, and `--report` (reusing `scripts/eval-lib.mjs` and privacy-safe aggregate output).
- **Local laptop work:** Annotate dev + held-out games, run the 5-variant ablation matrix (V0–V4), compare weighted vs. harmonic vs. min-capped sharpness, benchmark full-frame vs. conditional group-crop SigLIP, and calibrate thresholds/weights on dev games only.

### Phase 4 — Shadow Ranking & Telemetry
- **Deliverables:** Compute `groupInteractionScore` and `shadowGroupBonus` during Layer 4 without altering `finalScore` or portfolio selection; surface shadow inspection data in Loupe and local replay logs to compare shadow promotions against actual photographer culling decisions across unseen games.
- **Promotion gate:** Only advance to Phase 5 after held-out unseen games demonstrate improved celebration/shared-portrait yield and burst preferred-frame agreement with zero regression in confirmed roster coverage or solo portrait quality.

### Phase 5 — Ranking, Burst Selection & Group-Aware Cropping
- **Deliverables:** Enable bounded `appliedRankingBonus` in `src/lib/portfolioRanker.ts` with all Section 8.4 guardrails; add group-composition slot-2 preservation in `src/lib/sdScanner.ts` / `burstSelection.ts` and `groupMoment` cue queue in `src/pipeline/recoveryPlanner.ts`; extend `src/lib/smartCrop.ts` with `group_portrait`, `group_celebration`, `two_player_interaction`, and `three_player_interaction` profiles; add Gallery filters, Loupe multi-subject overlays, and undoable operator group feedback in `src/lib/operatorEdits.ts` & `src/components/`.
- **Verification:** Extend `tests/rankerAndExport.test.ts`, `tests/smartCrop.test.ts`, `tests/operatorReview.test.ts`, and `scripts/eval-auto-crop.ts` with multi-player safety-hull, anti-amputation, and `4:5` eligibility invariants.

### Phase 6 — Personalized Learning Integration
- **Deliverables:** Bump `FEATURE_VERSION` to `"hockey-3"` in `src/learning/features.ts` with backward-compatible missingness masks for `"hockey-2"` libraries; wire group feedback intents into `src/learning/decisions.ts` and `src/learning/engine.ts`; run local cross-game evaluation verifying whether group preference features improve personalized ranking within `MAX_ADJUSTMENT = 8`.

---

## 16. Worked Examples & Difficult Counterexamples

*Note: All numerical values below are synthetic illustrations demonstrating how the specified rules behave, not empirical measurements from real photos.*

### 16.1 Worked Positive Examples

#### Example 1 — Three-Player Goal Celebration Trio (`group_celebration` + `player_connection`)
- **Scene:** Target team wears `"color"` (navy). Frame C of a 5-frame burst shows three navy teammates embracing after a goal (`#14`, `#9`, `#22`), all at similar scale (`boxH = 0.56, 0.54, 0.51`), two arms raised and one arm around a teammate's shoulder, all three faces turned `frontal`/`three_quarter` with visible eyes.
- **Subject selection:** All 3 pass candidate filters (`scaleConsistency = 0.91`, `maxPairDistNorm = 1.35`, `embraceScore = 0.86`, `raisedArmsRatio = 0.67`). Triple `(s0, s1, s2)` beats best pair by `+5.4` points → `subjects.length = 3`.
- **Two-stage team ID:** Layer 2 measures `"color"` on all 3 (`provisional`). Layer 3B VLM confirms `#14` and `#9` on target roster → upgraded to `confirmationState = "confirmed"`.
- **Multi-player sharpness:** `s0 = 83`, `s1 = 81`, `s2 = 79` → `weightedSharpness = 0.50(83) + 0.30(81) + 0.20(79) = 81.6`, `minSubjectSharpness = 79`, `sharpVisibleFaceCount = 3`.
- **Classification & score:** `primaryCategory = "group_celebration"` (`confidence = 0.88`), overlapping `"player_connection"` (`0.62`); `groupInteractionScore = 84.5`. After damping against existing celebration movement credit, `appliedRankingBonus = +3.6` pts.
- **Burst outcome:** Slot-2 group preservation keeps Frame C alongside sharper solo Frame A (`86`), drops redundant occluded Frame D (`2` faces) and exit Frame E as `burst_duplicate`. In Pass 3, Frame C wins the burst slot over Frame A (`altSharp 83 >= 86 - 4`, confirmed peak celebration).
- **Crop outcome:** `group_celebration` profile in `3:2` landscape protects all 3 helmets + raised gloves (`+18%` headroom above highest wrist), snaps bottom cleanly below skates, keeps visual centroid balanced at `0.50`.

#### Example 2 — Two-Player Stoppage Shared Portrait (`shared_portrait`)
- **Scene:** Two target-team skaters standing shoulder-to-shoulder smiling toward the camera during a faceoff delay (`boxH = 0.62, 0.60`), wearing helmets with cages; eyes clearly resolved (`eyeDetailScore = 84, 80`), `faceOrientation = "frontal"`, `headLevelDiffNorm = 0.14`, `shoulderDistNorm = 0.92`.
- **Multi-player sharpness:** Portrait-weighted head emphasis gives `s0 = 86`, `s1 = 82` → `weightedSharpness = 0.60(86) + 0.40(82) = 84.4`, `minSubjectSharpness = 82`, `sharpVisibleFaceCount = 2`.
- **Classification & score:** `primaryCategory = "shared_portrait"` (`0.85`), `groupInteractionScore = 82.0`. Because existing action/movement scores are low on a calm stoppage (`poseMovementScore ~ 25`), anti-double-counting damping is `0` → full bounded bonus (`+3.4` pts) helps this memorable shared portrait compete with routine skating shots.
- **Crop outcome:** `group_portrait` profile checks `groupHullPixelAspect = 0.82 < 0.90` on a `6000×4000` frame → `4:5` Instagram portrait (`>= 1080×1350`) cleanly preserves both helmets, smiles, chest crests, and outer shoulders with a waist snap avoiding elbow/wrist cuts.

#### Example 3 — Goalie & Attacking Forward Contesting a Shot (`goal_mouth_action` + `duel`)
- **Scene:** Target-team goalie (`"color"`, butterfly save, `poseArchetype = "goalie_save"`, `s0 = 80`) extending catching glove as an opposing white-jersey forward (`s1 = 74`) drives to the crease with stick extended.
- **Subject selection & role ordering:** Even if the forward's box is `8%` larger, Stage-1/Stage-2 target-team preference assigns the target goalie as `primary (s0)` and the opposing forward as `secondary (s1)`.
- **Classification:** `primaryCategory = "goal_mouth_action"` (`0.81`), overlapping `"duel"` (`0.68`).
- **Crop outcome:** `two_player_interaction` profile enforces landscape (`3:2`), expands goalie pad/glove hull (`+20%`) and forward's stick-reach side, keeping the crease, puck-release zone, and both players unclipped.

### 16.2 Difficult Counterexamples (Guardrail Verification)

#### Counterexample 1 — Blurry Foreground Opponent Photobombing a Teammate Celebration
- **Scene:** Two sharp target teammates hugging in mid-ice (`boxH = 0.38, 0.36`, focus `84, 82`), while a huge motion-blurred opposing skater crosses the bottom-left frame border (`boxH = 0.72`, `truncationSeverity = 0.60`, focus `22`).
- **Expected behavior:** Candidate filter excludes the soft border-truncated foreground passer-by (`focus < 30` + heavy truncation). Pair selection chooses the two sharp teammates (`s0, s1`) instead of the 3 largest boxes. The blurry foreground skater is excluded from `GroupSharpnessSummary`.

#### Counterexample 2 — Crowded Team Bench / Line Change
- **Scene:** Five target-team players standing shoulder-to-shoulder behind the bench boards with visible faces (`playerCount = 5`, high scale similarity, close horizontal spacing).
- **Expected behavior:** Negative SigLIP concept (`"a crowded hockey team bench waiting for a line change"`) + lack of mutual orientation / embrace / active play geometry classifies the frame as `incidental_group` (`groupInteractionScore = null`, `appliedRankingBonus = 0`). Wide-group crop guardrail (`>= 4` players spanning `> 65%` width) returns `applied: false`.

#### Counterexample 3 — Referee Standing Between Two Players
- **Scene:** A striped official standing directly between two skaters at a faceoff dot.
- **Expected behavior:** `hasRefereeStripes` removes the official from `subjects` and records the box in `otherPlayerBoxes` with `isReferee: true`. Remaining two skaters show static faceoff waiting posture + high negative SigLIP match (`"players waiting calmly for a faceoff drop"`, `"a striped hockey referee standing between players"`) → `incidental_group`, `appliedRankingBonus = 0`.

#### Counterexample 4 — Asymmetric Focus in a Shared Portrait
- **Scene:** Two teammates smiling near the camera (`shared_portrait`), but shallow `f/2.8` depth of field puts `primary` at `89` and `secondary` (half a step back) at `29` (noticeably blurry face).
- **Expected behavior:** `minSubjectSharpness = 29 < minSharpnessGate (44)`. The shared-portrait weak-link guardrail caps effective group sharpness (`<= 41`), dropping `groupInteractionScore` below the promotion floor (`< 55`) so `appliedRankingBonus = 0`. The photo is still evaluated normally as a single-subject portrait (no blur rejection of the sharp primary!), but does not receive a shared-portrait group bonus.

#### Counterexample 5 — Uncertain Team Identity
- **Scene:** Operator has not set `teamJersey`, no VLM jersey read ran on the frame, and two players in neutral/ambiguous lighting hug after a goal.
- **Expected behavior:** Stage 1 produces `confirmationState = "provisional"` (useful for shadow telemetry, burst preservation, and safe group cropping so the hug is not amputated), while Stage 2 withholds confirmed status → `appliedRankingBonus = 0`, preserving baseline individual ranking identically.

#### Counterexample 6 — Back-Focused Wide Scrum
- **Scene:** Four players entangled near the boards (`playerSharpness = 41, 39, 36`), while the arena dasher-board ads behind them are tack-sharp (`subjectFocusRatio = 0.65`, `playerFocusQuality = "back_focused"`).
- **Expected behavior:** Primary fails `backFocusGate = max(50, minSharpnessGate + 6)`. Existing blur gate caps `finalScore <= 24.9` and forces `appliedRankingBonus = 0`. Group interaction never rescues a back-focused shot.

---

## 17. Validated Facts vs. Experimental Hypotheses, Risks & Open Questions

### 17.1 Clear Boundary: Validated Repository Facts vs. Uncalibrated Hypotheses

| Category | Validated in Current Repository | Proposed Experimental Hypotheses (Calibrate Locally in Phase 3) |
|---|---|---|
| **Models & Runtime** | `Xenova/RTMO-l` multi-person output, GPU-only `vitpose-plus-base-ONNX` (`FRONT_FACE_VISIBILITY_FLOOR = 0.12`), `siglip2-base-patch16-256-ONNX` (`SIGLIP_PROMPT_VERSION = 2`), `Qwen3-VL-2B-Instruct-ONNX`, single-stage GPU residency. | Conditional 3rd-player ViTPose trigger thresholds; `SIGLIP_PROMPT_VERSION = 3` interaction prompt wording; full-frame vs. conditional group-crop SigLIP gain. |
| **Sharpness** | `evaluatePlayerSharpnessOnRgba`, shot-type head/torso weighting, `minSharpnessGate = 44`, `back_focused` gate `max(50, minSharpnessGate + 6)`. | `0.60/0.40` (2-player) and `0.50/0.30/0.20` (3-player) weights; harmonic mean vs. min-capped weighted mean; shared-portrait weak-link cap (`min + 12`). |
| **Selection & Scoring** | `selectPrimarySubject`, `hasRefereeStripes`, `measureJerseyColor`, `OPPONENT_JERSEY_PENALTY = 12`, `PASS3_BURST_MOMENT_SCORE_BAND = 3.0` / `MIN_GAIN = 6.0`. | Pair/triple selection weights; `+2.0` triple-over-pair margin; `groupInteractionScore` 30/25/15/15/10/5 weights & category profiles; `MAX_GROUP_RANKING_BONUS = 6.0` and `0.50×` double-count damping. |
| **Burst & Cropping** | `burstGapMs = 450`, `dHash <= 28`, `maxSurvivorsPerSubBurst = 2`, 10% action-cue reserve, `1080×1350` (`4:5`) & `1200×1600` floors, ISO zoom caps, `distinct-v1` solo-only scope. | Slot-2 group preservation thresholds (`primarySharp >= slot2 - 6`, `weightedSharp >= gate + 8`); redundancy IoU `0.70`; `groupHullPixelAspect < 0.90` for `4:5` 2-player crops. |
| **Learning** | `FEATURE_VERSION = "hockey-2"`, `MAX_ADJUSTMENT = 8`, `CullingDecision` & `HistoricalObservation` contracts. | `"hockey-3"` group feature predictive power on real photographer preferences. |

### 17.2 Performance Risks & Mitigations

| Risk | Mechanism | Mitigation |
|---|---|---|
| **WebGPU latency creep from 3rd-player ViTPose** | Running 3 crops on every multi-player frame adds ~50% ViTPose compute. | Keep `maxDetections = 2` default; trigger 3rd crop only on geometrically co-planar, close, in-focus 3rd candidates. Benchmark trigger rate locally. |
| **Extra SigLIP forward passes exhausting Layer 3A budget** | Cropping every multi-player photo would double SigLIP time. | Put interaction labels in the single full-frame pass first; only enable conditional group-crop pass if local ablation proves large F1 lift on a small gated subset (`< 20%` of SigLIP candidates). |
| **`MetricsWorkerPool` CPU saturation** | Measuring sharpness on 3 subjects could lag behind GPU pose on fast Apple Silicon. | Reuse the single decoded `768 px` RGBA buffer and early-skip tiny/excluded detections; benchmark overlap ratio on M-series hardware. |
| **IndexedDB / serialization bloat** | Persisting keypoints and metadata for 3 subjects across 14,000 photos. | Persist `groupInteraction` only when `subjects.length >= 2` (omit for solo frames); store compact 4-decimal normalized coordinates and omit transient pair/triple matrices. |
| **Double-counting & solo-portrait displacement** | Celebrations getting both `movementSubScore` boosts and `groupInteractionScore` bonus. | Explicit anti-double-counting discount (`-0.50 * alreadyCreditedBoost`), strict `<= 6.0` cap, and mandatory Phase 4 shadow audit before live activation. |

### 17.3 Unresolved Research Questions (To Answer Locally on Real Games)

1. **Sharpness aggregation:** Across real shared portraits and goal celebrations, does weighted average (`0.60/0.40`, `0.50/0.30/0.20`), harmonic mean, or minimum-capped weighted sharpness correlate best with photographer keeper decisions?
2. **Full-frame vs. group-crop SigLIP:** How much F1 gain does a conditional `1.15×` group union crop yield over full-frame SigLIP-2 v3 prompts on wide-angle arena frames vs. telephoto frames?
3. **Wire-cage expression recognition:** Without introducing a new model, how reliably can SigLIP-2 + `faceEyeScore` distinguish smiling/joyful shared portraits from neutral stoppage stares behind black wire cages?
4. **Provisional team accuracy on white/dark jerseys:** How often does `measureJerseyColor` misclassify a secondary player whose torso is partially occluded during an embrace, and should an embracing peer inherit a weak same-team prior when `measureJerseyColor` returns `null`?
5. **Goalie identification in groups:** When a teammate congratulates the goalie from behind (`away` orientation on skater, frontal mask on goalie), how reliably do `poseScores.goalieSave` and jersey color keep the goalie as `primary` before VLM runs?
6. **Optimal `4:5` portrait threshold for 2-player moments:** What exact `groupHullPixelAspect` and horizontal margin threshold maximizes photographer crop acceptance for 2-player hugs and shared portraits without feeling cramped?
7. **Burst slot budget:** Is keeping 2 survivors per sub-burst (`maxSurvivorsPerSubBurst = 2`) with group-aware slot-2 replacement sufficient to capture celebration peaks, or do rapid multi-phase goal celebrations (shot → save/goal → group hug within one continuous burst) require a conditional 3rd survivor slot?
8. **Photographer preference signal:** In historical retained albums and explicit culling logs, how strongly do multi-player interactions predict photographer keepers compared to solo action and solo portraits?
