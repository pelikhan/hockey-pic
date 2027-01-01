# Partial-Information Player Identification, Multi-Player Exclusion & Fast Jersey Scanning

Technical Specification for RinkRank (`pelikhan/hockey-pic`)

This is a historical proposal. Studio no longer identifies players automatically or ships player lists.

- **Companion specifications & design docs:**
  - [Pipeline & Evaluation Specification](pipeline-and-eval.md) — 5-layer WebGPU pipeline, worker topology, and evaluation ladder.
  - [Multi-Player Interaction Specification](group-interaction.md) — multi-subject pose retention (`candidatePoses`, `groupInteraction`) and per-subject sharpness.
  - [Pose Detection Model Upgrade Specification](pose-model-upgrade.md) — `Xenova/RTMO-l` + `onnx-community/vitpose-plus-base-ONNX` contracts.

---

## 1. Motivation & Problem Statement

In youth and amateur ice hockey photography, a player's full jersey number is cleanly legible in only a minority of sharp action photographs:

1. **No front chest numbers:** Hockey jerseys carry a team crest on the chest; forward-facing hero shots only show small sleeve numbers, helmet decals, captaincy letters (`C`/`A`), or nothing at all.
2. **Partial occlusion:** Sticks, gloves, opposing shoulders, boards, and jersey folds routinely hide one digit of a two-digit number (`8_`, `_6`) or cover the lower back number while leaving the upper shoulder **nameplate** visible (and vice versa; in girls' hockey, ponytails also frequently bisect the center of the nameplate, e.g., `CA___HAN`).
3. **Multi-player frames & bursts:** Existing burst propagation (`src/pipeline/identityPropagation.ts`) only propagates when sibling reads unanimously agree on a single skater (`uniqueNumbers.length === 1`), abandoning propagation whenever two or more target teammates share a burst. Meanwhile, seeing `#86` and `#88` clearly on other players in the same frame directly **excludes** them as candidates for an adjacent teammate with an occluded `8_` read.
4. **Heavyweight jersey reading:** Running `Qwen3-VL-2B-Instruct-ONNX` (~1.5–2 GB, ~1–3s/crop) restricts jersey scanning to a small finalist/recovery budget (`maxVlmCandidates = 450`) and discards partial digits (`cleanJerseyNumber` coerces incomplete reads to `null`).

This specification defines a privacy-safe (strictly **non-face**) multi-cue player identification framework that combines:
- **Structured partial observations** (occluded digits, back nameplates with gapped/confusion-aware matching, captain letters, skater/goalie role) narrowed against the team roster;
- **Multi-player combinatorial inference** (`AllDifferent` mutual exclusion, Hall's Marriage / arc consistency, exact bipartite posterior marginalization, position-cap priors, and game-learned shift co-occurrence);
- **Multi-player burst tracklets** (camera-pan-compensated box linking and cross-frame partial-evidence intersection); and
- **Fast keypoint-guided multi-ROI & roster-constrained CTC/slot decoding** designed for 5M–24M ONNX Scene Text Recognition models (`SVTRv2-T`, `PP-OCRv5/v6`, `PARSeq-Tiny`) in WebGPU/WASM.

---

## 2. Existing Architecture & Integration Points

| Subsystem | Files | Current State | Extension |
|---|---|---|---|
| **Shared Types & Roster** | `src/types.ts`, `src/lib/roster.ts` | `RosterPlayer` has `team, jerseyNumber, playerName, position`; `MatchedPlayer.source` covers `manual \| vlm \| burst_propagation \| goalie_backfill \| pose_inference`. | Add optional `nameplate`, `captaincy` on `RosterPlayer`; add `PartialIdentityObservation`, `JerseyScanRoi`, and `"partial_deduction"` match source. |
| **VLM Prompt & Parser** | `src/lib/vlmPrompt.ts` | `cleanJerseyNumber` discards `?`, `*`, `14 or 19`, and `numberComplete: false` to `null`. | Keep `detectedPlayers` 100% backward-compatible; emit structured `partialObservations` (partial digits, occlusion side, digit count hint, nameplate letters, captaincy letter) on `Layer3SemanticAnalysis`. |
| **Keypoint Geometry & Fast OCR** | `src/lib/teamJersey.ts`, `src/lib/jerseyRoi.ts` | `locateTorso` computes shoulder-to-hip torso axis from COCO-17 keypoints. | Add `extractJerseyScanRois` (back number, shoulder yoke nameplate, left/right upper sleeves, helmet decal), bilinear upright crop warping, and roster-constrained CTC / 2-slot digit scorers. |
| **Combinatorial & Tracklet Engine** | `src/lib/partialIdentity.ts` | None. | Implement partial-digit narrowing, gapped/soft-confusion nameplate matching, AC-3 + exact `AllDifferent` marginal bipartite solver, shift co-occurrence learner, and pan-compensated burst tracklets. |
| **Cross-Frame Propagation** | `src/pipeline/identityPropagation.ts` | Unanimous single-player burst propagation + ±15m goalie backfill. | Upgrade to 3-pass inference: (1) same-frame partial + `AllDifferent` deduction, (2) multi-player burst tracklet partial fusion + per-burst `AllDifferent`, (3) shift co-occurrence tie-break + goalie backfill. |
| **Non-Face Pose Corpus** | `src/lib/poseIdentity.ts` | Learns stature/limb ratios and shooting handedness (`L`/`R`); provides `poseConsistencyCompatible` veto. | Reused as handedness veto in tracklet linking and optional unary compatibility cue. |

---

## 3. Structured Partial Observations & Roster Narrowing

### 3.1 Partial Digit Representation

When a jersey number is partially occluded, folded, or truncated, the observation records:
- `partialDigits`: pattern string using `_` or `?` for missing digits (e.g. `"8_"`, `"_6"`, `"1?"`) or explicit alternatives (`"14 or 19"`).
- `occludedSide`: `"left" | "right" | "both" | "none" | "unknown"`.
- `digitCountHint`: `1 | 2 | null` (inferred from whether a single visible digit is centered on the back/sleeve vs. offset with an occluder covering the adjacent slot).
- `location`: `"back" | "left_sleeve" | "right_sleeve" | "helmet" | "pants" | "chest" | "unknown"`.
- `isGoalie`: splits the target roster immediately into goalie vs. skater subsets.

**Narrowing behavior on a typical 18-player roster (16 skaters + 2 goalies):**
- Skater + `3_` → uniquely `#34` (`#35` is excluded as a goalie).
- Skater + `7_` → uniquely `#77`.
- Skater + `_3` → uniquely `#13` (`#23` is a goalie).
- Skater + `8_` with `digitCountHint = 2` → `{#86, #87, #88}` (excludes 1-digit `#8`).
- Skater + `_6` → `{#16 (C), #86 (D)}`.

When an observation carries explicit digit uncertainty (e.g., single vertical stroke confusion or low confidence), soft visual digit confusion weights (e.g., `1↔7`, `3↔8`, `6↔8↔0`, `4↔9`) prevent brittle hard rejections while strongly favoring exact matches.

### 3.2 Back Nameplate Scanning & Gapped Alignment

The back nameplate occupies the upper shoulder yoke (`along ∈ [0.00, 0.24]` along the shoulder-to-hip axis) and is frequently visible when the lower back number is blocked.

1. **Roster Nameplate Resolution:**
   - Uses explicit `RosterPlayer.nameplate` when provided in CSV (exact uppercase jersey lettering, stripping punctuation).
   - Otherwise extracts the uppercase surname from `playerName` when length ≥ 2 (e.g., `"Keira Desjardins"` → `"DESJARDINS"`).
   - When rosters use privacy-abbreviated last initials, marks `isInitialOnly = true` and uses first-letter prefix matching only (never penalizing unseen trailing letters).
2. **Soft Confusion + Ponytail-Gap Dynamic Programming:**
   - Uppercase athletic block fonts produce predictable blur confusions (`O/D/Q/0`, `I/L/T/1`, `M/W/N`, `B/R/P/8`, `E/F`, `C/G`, `S/5`, `U/V`).
   - Long hair / ponytails often cover the **center** of the nameplate (`CA___HAN`, `DES___INS`).
   - `scoreNameplateCandidates` runs a bounded semi-global DP aligning observed fragments (`_`, `?`, `*`, `...` denote arbitrary occluded gaps) against each roster nameplate, supporting:
     - exact / fuzzy full matches,
     - left- or right-clipped prefixes/suffixes,
     - single interior ponytail occlusion gaps, and
     - coarse `nameplateEstimatedLength` Gaussian likelihood when zero characters are legible.

### 3.3 Captaincy (`C` / `A`) & Role Filters

When `RosterPlayer.captaincy` is configured (`"C"` or `"A"`), observing a front-chest captaincy letter immediately restricts the candidate set to the 1–3 eligible players—resolving forward-facing shots with no visible digits.

---

## 4. Multi-Player Mutual Exclusion & Combinatorial Solver

Whenever $k \ge 2$ target-team players appear in the same frame (or simultaneously in the same continuous burst), their roster identities must be **pairwise distinct** (`AllDifferent(X_1, ..., X_k)`).

### 4.1 Hard Constraint Propagation (AC-3 / Hall's Marriage)
Before scoring, prune candidate domains:
1. Any confirmed player (`vlm` with high confidence or `manual` assignment) removes that roster number from every other slot's domain in the same frame/burst.
2. **Naked pairs / Hall sets:** If two unresolved slots share the exact same 2-element domain `{16, 17}`, remove `16` and `17` from all other slots in the frame (e.g., forcing a third slot with domain `{16, 17, 19}` directly to `#19`).

### 4.2 Exact Injective Posterior Marginalization
Because hockey allows at most $k \le 6$ target players on the ice simultaneously and $|\mathcal{R}| \approx 16\text{--}20$, exact enumeration (with branch-and-bound pruning on top candidates per slot) runs in **< 1 ms in JavaScript**:

$$P(\pi \mid E) \propto \exp\left(\sum_{i=1}^{k} \log \phi_i(\pi_i) + \lambda_{\text{pos}} \Psi_{\text{pos}}(\pi) + \lambda_{\text{shift}} \sum_{i < j} \Psi_{\text{shift}}(\pi_i, \pi_j)\right)$$

where $\pi$ ranges over all injective mappings $\{1..k\} \hookrightarrow \mathcal{R}$:
- $\phi_i(r)$: combined unary likelihood for slot $i$ (partial digits + nameplate + captaincy + role + handedness/pose compatibility).
- $\Psi_{\text{pos}}(\pi)$: soft hockey lineup prior penalizing > 2 defensemen or > 1 goalie on the ice simultaneously.
- $\Psi_{\text{shift}}(r_a, r_b)$: soft log-affinity learned from confirmed frame/shift co-occurrences within ±15 s across the game (automatically discovering forward lines and defense pairings).

From the normalized joint distribution over valid injective assignments, we compute the exact marginal posterior for each slot:

$$P(X_i = r \mid E) = \sum_{\pi : \pi_i = r} P(\pi \mid E)$$

**Conservative Auto-Assignment Guardrails:**
- Assign slot $i \to r^*$ only when:
  1. $P(X_i = r^* \mid E) \ge \tau_{\text{post}}$ (default `0.86`),
  2. Margin over runner-up $P(X_i = r^*) - P(X_i = r_2) \ge \tau_{\text{gap}}$ (default `0.25`), and
  3. Slot $i$ has at least one direct visual cue (partial digit, nameplate, captain letter, tracklet anchor, or hard elimination down to a singleton domain).
- Never overwrite `manual` overrides or confirmed direct `vlm` reads.
- Tag deduced entries with `source: "partial_deduction"` (or `"burst_propagation"` when transferred across burst frames). Because `isConfirmedMatch` requires direct `vlm` or `manual` provenance, deduced players populate player filtering and review suggestions without falsely claiming verified roster coverage until reviewed.

---

## 5. Multi-Player Burst Tracklets & Cross-Frame Partial Fusion

Canon bursts capture consecutive frames about 100 ms apart in continuous drive and up to 800 ms apart between half-press taps. Instead of collapsing an entire burst to one unanimous jersey number:

1. **Box Collection:** Extract all non-referee target-compatible player boxes per frame from `primarySubjectBox`, `candidatePoses`, `groupInteraction.subjects`, and `otherPlayerBoxes`.
2. **Camera-Pan Compensation:** Between consecutive burst frames $t \to t+1$, estimate global camera pan $(\Delta x, \Delta y)$ as the median displacement of matched high-confidence box pairs (falling back to `(0, 0)` on single-box frames).
3. **Optimal Box-to-Box Linking:** Match pan-compensated boxes from frame $t$ to $t+1$ via exact minimum-cost bipartite matching (Hungarian / recursive exact assignment for small $k \le 8$) using:
   - Compensated IoU and normalized centroid distance,
   - Scale continuity ($\max(h_a, h_b) / \min(h_a, h_b) \le 1.65$),
   - Non-face pose handedness veto (`poseConsistencyCompatible`).
   - Reject geometry-only matches when either endpoint has another feasible candidate within 0.15 association-cost units; begin a new tracklet rather than propagate identity through an ambiguous crossing.
4. **Tracklet Evidence Intersection:**
   - Combine all confirmed reads and partial observations belonging to tracklet $T_m$.
   - Example: Frame 0 observes `8_` on $T_m$ (`{8, 86, 87, 88}`); Frame 3 observes `_7` on $T_m$ (`{17, 77, 87}`). Log-likelihood summation over $T_m$ intersects them cleanly to `#87` — even when another skater `#16` is tracked concurrently on $T_n$ in the same burst!
5. **Per-Burst `AllDifferent`:** Tracklets overlapping in time within the same burst obey `AllDifferent(T_1, ..., T_m)`, so confirming `#16` on $T_n$ excludes `#16` from $T_m$ across the whole burst.
6. **Occlusion-Aware Anchor Selection:** `selectBurstIdentityAnchorCandidates` ranks unanalyzed sibling frames by turned orientation, **minimum neighbor-box IoU overlap** (preferring unoccluded players), and technical quality.

---

## 6. Fast In-Browser Digit & Nameplate Scanning (ONNX / WebGPU)

To scan jerseys 100×–500× faster than `Qwen3-VL-2B` within `hockey-pic`'s browser-only WebGPU/WASM environment (no COOP/COEP threads), we standardize on lightweight single-pass **Scene Text Recognition (STR)** models (`SVTRv2-T` ~5.1M, `PP-OCRv5/v6` `SVTR_LCNet` ~5M, or `PARSeq-Tiny` ~6M):

### 6.1 Keypoint-Guided Multi-ROI Extraction (`src/lib/jerseyRoi.ts`)
From COCO-17 keypoints (`primaryKeypoints` or `candidatePoses[i].keypoints`):
- **`back_number`**: Centered on the torso (`along 0.22..0.78`), aligned to the shoulder→hip vector (`angleRad`).
- **`nameplate`**: Upper shoulder yoke strip (`along -0.04..0.24`), aligned perpendicular to the torso axis.
- **`left_sleeve` & `right_sleeve`**: Oriented along shoulder→elbow vectors (`along 0.08..0.78`) to capture sleeve numbers on 3/4 and forward-facing shots.
- **`helmet`**: Forehead/back helmet decal box anchored above the shoulder midpoint and head landmarks.

`warpRectifiedCropRgba` bilinearly warps any ROI upright into a fixed static-shape tensor (e.g., `32×128` for STR or `48×192` for nameplates) so leaning skaters (30–45° edge lean) present upright characters to the ONNX model.

### 6.2 Roster-Constrained CTC & Slot Decoding (`src/lib/jerseyRoi.ts`)
- **`scoreRosterCtcLogits`**: Runs exact CTC forward dynamic programming over a `[T × |Σ|]` probability matrix restricted strictly to:
  - the team's valid roster strings (`"1"`, `"4"`, ..., `"88"` for number ROIs; uppercase surnames for nameplate ROIs), plus
  - 1-digit partial templates (`d_` / `_d`) and empty `BLANK`.
  - Runs in < 0.2 ms in pure JS and eliminates out-of-roster hallucinations.
- **`scoreRosterDigitSlots`**: Scores 2-position digit probability vectors (`[2 × 11]`, `0–9 + blank`, matching `PARSeq` and CVPRW 2025 digit-compositional `ViT-S` heads) directly onto roster numbers and partial patterns, outputting calibrated per-player likelihoods and partial-occlusion flags.

### 6.3 Staged Model Architecture (No New Required Download)
- The pure-TS ROI extractor, affine warper, CTC/slot roster decoders, and combinatorial/tracklet solver ship immediately with zero new npm dependencies or forced model downloads.
- Existing `Qwen3-VL-2B` prompts immediately leverage the new partial-digit, nameplate, and captaincy JSON fields.
- A future optional ONNX STR model (`SVTRv2-T` / `PP-OCRv5_rec` / `PARSeq-Tiny`) plugs directly into `extractJerseyScanRois` → `warpRectifiedCropRgba` → `scoreRosterCtcLogits` / `scoreRosterDigitSlots` → `solveAllDifferentAssignment`.

---

## 7. Non-Face Privacy & Validation Criteria

- **Strict non-face policy:** No facial embeddings, facial landmarks beyond existing COCO-17 head-pose geometry, or biometric recognition are used anywhere in this pipeline.
- **Verification checklist:**
  1. Partial digits (`3_`, `_3`, `8_` + 2-digit, `14 or 19`) narrow accurately against `14UAA` roster with skater/goalie role separation.
  2. Back nameplates resolve full surnames, prefixes/suffixes, ponytail center gaps (`CA___HAN`, `DES___INS`), blurred letter confusions (`R055I` → `ROSSI`), ink-width length hints, and 1-letter privacy initials (`Marin W`).
  3. Multi-player `AllDifferent` resolves direct exclusions (`#86` & `#88` + `8_` → `#87`) and Hall naked pairs (`{16, 17}`, `{16, 17}`, `{16, 17, 19}` → `#19`), and respects position-cap & shift co-occurrence priors.
  4. Multi-player burst tracklets link pan-shifted boxes, intersect cross-frame partial digits (`8_` + `_7` → `#87`), and resolve multi-skater bursts without regressing existing single-skater propagation.
  5. Keypoint ROI extraction, upright bilinear warp, and CTC/slot roster decoders produce exact scores on synthetic logit matrices.
  6. All existing `vlmPrompt`, `poseIdentity`, `roster`, `portfolioRanker`, and pipeline tests pass unchanged.
