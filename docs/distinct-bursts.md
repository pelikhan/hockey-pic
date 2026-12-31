# Distinct: keep the sharpest frame and a different moment

Implementation proposal for Hockey Pic Studio at `24a7be9` · 31 December 2026 · [Ranking plan](hockey-ranking-plan.md) · [Hockey photography research](hockey-photo-ranking.md)

**Decision:** Keep the current burst boundaries and sharpest eligible frame. At the default two-frame limit, replace the runner-up only when it repeats the leader and another frame shows a different pose at comparable quality. If the evidence is weak, keep the current result. Test this locally before changing the live pipeline.

For example, two consecutive frames may show the same wind-up at focus 94 and 93. A later frame at 89 may show the arms fully extended. Give the action model a chance to compare the wind-up with the extension. Do **not** conclude that there was a shot, that the puck was released, or that both photos belong in the album.

This is a specification, not a benchmark. No hockey accuracy or runtime gain has been measured. The first implementation requires no new model, image reads, uploads, or changes to game-wide scores.

## What the paper establishes

Wang, Vesdapunt, Sinha and Zhang, [*Real-time Burst Photo Selection Using a Light-Head Adversarial Network*](https://arxiv.org/abs/1803.07212) ([full text](https://arxiv.org/html/1803.07212v1), [journal publication](https://www.microsoft.com/en-us/research/publication/real-time-burst-photo-selection-using-a-light-head-adversarial-network/)), solve **one choice within a known burst**. They neither discover burst boundaries nor train a function to tell whether two good photos are redundant.

| Evidence from the paper | Consequence for Distinct |
|---|---|
| [Sections 3.1–3.2](https://arxiv.org/html/1803.07212v1#S3.SS1): 14,769 mobile bursts, split into 8,627 train, 1,000 validation and 5,142 test bursts. Five raters per pair, 838,038 pairs. About 35% were tied after aggregation. | Ask which frame is better **and separately** whether both are worth showing. A tie can mean two interchangeable glides or two equally valuable moments. A relative winner can still be unusable. |
| [Section 3.3, Eq. 2](https://arxiv.org/html/1803.07212v1#S3.SS3): order the pair by preference, penalize a score gap below 1 for a marginal win or 2 for a clear win; penalize absolute score separation on ties. | Preference strength matters. A small difference should not force a replacement. These margins are in learned score units, not Hockey Pic focus points. |
| [Section 4](https://arxiv.org/html/1803.07212v1#S4): an intermediate 1-by-1 projection preserves several latent attributes before linear aggregation. The generator perturbs the weaker frame's **features** with a sparse residual; the ranker learns from real and synthetic comparisons. Only the ranker runs at inference. | Score each frame once, then compare cheap descriptors. No pairwise image inference, generated photos or GAN at runtime. The illustrated eye, pose and sharpness associations are not named, supervised outputs or weights we can copy. |
| [Section 5.1](https://arxiv.org/html/1803.07212v1#S5.SS1): pair accuracy excludes ties. A burst is a Top-3 hit if at most two frames strictly beat the **one machine pick** in human comparisons. | This is not recall of a human winner in three machine picks. It also says nothing about whether the second machine pick repeats the first. Measure both directions and redundancy separately. |

### What the ablations justify

Reported percentages from [Table 1](https://arxiv.org/html/1803.07212v1#S5.T1). The first four rows hold the trimmed SqueezeNet backbone fixed. `+G` means adversarial training, not an extra inference pass.

| Backbone / head | MB | Top-1 | Top-3 | Non-tied pair accuracy |
|---|---:|---:|---:|---:|
| SqNet-4 / A, reduce channels first | 0.46 | 60.9 | 83.72 | 72.2 |
| SqNet-4 / B, pool first | 0.46 | 60.8 | 83.1 | 73.6 |
| SqNet-4 / C, 5 attributes | 0.47 | 62.3 | 85.1 | 74.5 |
| SqNet-4 / C+G, 5 attributes | 0.47 | 64.1 | 86.2 | 75.9 |
| Full SqNet / C+G, 20 attributes | 2.8 | 65.9 | 87.0 | 77.2 |

The intermediate head alone gained 1.4 percentage points over A; training with the generator added 1.8 more. The larger model gained another 1.8 over the chosen mobile model. This motivates testing the information in our existing attributes before funding another inference stage. It does **not** validate a handcrafted score, prove five attributes are optimal, or show that this model generalizes to cages, pans and small players on ice.

**Limits on transfer.** Section 3.2 reports 246,715 images and an average of 11 per burst; the totals imply about 16.7. No reconciliation is given. Use the actual local length distribution. The random burst split does not establish generalization to unseen games or photographers. [Section 5.5](https://arxiv.org/html/1803.07212v1#S5.SS5) reports 13 ms on iPhone 7 and about 26 ms on Pixel, plus an informal five-person comparison with native cameras. These are not browser timings or evidence of multi-frame coverage. The proposal assumes neither pretrained weights nor access to that dataset.

**Why a separate diversity rule?** [Chang et al.](https://gfx.cs.princeton.edu/pubs/Chang_2016_ATF/) also study relative preference within a series. [Pixel Top Shot](https://research.google/blog/top-shot-on-pixel-3/) instead preserves the shutter frame and offers up to two high-resolution alternatives; imported stills lack its gyro and live camera state. [Maximal Marginal Relevance](https://doi.org/10.1145/290941.291025) separates utility from similarity to items already chosen. [Gong et al.](https://papers.nips.cc/paper_files/paper/2014/hash/5d3b9e06117de70a7e5076cc3ed89e18-Abstract.html) learn diverse sequential subsets from human video summaries. Borrow the separation of quality and novelty, not their parameters. With one free slot and no labeled hockey summaries, a guarded swap is easier to audit than a learned subset model.

## Where frames are lost today

| Boundary | Current behavior and constraint |
|---|---|
| Before Distinct | [Pose planning](../src/pipeline/recoveryPlanner.ts) prioritizes favorites, then 75% technical quality and 25% motion, **without** burst allocation. The [limit](../src/lib/timeForecast.ts) is 1,350 on a large game by default. [The controller](../src/pipeline/pipelineController.ts) rechecks cached poses, applies the current gate and syncs edits. Distinct runs on roughly 10-second capture-time windows as focus checks finish, carrying the trailing burst forward. Unposed exposures still link adjacent frames but cannot be recovered by Distinct. |
| `grouping_bursts` | [Production `assignBursts`](../src/lib/sdScanner.ts) orders **all** records by EXIF time or file time, then numeric path/name. Consecutive gaps up to 450 ms stay together unless both 16-character hashes exist and their Hamming distance exceeds 28. Missing hashes leave time alone. Adjacent links can chain across a long play; a fast pan can split one. [Runtime defaults](../src/types.ts) govern, not the separate 16-frame `assignBurstGroupIds` helper in [gameSessions](../src/pipeline/gameSessions.ts). |
| Local survival | Preview + Layer 2 + not rejected + not blurry qualify. Sort by [measured player sharpness](../src/lib/photoAnalysis.ts), then player presence, technical quality and capture order. First is `isBurstLeader`; after the first `maxSurvivorsPerSubBurst` (default 2), mark non-favorites `burst_duplicate`. A qualifying favorite can occupy a slot; a favorite outside the limit is still protected. Player presence is only a tie-break here, not a gate. |
| Actual action admission | The controller sends picks and non-duplicate posed frames to `selectLayer3VlmCandidates` for **SigLIP**. It filters again, including zero-player autos, then prioritizes pins, faces, framing, movement, technical quality and team preference under the global cap (default 450). A local survivor is not guaranteed a slot. A cached score is not proof of admission. |
| Final selection | [The portfolio ranker](../src/lib/portfolioRanker.ts) scores all records. `burst_duplicate` is **not** an album veto. Quotas can use siblings; discretionary fill initially allows `maxPerBurst` (default 1) and can relax it. Qwen finalists and recovery share a separate read budget using the same limit setting. Reads can overwrite `stageStatus`; [the funnel](../src/components/filterFunnel.ts) treats selected photos as having passed every stage. |

**Scope:** change only local survival. Do not split `burstId` to manufacture diversity: that would also change Loupe comparisons, identity propagation, learning groups, exports and album limits. Log false splits, mixed plays, empty-player slots and pre-pose misses separately. If one of those dominates, fix that boundary in a separate experiment rather than loosening this selector.

## Proposed policy: `distinct-v1`

### 1. Preserve the control

Extract the existing eligible-index ordering and marking into a pure decision step in the compute worker. Keep `assignBursts` responsible for sorting, group metadata, clearing stale duplicate statuses and applying the result to copies. Call the new helper with one chronological group, its **control-ordered eligible indices** and the effective limit. No second blur formula or second grouping implementation.

For the first trial operate only when the effective limit is **2**, there are at least three eligible frames and the group has no favorites or manual player assignments. Otherwise return the control result exactly, including for limit 1, larger custom limits, an all-blurry group with a favorite, and an empty group. Exclusions never compete. Do not touch `burstIndex`, `burstSize`, the leader, or the number of slots. Report the fraction of bursts this leaves actionable.

### 2. Measure quality once per candidate

All constants below are **starting hypotheses**, not paper results. Freeze them for a replay. Use only the current oriented preview's Layer 1/2 measurements, never Layer 3, `finalScore`, historical identities, personalization, or a previous selection.

| 0–100 attribute | Source | Trial weight |
|---|---|---:|
| Focus | `measuredPlayerSharpness` (framed player, then pose) | 0.50 |
| Movement | `poseMovementScore`, already blends aesthetic and kinematic cues | 0.20 |
| Framing | `framingScore` | 0.15 |
| Face | `faceEyeScore`; no additional frontal or eye bonus | 0.10 |
| Light | `effectiveExposureScore`, including its frame-only fallback | 0.05 |

`Q` is the weighted sum above, used **only within this group**. Use full precision for comparisons. Missing, non-finite or out-of-range score inputs make a frame unscorable for a swap, not blurry or worth zero. Require `playerSharpnessChecked`, a real pose (no `fallbackReason`), positive player count, valid primary box and non-`no_subject` framing. Unknown focus on the leader or runner-up means no swap.

Compare defects individually. Do not introduce `awkward_crop` or `back_focused` if the runner-up lacks that defect. If both obstruction ratios are known, block a move from at most 15% to above 15%. If only one is known, abstain; if neither is known, omit that check for both.

### 3. Decide whether the pose actually changed

Compare each contender **directly to the leader**, not just to its neighbor. A sequence of small changes can add up to a very different endpoint. Conversely, a camera pan can move the whole player without changing the pose.

1. **Comparability.** Require the same `isMainPlayerOpponentByJersey` tier, no conflicting known torso colors, and one detected player per frame for this first trial. Require [box IoU](../src/lib/poseScoring.ts) of at least 0.25 and a larger-to-smaller torso length ratio at most 1.5. A multi-player crossing, missing geometry or failed check means `unknown`, not `different`. These checks limit subject switches; they do not verify identity. Never propagate a jersey from this comparison.
2. **Player-relative coordinates.** Convert normalized COCO keypoints to pixels using `layer1.width` and `height`. Require both shoulders and hips with confidence at least 0.35. Use [`locateTorso`](../src/lib/teamJersey.ts) for shoulder/hip midpoints and length; abstain if it fails. Subtract the midpoint of the torso and divide by its length. Do not rotate away lean. Reject invalid coordinates and dimensions.
3. **Pose distance `D`.** Compare matching left/right elbows, wrists, knees and ankles visible at confidence at least 0.35 in both frames. Require at least four shared joints. Take the **second largest** Euclidean displacement in torso lengths so one bad wrist cannot decide. Keep joint coverage in the trace. Do not substitute zero for an occluded joint.
4. **Classify conservatively.** `repeat` requires `D <= 0.12`, identical known face orientation, `eyesVisible` and framing type, and absolute differences of at most 8 points each in face and movement. `different` requires `D >= 0.35`. Everything between, including failed comparisons, is `unknown`. Hash distance, elapsed time, a pose class flip or a change in expression alone cannot certify a new phase. A visible expression change can protect the runner-up from suppression.

This first version intentionally misses some saves in traffic, subtle stick flex and stationary reactions. Track them as missed opportunities; do not infer puck contact, heroics or player identity from joint motion. If arm-only changes are missed, inspect shared-joint coverage before lowering a distance threshold.

### 4. Spend the second slot

```text
A, B = first two eligible frames in control order
if group is outside trial scope or A/B lack quality evidence: keep control
if compare(A, B) != repeat: keep control

for C in remaining eligible frames:
    require usable quality and no new defect versus B
    require focus(C) >= focus(B) - 6 and Q(C) >= Q(B) - 3
    require no conflicting known jersey colors between B and C
    require compare(A, C) == different
    nominate C

if no nominee: keep control
otherwise choose highest Q, breaking ties by earlier control rank
keep A and winner; mark B instead of winner as burst_duplicate
```

The margins compare against the **displaced frame**, not a game average. Distance is a threshold, not a reward for extreme motion. Use the existing control order for exact ties, including its capture-order tie-break. A repeated pair with no safe replacement stays intact; this trial tests better use of two slots, not savings from returning fewer. One descriptor per eligible frame and one comparison to a fixed leader per alternative add linear work after sorting, with no pair matrix.

### Worked acceptance fixture

Synthetic inputs, capture order A–D, same eligible subject and team, valid geometry, identical crop category, eyes and orientation, no defects. `D` is measured from A.

| Frame | Focus | Movement | Framing | Face | Light | Q | D | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A: wind-up | 94 | 50 | 80 | 60 | 80 | 79.0 | — | Protected leader |
| B: next wind-up | 93 | 51 | 80 | 60 | 80 | 78.7 | 0.06 | Control runner-up; repeats A |
| C: extension | 89 | 84 | 78 | 48 | 80 | 81.8 | 0.48 | Replaces B; clears 87 focus and 75.7 quality |
| D: follow-through | 82 | 95 | 80 | 55 | 80 | 81.5 | 0.61 | Fails the focus margin despite high movement |

Expected local survivors: **A+B → A+C**. B remains inspectable. If C has no trustworthy pose, B shows newly visible eyes, or the operator favorites B, retain the control. If the global queue admits only A, record **no change in action admission**, not a recovered play.

## Integration and failure behavior

| Implementation point | Contract |
|---|---|
| [Scanner](../src/lib/sdScanner.ts) and proposed `src/lib/burstSelection.ts` | Pure result: `leaderIndex` or null, kept eligible indices, optional swap `{outIndex, inIndex}`, and a reason (`outside_scope`, `insufficient_evidence`, `not_repeat`, `no_safe_alternative`, `different_pose`). Keep control membership and pins separate. Only apply the final decision once. No writes to source records or cache in replay. |
| [Types](../src/types.ts), [client](../src/lib/computeWorkerClient.ts), [worker](../src/workers/computeWorker.ts), [controller](../src/pipeline/pipelineController.ts) | Start with a replay-only helper. For rollout thread an internal `control` / `shadow` / `distinct-v1` policy through `assign_bursts`, defaulting absent values to control. Shadow returns control photos; compare both plans in memory before dispatch, never run two live model passes. Preserve progress, cancellation and one resident model. |
| [Action planner](../src/pipeline/recoveryPlanner.ts) | Do not boost the new candidate globally. Run the normal pre-SigLIP selector on each isolated snapshot for comparison. Log planned IDs, cached hits, actual attempts, fallbacks and successful scores separately. Leave the shared Qwen selector, anchor and recovery logic unchanged. Record displaced IDs across **all** bursts at the global cap. |
| Checkpoints, reset and operator edits | Derive decisions anew after each window's focus checks on every Run, including cached poses outside the current pose budget. Do not persist a decision as image evidence. Use existing status restoration and [reset](../src/lib/photoAnalysis.ts). Sync edits before grouping and recheck before dispatch; if edits changed eligibility during worker execution, recompute the affected decision before planning. Never overwrite a late pick, rejection or assignment. Slider-only ranking does not run Distinct or inference. |
| Review and export | No new review filter, star, rejection, learning label or XMP field. Keep [Loupe](../src/components/photoPresentation.ts) alternatives and the current frame accessible under existing rules. A later selected sibling may still appear as kept in the funnel. For diagnosis use the frozen stage trace, not the final UI counts. |

For local replay key the trace by game, policy version, configuration and local photo ID. Record control/proposed rank, focus, `Q`, `D`, shared-joint count, reason, displaced ID and actual stage membership. Retain only local evaluation data, never raw pixels, paths, player names or jersey numbers in reports. Unknown evidence is a normal abstention; surface malformed data and worker failures separately, never as a successful comparison.

## Validation and rollout

**Collect labels before showing scores.** Follow the [complete-burst pilot](hockey-ranking-plan.md): 12 sequences to debug, then roughly 200 complete bursts across at least six games, plus naturally distributed whole games. Include single and multi-player sequences, camera pans, profiles, officials, identical poses, low light and no-keeper bursts. Label play boundaries independently of `burstId`. Within each play mark keeper-worthy moments, acceptable frame IDs per moment, the best set (ties allowed), and no-keeper/unknown. Independently ask whether the two alternatives add different value. Randomize presentation, double-review a subset and report disagreement. Split by game before tuning; never split siblings or edited copies.

**Replay in order.** Freeze inputs, gate, settings, operator state and model versions. Compare the existing top two, a simple spacing baseline (same guards, choose the farthest comparable capture index from A within both quality margins without requiring `different`), and `distinct-v1`. Also run without the `Q` margin and choose by focus to isolate the value of the attribute score. Tune only on development games. For end-to-end comparisons obtain missing model results in isolated local runs; do not give the control scores it would not have obtained. Report cold and cached runs separately.

Use **all** labeled plays in each metric's stated population, including unchanged groups and abstentions. Separately report results for swaps alone, so a large gain on a handful of isolated skaters cannot hide poor coverage in traffic. For example, if only 3% of multi-moment plays could gain coverage from a swap, even a perfect selector on that subset cannot meet a five-point gate. Report this ceiling before tuning.

| Question | Metric and denominator |
|---|---|
| Did a best frame survive? | On keeper plays, fraction whose best set intersects each of pose, Player Sharp, Distinct, actual SigLIP plan, successful semantic scores and final picks. Also condition on a best frame reaching Player Sharp. Report both gained and lost plays. |
| Did slot two add value? | On plays with at least two labeled keeper moments, fraction with at least two **different** moments represented by acceptable survivors. Require two different frames. Repeat after actual SigLIP admission. For judged two-frame groups report interchangeable pairs divided by judged pairs, plus abstention and swap rates. |
| Did ranking improve? | Report the leader's human Top-1/Top-3 separately from best-set recall in two machine survivors. Leader results must be identical in v1. Only compute paper-style Top-K when comparisons establish how many competitors beat the pick. Never treat unjudged frames as losses. |
| Did the album improve? | Blind-review the union of both portfolios. Count approved auto picks per requested 200, distinct keeper moments, empty slots, no-keeper inclusions, confirmed players and portrait/body shortfalls. Report manual picks separately. Same `burstId` alone is not proof of a repeated moment. |
| What did it cost? | Count pose, SigLIP and Qwen work, changed jersey reads and recovery attempts, errors, worker time and warm game time. Measure 8,000 records including a pathological long burst. No added decodes, GPU calls or persistent images for the selector itself. |

**Proposed promotion gate, not a forecast:** on untouched games require at least **+5 percentage points** in two-moment coverage at Distinct, a positive gain after SigLIP planning, no lower overall best-set recall at either boundary, and no worse approved yield, confirmed coverage or framing shortfalls. Keep the configured caps and limit additional warm game time to 10%. Report paired per-game changes, denominators and 95% intervals resampled by game. If gains are inconclusive, concentrated in one game, or disappear after the global cap, stay in shadow. Revert by selecting control and regrouping on the next Run; no analysis reset or retraining.

**Regression cases for the implementation:**

| Existing suite | Required cases |
|---|---|
| `canonAndMetrics.test.ts` | Worked fixture; exactly 450 ms / 28 bits versus just over; missing hashes, coarse times, shuffled input, stable ties, no eligible frame, limits 1/2/3, favorite inside and outside the limit. Group metadata and leader match control. |
| `poseAndInference.test.ts` | Translation and scale without pose change, a single noisy wrist, four versus three shared joints, exact distance and quality thresholds, missing focus, silhouette fallback, conflicting jersey colors, crossing players and an expression change. |
| `computeWorker.test.ts`, `pipelineIntegration.test.ts` | Shadow/control parity; focus barrier; cached rerun after gate change, stale duplicate cleared, late edit, pause/cancel/resume; assert actual SigLIP IDs under a tight cap and no additional model pass. |
| `recoveryAndCache.test.ts`, `operatorReview.test.ts`, `rankerAndExport.test.ts` | Budget shared by jersey finalists and recovery, later selected sibling, still-reviewable alternatives, manual overrides, unchanged quota logic and export schema. |

## When to learn a ranker

Only pursue a learned variant if review finds good alternatives reaching Distinct but losing on quality. [Loupe edits](../src/lib/operatorEdits.ts) already distinguish Best, Tie, Replace, Keep and Duplicate. Best applies only to the displayed subset (normally at most 12); Keep is not a preference ordering, and Duplicate is not a blur label. Never learn from the selector's own `burst_duplicate` marks.

Reuse the [existing pairwise `burstPreference` training](../src/learning/engine.ts): same-game, same-burst feature differences, ties at 0.5, normalized weight per burst and a bias-free linear head. Train a **separate versioned pre-semantic feature view**; [the current feature schema](../src/learning/features.ts) includes SigLIP and VLM measurements unavailable here. Fit preprocessing on training games only. Compare the linear scorer with `Q` under identical novelty and focus guards, scoring each frame once. Test the paper's graded margin loss only if raters actually provide marginal versus strong labels. Do not reinterpret the existing [learning Top-3 or duplicate metrics](../src/learning/evaluate.ts) as the coverage measures above.

**First deliverable:** a local, deterministic control-versus-proposal replay and the worked fixture. If too few comparable pairs exist, inspect why before expanding scope. A different leader, new burst boundaries, an action reserve at the global cap, or a change to portfolio fill each requires its own comparison.

## Implementation review and hockey-aesthetic revision

Offline GPU replay against 600 contiguous unfiltered hockey game frames (216 bursts, 65 multi-frame bursts with at least 3 sharp frames) exposed three failure modes in the initial single-player, focus-only draft:

1. **Multi-player hockey traffic:** Over 90% of real game frames contain two or more detected skaters (`playerCount >= 2`). Requiring `playerCount === 1` abstained on 81.5% of eligible bursts and yielded **0/65 swaps** overall.
2. **Jersey color noise on overlapping skaters:** Multi-color hockey jerseys (contrasting shoulder yokes and sleeve stripes) cause `jerseyColor` to flip between consecutive frames of the same skater even when `primarySubjectBox` overlap is high (`boxIoU >= 0.50`). Bounding-box overlap (`boxIoU < 0.22`) separates genuine multi-player subject shifts from same-skater jersey noise.
3. **Sharpness plateau ignoring hockey aesthetics:** Because `measuredPlayerSharpness` saturates at `98–100` across multiple sharp frames in a burst, sorting purely by linear focus regularly kept `awkward_crop`, `gliding_upright`, or `face=away` frames as burst leaders while dropping tack-sharp (`92–100`) `whole_body` high-drama action (`collision`, `goalie_save`, `shooting_reach`) and eyes-visible frames.

### Implemented `distinct-v1` selector (`src/lib/burstSelection.ts`)

- **Hockey-aesthetic quality `Q_hockey`:** Combines a saturating focus curve (linear `0..80`, `0.45x` slope on `80..100`, weight `0.40`) with hockey pose drama & movement (`0.24`), face & eye visibility (`0.18`), framing craft (`0.13`), and exposure (`0.05`), minus defect penalties (`back_focused`, `awkward_crop`, `no_subject`, heavy foreground obstruction, and opponent-jersey mismatch).
- **Guarded hockey-aesthetic leader promotion:** Preserves any operator-pinned frame (`pick`, `starRating > 0`, manual jersey/player assignment). Otherwise allows a clean, tack-sharp challenger (within `8` focus points, or `12` when challenger focus `>= 82` or replacing a defective leader) to take Slot 1 when it delivers a material hockey-aesthetic gain.
- **Multi-player pose and moment diversity (Slots `2..k`):** Compares candidates against all already-selected survivors using pixel-aspect-corrected torso normalization (`locateTorso`) and the 2nd-largest shared limb displacement `D`, plus multi-player subject shifts (`boxIoU < 0.22`), pose archetype transitions, expression breakthroughs (`away`/no-eyes to frontal/three-quarter eyes), and framing contrast (`whole_body` vs `portrait_closeup`). Suppresses near-duplicate poses (`D <= 0.25`) and falls back to temporal spacing when pose keypoints are unavailable.
- **Pipeline integration:** Exposed via `selectBurstSurvivors` and `applyBurstSelectionToGroup` in `src/lib/sdScanner.ts`, threaded through `ComputeWorkerRequest` (`burstSelectionPolicy: "control" | "shadow" | "distinct-v1"`, `minSharpnessGate`), with exact `"shadow"`/`"control"` parity and late operator-edit re-evaluation in `src/pipeline/pipelineController.ts`.

