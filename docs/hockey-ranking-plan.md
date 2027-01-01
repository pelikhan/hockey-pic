# Hockey Pic Studio: selecting the decisive frame

Design proposal against `cab6b40` | [Research and sources](hockey-photo-ranking.md)

The jersey reads and roster recovery described in this proposal are historical; Studio no longer identifies players automatically.

**Decision:** Separate finding the play, choosing its best frame and assembling a balanced gallery. Improve the existing selectors before adding another model. Initially treat a burst as a candidate group, not proof that every frame shows the same player or that the whole play was captured. Keep manual review in control.

## Success means more keepers, not more detections

Use two questions in blind review: "Which frame best shows this play?" and "Which would you put in this team's gallery?" Evaluate on complete, previously unseen games. Report three numbers together:

1. **Shortlist recall:** share of plays with at least one photographer-best frame reaching pose and, separately, semantic analysis. Include misses from earlier stages.
2. **Choice quality:** share of plays where the automatic winner is in the photographer's best set, and where the three review candidates contain a best frame. Separate plays with no keeper. Also measure winner quality conditional on the best frame reaching the shortlist.
3. **Gallery yield:** approved automatic selections out of the requested 200, distinct keeper-worthy plays represented, and confirmed roster and framing coverage. Count unfilled slots and wrongly suppressed players; do not improve precision by returning fewer photos.

**Invariants:** Preserve manual picks, rejections and assignments, blur gates, team preference, verified roster rules and existing burst/portfolio constraints. No uploads, facial identity inference, extra jersey reads outside the current limit, GPU work on slider changes or speculative XMP event labels. A missing detection is not negative evidence. Keep the current pipeline as the control and rollback path.

## First delivery: find and recover missed moments without a new model

### 1. Establish a local replay baseline

**Start with a local team photo collection.** First determine whether each game contains original consecutive frames, edited selections, or both. Check capture times, file sequence gaps, image dimensions and whether crops or edits differ from camera originals. Do not assume filename adjacency means a continuous burst or that a shared photo was the only preferred frame. Keep access details and images out of the repository.

| Available material | Valid first experiment | Limitation |
|---|---|---|
| Curated photos only | Audit which keeper types appear, which the current pipeline marks blurry or subjectless, and whether subjects, net, stick and puck are readable. Review false negatives. | No evidence about rejected alternatives, false-positive rate on a whole game or best-in-burst accuracy. |
| Complete bursts, including near misses | Begin with 12 sequences: three shooting, three net-front or goalie, three involving officials, and three ordinary or misleading plays. Label the best set before showing model scores. Use for debugging, not release decisions. | Hand-picked bursts cannot establish gallery yield. Preserve original resolution for puck and shaft tests. |
| Whole games plus corresponding selections | Match shared picks back to originals by game, camera, capture time and sequence, manually reviewing ambiguous matches. Replay on originals only and independently judge displaced picks. | Published selections are positive examples, not an exhaustive truth set. Keep evaluation games separate from tuning. |

* Capture the actual selected IDs and priority reasons at Layer 2 planning, after player focus, at SigLIP planning, provisional selection and final fill. Do not infer admission from `isBurstLeader`, `stageStatus` or a cached model result. The planner can admit overflow and cached photos may have been scored under a different policy.
* Start with about 200 **complete** bursts across at least six games, including early rejects, net-front plays, shots, passes, inactive goalies, officials, celebrations and ordinary portraits. Label by local photo ID: best set, acceptable alternatives, no keeper, decisive cue, incorrect primary and role. Do not treat unreviewed frames as negatives. Keep a separate, naturally distributed full-game comparison for gallery yield. Split by game, not frame.
* Replay both selectors without writing analysis, affecting the live ranking or invoking models. A changed shortlist only establishes candidate availability. For newly admitted photos without scores, collect the missing pose/focus or semantic results in a separate local experiment run before comparing winners. Isolate policy snapshots so additional results never leak into the control. Count each policy's actual work separately.
* **Decision:** If best frames fail blur, inspect subject choice and focus first; do not loosen the global gate. If they miss a shortlist, run step 2. If they already survive but lose, prioritize step 3. If they win locally but disappear from the gallery, inspect roster and fill decisions in step 4.

Implementation points: `selectLayer2Candidates`, `selectLayer3VlmCandidates`, `runModelPass`, `scoreAndRankAllPhotos`, `selectGamePortfolio`. Start with a local test/replay helper, not a new production telemetry service.

### 2. Compare two bounded shortlist changes independently

| Stage | Control | Experiment |
|---|---|---|
| Before pose | Existing 75% technical / 25% motion priority; default cap 1,350 on a large game | Keep the first technical winner. When a second burst slot already exists, compare its occupant with a sharp, nonadjacent alternative within five technical points of that occupant. Prefer temporal separation, then technical score and stable capture order. Leave short bursts and overflow unchanged. |
| After pose and player focus, before SigLIP | Current face/framing-heavy priority; default cap 450 | Reserve 10% of **non-pinned** capacity for underrepresented action candidates using existing `shootingReach`, `goalieSave` and `celebration` cues. Compare against 0% and 20%. Use independent cue queues, not one raw maximum across differently distributed scores. |

For the semantic reserve, keep pins first, preserve team priority tiers, and fill ordinary slots in the existing order. Within each tier nominate one strong eligible frame per burst before considering distinct sharp neighbors. Respect the ordinary first-pass burst limit across both pools, deduplicate IDs, then backfill unused capacity in control order before overflow. Use only genuine posed evidence, not silhouette fallbacks. Use deterministic ties and tune cue thresholds on development games. **Do not change the shared jersey-read selector globally**: apply the reserve only to the pre-SigLIP call, not Qwen finalists or roster recovery.

Example: frames 2 and 3 are almost identical, frame 6 is a sharp release with a profile face. Test whether temporal spacing gets 6 to pose and whether the action reserve gets it to SigLIP. Count which other candidate lost the slot. Do not assume the release must ultimately win.

### 3. Compare moments using the existing SigLIP pass

First retain the original three axes and add matched positive/negative prompts to the same full-frame pass. Check that the original axes remain comparable when labels are added. Store raw contrast evidence separately from the general action score. Later test padded player crops as a distinct, separately timed experiment; 450 photos plus extra crops is **not** the same compute budget as 450 whole frames.

| Review candidate | Evidence to compare | Hard negatives |
|---|---|---|
| **Effort** | Loaded shot or release vs simple reach; hand spacing, lean, stick visibility. Add actual shaft flex only after step 6. | Pass, poke check, faceoff, stick battle |
| **Interaction** | Goalie reaching, pad extension or lateral response vs set position; visible net framing the play. Add verified puck/equipment geometry later. | Waiting butterfly, empty net, protective mesh, unrelated background net |
| **Reaction** | Raised arms, teammates converging or bench response after the play | Routine line change, referee signal, raised stick alone |

Initially show up to three distinct suggestions in the existing Loupe burst strip, in shooting order, without removing other review options. Keep the current photo visible. Do not force all categories, assume a detected net means a goal, or call a response a successful save. A finalist-only net score can help rank finalists; it cannot rescue an unseen frame.

### 4. Change automatic picks only after shadow review

* Keep `finalScore`, global order, manual decisions and coverage passes unchanged for the first trial. In discretionary Pass 3, first identify the ordinary best eligible photo. Compare only eligible alternatives from the same burst and same confidently associated subject within three **effective** points of that winner. Test 0/3/6 on development games. Keep team priority, player penalties and burst limits intact. For ambiguous subject changes, offer review only.
* Prefer the clearest supported action over an idle near-duplicate. Require comparable evidence for both frames; otherwise keep the control. Use one action comparison, not additive bonuses for correlated pose, prompt, net and puck evidence. Do not implement a non-transitive pairwise sort. Record which frame was replaced and why. Recompute after each selection under the existing constraints.
* Apply the same policy to provisional and final portfolio construction, then measure its effect on the identities Qwen reads and on final coverage. Evaluate separately whether deserving **whole plays** still miss the album. Only then test replacing part of the existing pose diversity adjustment with credit for a distinct play. No forced event quotas.

## Second delivery: hockey-specific evidence, conditional on measured misses

### 5. Verify roles and net location before committing to a detector

Benchmark [HockeyAI](https://huggingface.co/SimulaMet-HOST/HockeyAI) offline on held-out rink-side photos. Verify licensing, label map, native vs ONNX box parity and WebGPU runtime. Report official precision, skaters/goalies wrongly removed, goalie recall, net localization and puck recall separately. If only roles matter and full-frame detection is weak, compare a small supervised crop classifier with the existing stripe baseline.

If justified, run a serialized detector pass on pose candidates **before pose subject selection**. Match boxes to detected people one-to-one using torso position and overlap. Keep stripe filtering as the fallback. Exclude confirmed officials before focus, jersey crops and identity propagation; preserve other players. Keep `officialsOnly` distinct from `no_subject` and block it from automatic fill without overriding manual decisions. If only a subset is checked, audit unchecked automatic finalists before claiming official exclusion. Retain a secondary goalie region when a shooter is primary. Measure the added cost on up to 1,350 previews; never interleave model loads per frame.

### 6. Inspect small details only for promising plays

Start with at most 30 plays x 3 frames x 2 tiles: 90 source reads and 180 tile evaluations, with a smaller control. Reuse original-file identity checks, JPEG/RAW embedded preview extraction and orientation handling behind the Loupe. Keep analysis reads separate from the interactive Loupe path, cancelable and bounded. Decode once per frame, release pixels immediately and retain compact evidence only.

* **Net and puck:** use the padded goal mouth, adjacent shooting lane or goalie region. Include control crops outside predicted nets to measure missed proposals. Distinguish visible puck, likely flight, near net and unknown. Reward readable puck separation and a relevant response in this exact exposure. Never transfer puck visibility from neighboring frames or infer a scored goal from overlap.
* **Stick flex:** first test whether human-labeled visible flex improves choices compared with release alone. Only then invest in tracing the shaft from lower glove to heel. Measure smooth perpendicular bow divided by visible shaft length; exclude the curved blade, crossings and blur. Compare within the same shot, not across players or equipment. HockeyAI has no shaft class.
* **Goalie:** use equipment motion and visible interaction relative to the net, including standing glove/blocker saves. A goalie dropping to the knees suggests when to look, not which frame wins. With a hidden puck, a clear active response remains eligible.

## Integration and release gates

* Keep optional evidence in its owning layer: role and net geometry with pose; semantic contrasts with SigLIP; optional high-resolution observations separate from jersey results. Use normalized oriented coordinates, a source/version marker and explicit unknowns. Never substitute fallback pixel estimates for observed events. Carry changes through worker messages, client and controller, checkpointing, reset and Loupe. Subject changes invalidate dependent focus, jersey crops and inferred identities, not manual edits. A changed prompt must not be skipped solely because the old `siglipActionScore` exists.
* Preserve pause, cancellation, session isolation and one resident inference stage at a time. Record cold and warm elapsed time, GPU/model failures, source bytes and actual image evaluations. Keep slider reranking deterministic on 8,000 cached records. Show unavailable evidence rather than generating a confident reason from a failed model.
* Extend existing recovery, pipeline, pose/inference, jersey, review and ranking tests: zero-reserve parity; pinned and rejected frames; no evidence; backfill; a masked goalie vs an idle butterfly; mixed official/player and official-only frames; cached and interrupted runs; stable quotas, exports and no new Qwen calls from the action reserve itself.
* **Proposed pilot gates, not measured gains:** advance a selector if it recovers at least 5 percentage points of best-frame recall on target plays at the same candidate caps, without reducing overall recall. Advance a ranking policy only if held-out blind keeper yield improves, confirmed coverage and framing shortfalls do not regress, and wrongful player suppression does not increase. Report paired game results and uncertainty; if too few rare events or inconsistent gains, keep review-only. Target no more than 10% added warm game time for the first delivery. Cost later detector and tile passes separately before enabling them.

**First implementation boundary:** local replay and the two selector experiments only. No new model download, production scoring changes, high-resolution analysis or UI controls until the loss breakdown is available.
