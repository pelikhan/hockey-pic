# Player-Aware Auto-Cropping for Ice Hockey (`enhancePicks`)

Research & Algorithmic Design Specification for Hockey Pic Studio

## 1. Design Philosophy & Domain Principles

Sports photojournalism follows a classic maxim: **"shoot tight, crop tighter — without amputating the story."** In automated enhancement for youth and junior ice hockey (`pelikhan/hockey-pic`), however, the error cost is **asymmetric**:

- **Slight under-cropping** (leaving an extra 8–12% ice or boards) still yields a usable, print-ready photograph.
- **Over-cropping** (clipping a helmet crown, slicing a skate blade, amputating a shooting glove, or bisecting a checking opponent down the midline) ruins a top-ranked pick.

Therefore, automated cropping is designed as a **constraint-first, do-no-harm** phase inside Enhance Picks:
1. Build an **inviolable anatomical + hockey-equipment safety hull** from COCO-17 keypoints and subject boxes.
2. Optimize **composition** (shot-type fill, eye-line third, directional lead room, aspect ratio, edge cleanliness) strictly outside that hull.
3. Enforce **resolution, ISO-noise, confidence, and no-op gates** so already well-framed, low-confidence, or high-ISO shots remain untouched.

---

## 2. Grounding in Repository Signals

`PhotoRecord` persists geometric and semantic signals in oriented-image normalized coordinates (`[0, 1]`):

| Source | Fields Available | Cropping Role |
|---|---|---|
| `Layer2PoseAnalysis` | `primarySubjectBox`, `primaryKeypoints` (COCO-17), `eyeFocusBox`, `jerseyCropBox`, `otherPlayerBoxes` | Safety hull, joint-cut avoidance, eye-line, gaze/lean direction, battle union & photobomber avoidance |
| `Layer2PoseAnalysis` | `framingType`, `framingScore`, `faceOrientation`, `eyesVisible` | Shot-type selection, no-op gate, portrait eligibility, gaze weight |
| `Layer2PoseAnalysis` | `poseArchetype`, `poseScores`, `poseMovementScore`, `playerCount` | Action-specific padding (goalie, celebration, shooting, collision, flying/falling) |
| `Layer2PoseAnalysis` | `playerSharpnessScore`, `fallbackReason` | Confidence & softness guardrails (hard skip on synthetic fallback) |
| `Layer3SemanticAnalysis` | `actions` (`HockeyAction[]`), `detectedPlayers`, `siglipFramingScore` | Disambiguating multi-player battles, team shots, goalie saves, portraits |
| `Layer1Metrics` & `ExifMetadata` | `width`, `height`, `iso`, `foregroundObstructionRatio`, `burstId` | Resolution floor, ISO-scaled max zoom, board occlusion cues |

`evaluatePoseAndFraming()` in `src/lib/poseScoring.ts` persists up to 6 non-primary detections (`otherPlayerBoxes?: SecondaryPlayerBox[]`, including `isReferee?: boolean`) alongside the primary subject so multi-player battle union crops and edge-photobomber avoidance run without re-invoking YOLOv8-pose.

---

## 3. Shot-Type Cropping Rules

Map `(layer2.framingType, layer2.poseArchetype, layer3.actions, layer2.playerCount)` into concrete crop profiles:

| Crop Profile | Trigger Signals | Target Subject Fill (Height) | Headroom / Footroom | Horizontal & Action Margins | Preferred Aspect |
|---|---|---|---|---|---|
| **1. Face / Helmet Portrait** (`portrait`) | `framingType === "portrait_closeup"` OR `poseArchetype === "portrait_upper"` OR (`actions` has `"portrait"` and no unclipped ankles) | Upper body fills `78–92%` height; shoulders span `55–75%` width | Top: `8–12%` above helmet crown. Bottom: clean cut at **mid-chest / sternum** (keep team crest & collar) or **waist** | `15–20%` shoulder breathing room per side; subtle nose-room bias on `three_quarter` / `profile` | Original (`3:2`/`2:3`) or `4:5` portrait (`adaptive`) |
| **2. Three-Quarter Action** (`three_quarter`) | `framingType === "three_quarter"` or remaining non-ankle shots with hips/knees/torso | Subject fills `68–84%` height | Top: `8–12%` above helmet crown. Bottom: snap to **mid-thigh** or **waist/pants hem** (never knee/shin) | Keep both elbows & gloved hands fully inside; `+15%` torso-length buffer on stick/lead side | Original (`3:2`) or `4:5` (if isolated, upright, low lateral speed) |
| **3. Full-Body Skating / Stride** (`full_body`) | Unclipped ankle(s) (`score >= 0.35`, `y < 0.985`) or `whole_body` with skating/gliding/flying/falling | Full body fills `62–76%` height (aligns with `evaluateFraming` sweet spot `0.52–0.82`) | Top: `8–12%` above helmet crown. Bottom: `8–14%` below estimated **skate-blade ice contact** (preserves ice spray & shadow) | Directional lead room (`60/40` to `68/32` split) in skating/gaze direction; min `7%` trailing buffer | Original (`3:2`) or `4:3`; `4:5` only if frontal & `boxAspect < 0.65` |
| **4. Shooting / Stickhandling / Passing** (`shooting`) | `poseArchetype === "shooting_reach"` OR `actions` includes `"shooting"`, `"passing"`, `"stickhandling"` | `60–74%` height (full body) or `68–80%` (three-quarter) | Same top/bottom as Full-Body or Three-Quarter | Extra `+18–28%` of torso length on the **stick-blade / follow-through side** so stick shaft, blade, and puck release zone stay in frame | Landscape (`3:2` or `4:3`) |
| **5. Goalie Save** (`goalie_save`) | `poseArchetype === "goalie_save"` OR `actions.includes("goalie_save")` | `58–74%` height; wide horizontal stance | Top: `10–14%` above mask (extra space for crossbar/deflected puck). Bottom: `10–14%` below knee pads (pad thickness + crease) | Wide symmetric padding (`+20–25%` of box width each side) — YOLO boxes frequently clip extended blocker, catching glove, and butterfly pad tips | Landscape (`3:2` or `4:3`) |
| **6. Celebration / Multi-Player Battle** (`celebration`, `multi_player`) | `celebration`, `collision`, `actions` has `"battle"`, `"checking"`, `"faceoff"`, `"goal"`, or close interacting peers | Cluster fills `58–76%` height | **Celebration**: `14–22%` above *highest raised wrist* (not just helmet). **Flying/Falling**: preserve ice plane below athlete so height/impact spray reads | **Battle/Checking/Faceoff**: compute union hull of primary + interacting peers (same depth `heightRatio ∈ [0.65, 1.5]`, `IoU >= 0.08` or horizontal gap `<= 0.25×` avg width) | Landscape (`3:2` or `4:3`); `team` shots bypass tight crop |

---

## 4. Anatomical & Equipment Crop Safety (Hard Constraints)

### 4.1 COCO-17 → Hockey Equipment Hull Expansion
COCO-17 keypoints mark skeletal joints *inside* hockey gear, not outer equipment silhouettes. Expand the raw keypoint hull into a **hard safety box `S`** before evaluating any crop:

1. **Helmet Crown & Wire Cage (No Top-of-Head Keypoint in COCO):**
   - Let `eyeMidY` be the average `y` of visible eyes (`score >= 0.30`; fall back to `nose` or `ears`).
   - Estimate `headUnit = max(eyeSpan * 1.4, (shoulderMidY - eyeMidY) * 0.65, boxH * 0.09)` (accounting for frame aspect ratio).
   - Set `helmetTopY = min(primarySubjectBox.y1 - 0.02 * boxH, eyeMidY - 1.35 * headUnit)` (unioned with `eyeFocusBox.y1` when present).
   - **Rule:** `crop.y1 <= max(0, helmetTopY - headroomMin)` where `headroomMin = 0.07 * cropH`. Never slice helmet shells, front number decals, or cage chin-cups.
2. **Skate Boots & Steel Blades (Ankle Offset):**
   - COCO `left_ankle` (15) / `right_ankle` (16) sits at the malleolus — the boot heel, holder, and steel blade extend ~`35–45%` of shin length (`~10–14%` of standing height) further down.
   - Estimate `shinLen = max(|ankle.y - knee.y|)` when knees are visible, else `0.22 * boxH`.
   - Set `bladeBottomY = max(primarySubjectBox.y2 + 0.03 * boxH, maxAnkleY + 0.38 * shinLen)` (clamped to `1.0`).
   - **Rule:** Whenever at least one ankle is unclipped (`ankle.y < 0.985`), `crop.y2 >= min(1.0, bladeBottomY + footroomMin)` where `footroomMin = 0.07 * cropH`.
3. **Hockey Gloves & Active Stick Direction:**
   - Extend each visible `wrist` (9/10) along its forearm vector `(wrist - elbow)` by `0.40 * |wrist - elbow|` to enclose the padded glove cuff and fingertips.
   - Infer **stick-side horizontal bias** from the lower/extended wrist relative to the torso center (consistent with `wristDyNorm` in `src/lib/poseIdentity.ts`). Expand `S` horizontally on the stick side by `0.20–0.28 * torsoLen` during shooting/skating/passing actions.
4. **Shoulder Pads & Goalie Gear:**
   - Expand left/right of visible shoulders (`5`, `6`) by `0.38 * shoulderSpan` (`0.55` for goalies) so shoulder caps and sleeve numbers stay intact.

### 4.2 Forbidden Joint-Cut Zones (Anti-Amputation Snap Rules)
Classic portrait and sports photojournalism rules forbid placing a frame edge directly across an anatomical joint, which triggers a visual "amputation" or "floating limb" illusion.

- **Forbidden vertical bottom-edge bands** (`±18%` of adjacent limb segment, min `±0.025` normalized units around visible joints `score >= 0.30`):
  - **Neck / Chin** (`eyeMidY` to `shoulderMidY`)
  - **Elbows / Wrists** (when hands sit near the lower boundary)
  - **Knees** (`KP_LEFT_KNEE`, `KP_RIGHT_KNEE`)
  - **Ankles / Lower Shin** (`KP_LEFT_ANKLE`, `KP_RIGHT_ANKLE` down to `bladeBottomY`)
- **Approved vertical bottom-edge planes (in priority order):**
  1. **Below skate blades + footroom** (`>= bladeBottomY + 0.08 * cropH`) — mandatory if ankles are visible and unclipped.
  2. **Mid-thigh** (`hipMidY + 0.45..0.58 * (kneeMidY - hipMidY)`).
  3. **Waist / Jersey Hem** (`hipMidY - 0.08 * torsoLen` to `hipMidY + 0.12 * torsoLen`).
  4. **Mid-chest / Below Armpit** (`shoulderMidY + 0.55..0.68 * torsoLen`, capturing chest crest).
- **Deterministic Snap Policy:**
  - If a candidate crop's bottom edge falls inside a forbidden band:
    - **First try expanding downward** to the next approved plane (e.g., from shin/ankle → full skates + footroom) if image bounds and aspect ratio permit.
    - **Otherwise pull upward** to the nearest approved plane above the joint (e.g., from knee-chop → mid-thigh) — provided `S` is not violated and a full-body shot is not degraded into a partial leg cut.
  - **Horizontal joint guard:** Never let `crop.x1` or `crop.x2` bisect an elbow or wrist/glove; expand horizontally to include the full glove unless it already exits the original frame border (`<= 0.015` or `>= 0.985`).

---

## 5. Composition & Aesthetic Rules

### 5.1 Rule of Thirds & Eye-Line Placement
- Define `eyeAnchorY`: mean `y` of visible eyes (`score >= 0.35`), falling back to `nose.y`, `eyeFocusBox` center, or `helmetTopY + 0.45 * headUnit`.
- **Target eye-line position within the crop (`relEyeY = (eyeAnchorY - crop.y1) / cropH`):**
  - **Portrait close-up:** `0.30–0.36` (classic upper-third eye-line).
  - **Three-quarter action:** `0.26–0.34`.
  - **Full-body skating / shooting / goalie:** `0.18–0.28` (leaves comfortable headroom while grounding skates near `0.85–0.92`).
- **Horizontal subject anchor:**
  - **Symmetric / frontal poses** (`faceOrientation === "frontal"`, `goalie_save`, `celebration`, `faceoff`, or `|dirX| < 0.25`): keep subject center near **`0.46–0.54`**.
  - **Directional action / gaze** (`|dirX| >= 0.25`): shift primary player toward the **trailing vertical third** (`0.33–0.42` when moving/looking right; `0.58–0.67` when moving/looking left), bounded by `S` and image edges.

### 5.2 Directional Lead Room (`dirX ∈ [-1, +1]`)
Positive `dirX` = facing/moving right (extra space on the **right**); negative = left. Combine three Layer 2 cues:

1. **Head/Gaze Vector (`w = 0.50` when visible):**
   - Both ears + nose: `clamp((nose.x - earMid.x) / (0.5 * |lEar.x - rEar.x|), -1, 1)`.
   - Single ear + nose/eye (`profile` / `three_quarter`): sign of `(noseOrEye.x - visibleEar.x)`.
   - Attenuated by `faceOrientation` (`profile: 1.0`, `three_quarter: 0.75`, `frontal: 0.15`, `away: 0.0`).
2. **Torso Lean / Skating Momentum (`w = 0.30`):**
   - `clamp((shoulderMid.x - hipMid.x) / (0.45 * torsoLen), -1, 1)`.
3. **Stick / Reach Extension (`w = 0.20`, raised to `0.35` on `shooting`):**
   - `clamp((leadWrist.x - torsoCenterX) / shoulderSpan, -1, 1)`.

Allocate horizontal slack `leadRatio = 0.50 + 0.18 * |dirX|` (`50/50` centered up to `68/32` directional), enforcing a hard trailing minimum (`>= 6–8%` of `cropW`) and targeting `>= 12–18%` ahead of the leading edge when frame bounds allow.

### 5.3 Aspect Ratio Policy (Instagram-Optimized Adaptive Landscape & Portrait)
Lock to standard photographic and Instagram feed ratios so galleries, prints, and social posts stay clean:

1. **`"original"` (Default):** Preserve the source image's native aspect ratio (`3:2` landscape or `2:3` portrait).
2. **`"adaptive"` (Allow Portrait — Best Landscape or Instagram 4:5):**
   - Evaluates the best ratio per photo across **native landscape (`3:2`), tight landscape (`4:3`), and Instagram portrait (`4:5`, `0.8`)** using unified vertical + horizontal fill efficiency (`60%` vertical fill + `40%` horizontal fill) alongside eye-line, lead-room, margin safety, and edge-cleanliness scores.
   - **Instagram `4:5` portrait** is eligible for solo subjects (`interactingPeers.length === 0`, not `multi_player`/`flying`/`falling`, safety hull aspect `< 0.95`) and uses Instagram's high-resolution portrait floor (`>= 1080 × 1350 px`). Tall upright skaters, celebrations, portraits, and tight vertical subjects naturally win `4:5` by eliminating dead side ice/boards.
   - **Landscape (`3:2` or `4:3`)** naturally wins for fast lateral action requiring generous skating/gaze lead room, sprawling goalie dives, and multi-player battles. Wide horizontal subjects inside native portrait frames can also switch to `4:3` landscape.
3. **`"none"`:** Bypass cropping; run rink color and contrast rebalancing only.

### 5.4 Exported JPEG Metadata (EXIF Orientation & Dimensions)
- Because `enhancePicks.ts` renders oriented pixels onto an upright canvas before cropping (`sw × sh`, where `sw < sh` for portrait crops), every exported JPEG receives a standards-compliant **EXIF APP1 (`Exif\0\0`)** segment (replacing any stale EXIF APP1 while preserving JFIF APP0):
  - `ImageWidth (0x0100)` = `sw` and `ImageLength (0x0101)` = `sh`
  - `Orientation (0x0112)` = `1` (Top-left / upright — matching the physical SOF0 pixel layout)
  - `ExifVersion (0x9000)` = `"0232"`, `PixelXDimension (0xA002)` = `sw`, `PixelYDimension (0xA003)` = `sh`
- No camera serial numbers, roster names, or stale landscape orientation flags are carried into shareable exports; macOS Finder, Apple Photos, Lightroom, and Instagram all read consistent portrait or landscape dimensions.

### 5.5 Horizon & Rink-Board Straightening
- **Critical Hockey Pitfall:** Never auto-level using horizontal edge detectors on **dasher boards, blue lines, or red lines**. From rink corners, portals, or elevated stands, boards are diagonal perspective vanishing lines; leveling them tilts players and goal posts sideways.
- **v1 Policy:** Axis-aligned pixel slicing only (no rotation). Avoids both diagonal-board false tilts and interpolation softness.
- **Future v2 Consideration:** If roll straightening is added later, measure only near-vertical plexiglass stanchions/goal posts (`±8°` of vertical), ignore `< 0.8°`, cap at `±4.0°`, and re-solve the inscribed crop box before safety checks.

---

## 6. Guardrails & Edge Cases

### 6.1 No-Op ("Keep Original") Gate
Return `applied: false` when:
1. `mode === "none"` (`disabled`).
2. `layer2 === null`, `layer2.playerCount === 0`, `layer2.framingType === "no_subject"`, or `layer2.primarySubjectBox === null` (`no_subject`).
3. `Boolean(layer2.fallbackReason)` — never auto-crop on the synthetic pixel silhouette fallback (`fallback_pose`).
4. Fewer than `4` keypoints with `score >= 0.30`, or zero head/shoulder keypoints (`0..6`) with `score >= 0.25` (`low_keypoint_confidence`).
5. `actions.includes("team")`, or wide group (`playerCount >= 4` spanning `> 65%` frame width) (`team_or_wide_group`).
6. Already well-framed: `(framingType === "whole_body" || framingType === "portrait_closeup")`, `framingScore >= 86`, `boxH ∈ [0.58, 0.88]`, subject well-balanced, and best candidate trims `< 15%` area (`already_well_framed`).

### 6.2 Resolution Floor & ISO-Aware Max Zoom
Evaluate against the **actual decoded `canvas.width × canvas.height`** (important because RAW-only picks use embedded preview JPEGs, which may be smaller than `exif.width × exif.height`):

- **Hard Pixel Floor (never upscale):**
  - Portrait crops (`aspect < 0.95`, Instagram 4:5): `cropShortEdge >= 1080 px` and `cropLongEdge >= 1350 px`.
  - Landscape crops (`aspect >= 0.95`): `cropShortEdge >= 1200 px` and `cropLongEdge >= 1600 px`.
- **ISO- & Sharpness-Scaled Max Linear Zoom (`min(origW / cropW, origH / cropH)`):**
  - `iso <= 1600` (or null): `2.0×`
  - `1600 < iso <= 4000`: `1.75×`
  - `4000 < iso <= 8000`: `1.50×`
  - `iso > 8000`: `1.30×`
  - `playerSharpnessScore < 58`: cap `<= 1.35×`
  - Multi-player shot without persisted `otherPlayerBoxes`: reduce cap by `0.25×`

### 6.3 Partial / Occluded Keypoints & Secondary Players
- **Full wire cages:** Trust `eyeMid` + `eyeFocusBox` when both eyes are strong (`>= 0.55`) even if `nose.score < 0.30`.
- **Boards/foreground occlusion (`box.y2 >= 0.96` with missing ankles):** Anchor `crop.y2 = 1.0` rather than extrapolating missing legs.
- **Secondary players (`otherPlayerBoxes`):** Merge close same-depth non-referee peers into the safety hull on battles/checks/faceoffs/celebrations; penalize crop edges (`x1`/`x2`) that bisect non-cluster bystanders or referees across `20%..80%` of their width so the solver cleanly excludes or retains them.

---

## 7. Integration with `enhancePicks.ts` & `rebalancePixels()`

`rebalancePixels()` in `src/lib/enhancePicks.ts` estimates white balance from **bright neutral pixels (`>= 70th percentile luma`, i.e., ice surface and boards)** requiring `neutrals >= samples * 0.01`.

**Execution order inside `enhancedJpeg()`:**
1. Decode and orient the full image via `inspectPhotoContainer()` + `drawOrientedImage()`.
2. **Measure rink white balance (`measureRinkWhiteBalance()`) on the full oriented frame** while ample ice surface is present, so tight dark-jersey crops never lose neutral rink reference.
3. Run `computeSmartCrop(source.crop, canvas.width, canvas.height)` against the decoded dimensions.
4. If `decision.applied`: slice exact integer pixels `(sx, sy, sw, sh)` onto a cropped canvas (`createCanvasSurface(sw, sh)`), apply `rebalancePixels(cropped.data, fullFrameWhiteBalance)`, encode JPEG at quality `0.95`, and inject upright EXIF APP1 (`Orientation = 1`, `ImageWidth = sw`, `ImageLength = sh`).
5. Otherwise: rebalance the full frame, encode JPEG at quality `0.95`, and inject upright EXIF APP1 for the full oriented dimensions.

---

## 8. Evaluation Suite & Quantitative Benchmarks

A reproducible offline evaluation benchmark lives in `scripts/eval-auto-crop.ts` and validates all core design invariants across 14 synthetic hockey scenarios without private photos or network access:

```sh
npx tsx scripts/eval-auto-crop.ts
npx tsx scripts/eval-auto-crop.ts --json
```

**Invariants verified per run:**
1. **Anatomical & equipment safety:** Helmet top clearance (`rect.y1 <= safetyHull.y1`), skate-blade preservation (`rect.y2 >= safetyHull.y2`), and zero forbidden joint cuts (knees/ankles on three-quarter framing).
2. **Directional lead room:** Skaters and shooters facing right/left receive larger lead margins ahead of gaze/stick direction than trailing margins.
3. **Instagram-optimized adaptive ratio selection:** Upright solo skaters and celebrations select `4:5` portrait (`aspect = 0.8`, `sw >= 1080`, `sh >= 1350`) on both full-res `6000×4000` frames and `2400×1600` previews, while goalie butterfly saves and two-player battles stay landscape (`3:2` / `4:3`).
4. **Edge cleanliness & guardrails:** Secondary bystanders are not bisected at frame edges, high-ISO (`12800`) enforces `<= 1.30×` zoom, already-well-framed shots no-op, and low-resolution sources (`1600×1067`) refuse over-cropping.
5. **EXIF orientation & dimension metadata:** EXIF `Orientation = 6` rotates source dimensions to portrait (`4000×6000`), and `injectOrientedExifApp1()` round-trips through `inspectPhotoContainer()` with `Orientation = 1` and exact cropped `sw × sh` pixel dimensions.
