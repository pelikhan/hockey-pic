# Pose Detection Model Upgrade Specification

Research & integration spec for Hockey Pic Studio | 31 December 2026 | Source revision `f29828a`

## 1. Objective & Current Baseline

Replace or supplement the default Stage 2 pose estimator (`Xenova/yolov8n-pose`) with larger, higher-accuracy ONNX pose models from Hugging Face that run in-browser via `@huggingface/transformers` (`^4.3.2`), targeting fast local WebGPU hardware (e.g., Apple Silicon M5 MacBook Pro) while preserving a viable WASM fallback.

### Current Implementation

- **Default model:** [`Xenova/yolov8n-pose`](https://huggingface.co/Xenova/yolov8n-pose) (`DEFAULT_PIPELINE_CONFIG.poseModelId` in `src/types.ts`).
- **Runtime:** `@huggingface/transformers@^4.3.2` (`AutoProcessor.from_pretrained` + `AutoModel.from_pretrained`), using WebGPU `fp16` when `shader-f16` is supported (otherwise `fp32`), falling back to WASM `q8` → `fp32` (`loadVisionSessionOnce` in `src/lib/inferenceStack.ts`).
- **Tensor contract:** Expects COCO-17 multi-person output `[1, 56, 8400]` (transposed to `[8400, 56]`, decoded via `postProcessYoloPoseOutput` in `src/lib/poseScoring.ts` as `[cx, cy, w, h, conf, 17×(kx, ky, kc)]` followed by JS NMS).
- **Domain demands:** Fast-moving youth/amateur ice hockey photography — multi-player scrums, net-front occlusions, helmets/cages/visors partially obscuring facial keypoints, wide-rink shots with small skaters, full-body action poses, and tight portraits.
- **Baseline accuracy & size:** `50.4` COCO val2017 mAP50-95 (`80.1` mAP50), `13.5 MB` fp32 / `6.8 MB` fp16 / `3.8 MB` int8.

All Hugging Face repositories, ONNX file sizes, graph input/output shapes, operator lists, and `@huggingface/transformers@4.3.2` runtime behaviors below were verified directly against the Hugging Face Hub API, ONNX protobuf headers, and the `@huggingface/transformers@4.3.2` package bundle.

---

## 2. Ranked Candidate Comparison

| Rank | Model ID | Architecture / Stage | Input | COCO val AP | Verified ONNX Sizes (`fp32` / `fp16` / `int8`) | License | `@huggingface/transformers@4.3.2` Support |
|---|---|---|---|---:|---|---|---|
| **1A** | [`Xenova/RTMO-l`](https://huggingface.co/Xenova/RTMO-l) | Single-stage multi-person (dual 1D SimCC + YOLO) | `640×640` | **74.8** *(CrowdPose: **83.8**)* | `175.9` / `88.0` / `44.6 MB` | **Apache-2.0** | `AutoModel` + `AutoProcessor` (`model_type: "rtmo"`). Needs ~20-line `{ dets, keypoints }` decoder. |
| **1A-mid** | [`Xenova/RTMO-m`](https://huggingface.co/Xenova/RTMO-m) | Single-stage multi-person | `640×640` | **72.6** | `89.3` / `44.7` / `22.9 MB` | **Apache-2.0** | Same as `RTMO-l`. |
| **1A-fast** | [`Xenova/RTMO-s`](https://huggingface.co/Xenova/RTMO-s) | Single-stage multi-person | `640×640` | **68.6** | `39.6` / `19.9` / `10.5 MB` | **Apache-2.0** | Same as `RTMO-l`. |
| **1B** | [`onnx-community/yolo26x-pose-ONNX`](https://huggingface.co/onnx-community/yolo26x-pose-ONNX) | Single-stage multi-person, **NMS-free** | `640×640` | **71.7** *(mAP50: 91.0)* | `230.7` / `115.4` / `58.5 MB` | AGPL-3.0 | `AutoModel` + `AutoProcessor` (`model_type: "yolos"`). Needs ~15-line `[B, 300, 57]` decoder. |
| **1B-mid** | [`onnx-community/yolo26l-pose-ONNX`](https://huggingface.co/onnx-community/yolo26l-pose-ONNX) | Single-stage multi-person, **NMS-free** | `640×640` | **70.3** *(mAP50: 90.6)* | `104.2` / `52.1` / `26.8 MB` | AGPL-3.0 | Same as `yolo26x-pose-ONNX`. |
| **1B-med** | [`onnx-community/yolo26m-pose-ONNX`](https://huggingface.co/onnx-community/yolo26m-pose-ONNX) | Single-stage multi-person, **NMS-free** | `640×640` | **68.8** *(mAP50: 89.6)* | `86.5` / `43.3` / `22.2 MB` | AGPL-3.0 | Same as `yolo26x-pose-ONNX`. |
| **2 (drop-in)** | [`Xenova/yolov8x-pose-p6`](https://huggingface.co/Xenova/yolov8x-pose-p6) | Single-stage multi-person (P6 high-res) | **`1280×1280`** | **71.6** *(mAP50: 91.2)* | `397.8` / `199.0` / `100.7 MB` | AGPL-3.0 | **Zero-code drop-in** today (`[1, 56, 34000]`). Pure WebGPU ops. |
| **2 (drop-in)** | [`Xenova/yolov8x-pose`](https://huggingface.co/Xenova/yolov8x-pose) / [`yolov8l`](https://huggingface.co/Xenova/yolov8l-pose) / [`yolov8m`](https://huggingface.co/Xenova/yolov8m-pose) | Single-stage multi-person | `640×640` | **69.2** / **67.6** / **65.0** | `x`: `278`/`139`/`70`; `l`: `178`/`89`/`45`; `m`: `106`/`53`/`27 MB` | AGPL-3.0 | **Zero-code drop-in** today (`[1, 56, 8400]`). Pure WebGPU ops. |
| **3 (2-stage)** | [`onnx-community/vitpose-plus-base-ONNX`](https://huggingface.co/onnx-community/vitpose-plus-base-ONNX) | **Two-stage top-down** (ViT-B + MoE) | `256×192` / crop | **77.0** *(OCHuman: **82.6**)* | `501.9` / `251.1` / `139.8 MB` (`q4f16`: `78.1 MB`) | **Apache-2.0** | Native `AutoModelForPoseEstimation` (`VitPoseForPoseEstimation`). Needs Stage-1 detector + custom crop/heatmap decode. |
| **3 (2-stage)** | [`onnx-community/vitpose-base-simple`](https://huggingface.co/onnx-community/vitpose-base-simple) | **Two-stage top-down** (ViT-B simple head) | `256×192` / crop | **75.8** | `343.9` / `172.1` / `87.5 MB` (`q4f16`: `50.0 MB`) | **Apache-2.0** | Same as `vitpose-plus-base-ONNX`. |
| **3 (2-stage)** | [`onnx-community/vitpose-plus-small-ONNX`](https://huggingface.co/onnx-community/vitpose-plus-small-ONNX) | **Two-stage top-down** (ViT-S + MoE) | `256×192` / crop | **75.8** | `132.9` / `66.6` / `42.1 MB` (`q4f16`: `23.4 MB`) | **Apache-2.0** | Same as `vitpose-plus-base-ONNX`. |
| *Baseline* | [`Xenova/yolov8n-pose`](https://huggingface.co/Xenova/yolov8n-pose) | Single-stage multi-person | `640×640` | 50.4 | `13.5` / `6.8` / `3.8 MB` | AGPL-3.0 | Current default (`[1, 56, 8400]`). |

---

## 3. Detailed Architecture & Integration Specifications

### 3.1 Tier 1A: `Xenova/RTMO-l` / `Xenova/RTMO-m` / `Xenova/RTMO-s`

- **Why it fits hockey:** OpenMMLab's ONNX SDK releases for RTMO are trained on **`body7`** (COCO + CrowdPose + AI Challenger + MPII + Halpe + PoseTrack18 + sub-JHMDB). `RTMO-l` achieves **74.8 AP on COCO val2017** (+24.4 AP over `yolov8n-pose`) and **83.8 AP on CrowdPose**, specifically excelling when multiple players overlap in front of the net or along the boards. It is also **Apache-2.0** licensed (no AGPL-3.0 copyleft).
- **Verified ONNX graph contract:**
  - Processor config: `do_resize: true` (`640×640`; `416×416` for `RTMO-t`), `do_rescale: false`, `do_normalize: false` (uint8-range float32 input).
  - Input: `input: float32 [batch, 3, 640, 640]`.
  - Outputs:
    - `dets: float32 [batch, N, 5]` — `[x1, y1, x2, y2, box_score]` in resized input pixel coordinates.
    - `keypoints: float32 [batch, N, 17, 3]` — `[x, y, kp_score]` in resized input pixel coordinates, COCO-17 order.
- **Integration changes (`src/lib/inferenceStack.ts` & `src/lib/poseScoring.ts`):**
  1. `inferenceStack.ts` already inspects `session.model.sessions?.model.inputNames?.[0]` and binds `inputs.pixel_values` to `input`.
  2. Add an output branch before `outputTensor` extraction: when `outputs.dets && outputs.keypoints` are present, map each detection `i` with `box_score >= threshold` directly into `PoseDetection` by dividing box `(x1, y1, x2, y2)` and keypoint `(x, y)` by `(scaledWidth, scaledHeight)` to normalized `[0, 1]` coordinates (no external JS NMS required).
- **WebGPU caveat to benchmark:** The ONNX graph contains 43 op types including `NonMaxSuppression` (1 node), `TopK` (2), and `Where` (4). ONNX Runtime WebGPU partitions `NonMaxSuppression` to CPU/WASM; verify per-frame latency and `fp16` vs `fp32` numerical stability on Apple Silicon WebGPU before promoting to default.

### 3.2 Tier 1B: `onnx-community/yolo26{m,l,x}-pose-ONNX`

- **Why it fits hockey:** Ultralytics YOLO26 (uploaded Jan 2026 by Xenova to `onnx-community`) eliminates post-hoc NMS via a one-to-one end-to-end head. `yolo26l-pose` (`70.3 mAP50-95`, `52.1 MB` fp16) and `yolo26x-pose` (`71.7 mAP50-95`, `115.4 MB` fp16) outperform `yolov8x-pose` (`69.2 mAP50-95`, `139.2 MB` fp16) at smaller weight sizes and fewer FLOPs (`91.7B` / `202.3B` vs `263.2B`).
- **Verified ONNX graph contract:**
  - `config.json`: `"model_type": "yolos"`, `"transformers.js_config": { "dtype": "fp32" }`.
  - `preprocessor_config.json`: `YolosImageProcessor`, `640×640`, `do_rescale: true`, `do_normalize: false`.
  - Input: `pixel_values: float32 [batch_size, 3, 640, 640]`.
  - Output: `logits: float32 [batch_size, 300, 57]`.
  - Row layout (57 floats per candidate, sorted/filtered end-to-end):
    `[x1, y1, x2, y2, score, class_id, kp0_x, kp0_y, kp0_conf, ..., kp16_x, kp16_y, kp16_conf]` in `0..640` input pixel coordinates, COCO-17 order.
- **Critical compatibility guard:**
  - **Do not drop `yolo26*-pose-ONNX` into the unmodified pipeline.** Because `dims = [1, 300, 57]` has `dims[1] > dims[2]`, current `inferenceStack.ts` falls into the `else` branch and passes it to `postProcessYoloPoseOutput`, which interprets the row as 56-channel `[cx, cy, w, h, score, 51 kps]` — misreading `(x1, y1, x2, y2)` as center-width-height and shifting every keypoint channel by 1.
  - Add an explicit branch for `dims.length === 3 && dims[2] === 57` (e.g., `postProcessYolo26End2EndPoseOutput`): filter rows by `score >= confThreshold`, normalize `(x1, y1, x2, y2)` and `(kp_x, kp_y)` by `(scaledWidth, scaledHeight)` (guarding against already-normalized coordinates if `maxCoord <= 1.5`), and skip JS NMS.
- **WebGPU note:** Graph has 26 op types with **zero `NonMaxSuppression` ops** (`TopK: 2`, `Mod: 1`, `Resize: 2`). Because `config.json` specifies `"dtype": "fp32"`, test both `fp16` and `fp32` on WebGPU to ensure `Mod`/`TopK` and box/keypoint coordinates show no fp16 overflow or quantization drift (`fp32` is `86.5 MB` for `m`, `104.2 MB` for `l`, and `230.7 MB` for `x` — comfortably within M5 unified memory).

### 3.3 Tier 2: `Xenova/yolov8x-pose-p6` & `Xenova/yolov8{m,l,x}-pose` (Zero-Code Drop-In)

- **Why it fits hockey:** Immediate drop-in baseline upgrades with **zero code changes** to `inferenceStack.ts` or `poseScoring.ts`:
  - `inferenceStack.ts` already reads `numChannels = dims[1]`, `numAnchors = dims[2]`, and `(scaledWidth, scaledHeight)` dynamically from `reshaped_input_sizes` / `pixel_values.dims`.
  - Purest WebGPU operator profile (18 op types, no `NonMaxSuppression`, no `TopK`).
- **`Xenova/yolov8x-pose-p6` (`1280×1280`, `71.6 mAP50-95`):**
  - Uniquely useful for wide-angle ice hockey frames where skaters occupy a small fraction of the frame and `640×640` downsampling blurs helmet cages and eye-plane landmarks.
  - Cost: `199.0 MB` fp16 (`397.8 MB` fp32), `1066.4 GFLOPs`, `[1, 56, 34000]` output. Suitable for M5 WebGPU; too heavy for WASM fallback (keep a smaller model or `q8` fallback on WASM).

### 3.4 Tier 3: `onnx-community/vitpose-plus-base-ONNX` (Two-Stage Top-Down Refinement)

- **Why it fits hockey:** Plain ViT backbone + heatmap decoder yields the highest pose accuracy available in Transformers.js (**77.0 COCO val AP**, **82.6 OCHuman AP** under severe occlusion) and strongest eye/face/limb localization through helmet cages, visors, and overlapping players. **Apache-2.0** licensed.
- **Verified ONNX graph contract:**
  - Native `@huggingface/transformers@4.3.2` support via `AutoModelForPoseEstimation` (`VitPoseForPoseEstimation`).
  - Input: `pixel_values: float32 [batch_size, 3, 256, 192]` (ImageNet normalized).
  - Output: `heatmaps: float32 [batch_size, 17, 64, 48]`.
  - **Verified detail:** The `onnx-community/vitpose-plus-*-ONNX` exports bake `dataset_index = 0` (COCO) directly into the ONNX graph — `dataset_index` is **not** a graph input.
  - WebGPU profile: 22 op types, **zero** tricky ops (no NMS/TopK/Where/Resize).
- **Avoid `onnx-community/vitpose-plus-huge-ONNX`:**
  - `onnx/model_fp16.onnx` is **0 bytes** (broken/empty upload).
  - `onnx/model.onnx` + `onnx/model.onnx_data` is **3.60 GB** fp32 (exceeds typical browser WebGPU buffer/memory limits). Only `model_q4f16.onnx` (`518.7 MB`) and `model_int8.onnx` (`922.4 MB`) are usable.
  - `onnx-community/vitpose-plus-large-ONNX` does not exist on Hugging Face.
- **Bypass `VitPoseImageProcessor` in `@huggingface/transformers@4.3.2`:**
  - Source inspection of `@huggingface/transformers@4.3.2` confirms `VitPoseImageProcessor` does **not** implement `boxes` cropping (`do_affine_transform` is unimplemented; it resizes the full image to `256×192`).
  - Its `post_process_pose_estimation(outputs, boxes)` uses a naive global weighted center-of-mass over the entire heatmap and omits adding the `(bbox.x, bbox.y)` origin offset.
  - **Required implementation for two-stage mode:**
    1. **Stage 1 (Person boxes):** Either reuse a fast single-stage pose model (e.g., `RTMO-s` / `yolo26s-pose`) and refine only the primary/top-3 skaters, OR pair with a native `@huggingface/transformers@4.3.2` `AutoModelForObjectDetection` person detector:
       - [`onnx-community/rfdetr_medium-ONNX`](https://huggingface.co/onnx-community/rfdetr_medium-ONNX) (`60.9 MB` fp16, Apache-2.0) or [`rfdetr_small-ONNX`](https://huggingface.co/onnx-community/rfdetr_small-ONNX) (`57.7 MB` fp16)
       - [`onnx-community/dfine_m_obj2coco-ONNX`](https://huggingface.co/onnx-community/dfine_m_obj2coco-ONNX) (`39.6 MB` fp16) or [`dfine_l_obj2coco_e25-ONNX`](https://huggingface.co/onnx-community/dfine_l_obj2coco_e25-ONNX) (`63.1 MB` fp16)
       - [`onnx-community/rtdetr_v2_r50vd-ONNX`](https://huggingface.co/onnx-community/rtdetr_v2_r50vd-ONNX) (`86.5 MB` fp16)
    2. **Crop & pad:** Expand each person box by ~`1.25×` and adjust to a `3:4` (`192:256`) aspect ratio using the existing `cropRawImageNormalized` helper in `src/lib/inferenceStack.ts`, then resize to `192×256` and ImageNet-normalize.
    3. **Heatmap decode:** For each of the 17 `[64, 48]` heatmaps, find the `argmax` peak `(px, py)` and score `val`, apply a subpixel `±1` neighbor offset (standard quarter-pixel shift toward the second-highest neighbor or 3×3 local softmax), and map `(px / 48, py / 64)` back through the crop box to full-image normalized `[0, 1]` coordinates.

---

## 4. Checked & Ruled-Out Candidates

| Model Family | Verified Status on Hugging Face | Reason Ruled Out |
|---|---|---|
| **YOLO11-pose / YOLO12-pose** | Only vendor/NPU raw ONNX (e.g., `mobilint/YOLO11{s,m,l,x}-pose`) without `config.json` / `preprocessor_config.json`; no `onnx-community` or `Xenova` exports. | Superseded by `onnx-community/yolo26{n,s,m,l,x}-pose-ONNX` (higher COCO AP, NMS-free, Transformers.js configs). |
| **Sapiens / Sapiens2 (`facebook/sapiens2-pose-*`)** | `onnx-community` exported only `sapiens-depth`, `sapiens-normal`, and `sapiens-seg` — no `sapiens-pose`. Community ONNX repos (`barakplasma/sapiens2-onnx`, `WeReCooking/sapiens2-onnx`) lack Transformers.js configs. | No Transformers.js ONNX pose packaging; 0.3B–1B+ top-down models are oversized for browser throughput. |
| **RTMPose / DWPose** (`bukuroo/RTMPose-ONNX`, `bukuroo/DWPose-ONNX`, `sentientsai/rtmpose-m-body7-256x192`) | Raw SimCC `.onnx` weights only; no `config.json` / `preprocessor_config.json`. | Requires raw `onnxruntime-web`, custom SimCC decoding, and a Stage-1 detector; `Xenova/RTMO-l` delivers equivalent accuracy in single-stage Transformers.js format. |
| **RF-DETR-pose** (`LibreYOLO/LibreRFDETRx-pose`) | Early-access preview; single `144.8 MB` raw `.onnx` without Transformers.js configs. | Unstable preview interface and lacks Transformers.js packaging. |
| **DEIM / DEIMv2** | Detection-only or niche `wholebody34` raw ONNX repos; no `onnx-community` COCO human pose exports. | No verified COCO-17 pose model ready for Transformers.js. |
| **MoveNet** (`onnx-community/movenet-lightning-web`) | `4.7 MB` fp16, single-person only. | Smaller and less accurate than current `yolov8n-pose`; unsuitable for multi-player hockey scenes. |

---

## 5. Recommended Rollout & Validation Plan

### Phase 1 — Zero-Code Benchmark (Control vs Drop-In)
- Test [`Xenova/yolov8x-pose-p6`](https://huggingface.co/Xenova/yolov8x-pose-p6) (M5 WebGPU) and [`Xenova/yolov8m-pose`](https://huggingface.co/Xenova/yolov8m-pose) (general browser) against `Xenova/yolov8n-pose` on a held-out sample of hockey bursts (wide-rink, net-front scrum, goalie butterfly, caged portrait).
- Measure: per-frame latency (ms), WebGPU memory residency, missed-skater rate, primary-subject stability, and eye/helmet sharpness localization (`evaluatePlayerSharpnessOnRgba`).

### Phase 2 — Add Single-Stage Decoders (~35 lines total in `src/lib/inferenceStack.ts` & `src/lib/poseScoring.ts`)
- Add two clean, unit-tested decoder functions:
  1. `postProcessYolo26End2EndPoseOutput` for `[B, 300, 57]` outputs (`onnx-community/yolo26{m,l,x}-pose-ONNX`).
  2. `postProcessRtmoPoseOutput` for `{ dets, keypoints }` outputs (`Xenova/RTMO-{s,m,l}`).
- Benchmark **`onnx-community/yolo26l-pose-ONNX` / `yolo26x-pose-ONNX`** vs **`Xenova/RTMO-l` / `RTMO-m`** on WebGPU (`fp16` and `fp32`) and WASM (`q8`) across the same hockey benchmark set.
- Pick the single-stage winner as the new WebGPU default (keep a lighter model such as `RTMO-s` or `yolo26s-pose-ONNX` for WASM fallback, and keep `Xenova/yolov8n-pose` selectable as control/rollback).

### Phase 3 — Optional High-Accuracy Two-Stage Refinement (M5 / Fast WebGPU)
- If Phase 2 still exhibits noisy eye/head/stick-arm keypoints through goalie masks, player cages, or heavy net-front occlusion, add an opt-in Stage-2 refinement pass using **`onnx-community/vitpose-plus-base-ONNX`** (`fp16` `251.1 MB` or `q4f16` `78.1 MB`) applied only to the primary (or top-3) skaters detected by Stage 1, using custom padded 3:4 cropping and argmax + subpixel heatmap decoding.

---

## 6. Implementation Status & Empirical M5 GPU Findings

All three phases above are now implemented and integrated into the default Layer 2 pipeline (see [Pipeline & Evaluation Spec](pipeline-and-eval.md) and `scripts/eval-pose-models.mjs`).

### 6.1 Empirical Findings & Production Fixes

1. **`onnx-community/yolo26*-pose-ONNX` keypoint confidence bug:** Verified live outputs for `[1, 300, 57]` contain normalized `[0..1]` boxes and keypoint confidences divided by `640` (`maxKc ≈ 0.00156`). `postProcessYolo26End2EndPoseOutput` detects and rescales `1/640` confidences automatically so YOLO26 models remain accurately selectable.
2. **Naive ViTPose back-of-helmet eye hallucination:** On 120 stratified hockey game photos, `Xenova/RTMO-l` / `RTMO-m` accurately emitted `0.00–0.02` visibility on occluded backs of helmets (`49–52/120` `away`), whereas ViTPose's Gaussian heatmaps emitted `0.42–0.93` peaks on the same occluded faces, dropping `away` to `4/120` and inflating `eyesVisible` from `44%` to `78%`.
   - **Fix (`FRONT_FACE_VISIBILITY_FLOOR = 0.12` in `src/lib/vitposeRefinement.ts`):** `mergeRefinedKeypoints` preserves Stage-1's occluded keypoints for indices `0..2` (`nose`, `left_eye`, `right_eye`) whenever `orig.score < 0.12`, while adopting ViTPose's subpixel peaks for all 12 body joints (`5..16`), ears (`3..4`), and visible front-face points (`orig.score >= 0.12`).
3. **WebGPU `fp16` parity:** Benchmarked `fp16`, `fp32`, and `q8` on `Xenova/RTMO-{s,m,l}` and `onnx-community/yolo26l-pose-ONNX`; `fp16` matched `fp32` within `0.1` points with zero `NaN`s or overflow. `loadVisionSessionOnce` now tries WebGPU `fp16` → WebGPU `fp32` before falling back to WASM.
4. **Shipped GPU-first default (`DEFAULT_PIPELINE_CONFIG`):**
   - `poseModelId: "Xenova/RTMO-l"` (Apache-2.0)
   - `poseRefinementModelId: "onnx-community/vitpose-plus-base-ONNX"` (Apache-2.0, `maxDetections: 2`, `gpuOnly: true` so WASM-only devices skip Stage-2 cleanly; unloaded on stage transitions via `unloadVitPoseRefinementSession()`).

### 6.2 Empirical 120-Photo Apple Silicon M5 Benchmark

Stratified sample of 120 real hockey game keepers (`<= 1024 px`, evaluated with production `evaluatePoseAndFraming` + `evaluatePlayerSharpnessOnRgba`):

| Configuration | License | Players / Frame | Visible Body KPs | `eyesVisible` | Facing `away` | Median Sharpness | Median Movement | Action-Pose Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Xenova/yolov8n-pose` *(old baseline)* | AGPL-3.0 | `3.17` | `10.88` | `56.7%` *(inflated)* | `24` | `77.8` | `38.9` | `45.0%` |
| `Xenova/RTMO-l` *(Stage 1 only)* | Apache-2.0 | `4.12` | `10.47` | `47.5%` | `52` | `79.2` | `61.5` | `55.0%` |
| **`Xenova/RTMO-l` + calibrated `vitpose-plus-base-ONNX`** *(shipped default)* | **Apache-2.0** | **`4.12`** | **`10.74`** | **`48.3%`** | **`51`** | **`78.0`** | **`62.9`** | **`61.7%`** |
| `onnx-community/yolo26x-pose-ONNX` + calibrated `vitpose-plus-base-ONNX` | AGPL-3.0 | `3.60` | `10.66` | `46.7%` | `47` | `77.9` | `60.7` | `52.5%` |

