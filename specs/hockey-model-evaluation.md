# Hockey-specific model evaluation

**Status:** Hardware benchmark complete for 10 of 16 candidates. No model is recommended for production ranking. See the [candidate manifest](../evaluation/hockey-models.json) for pinned revisions, SHA-256 hashes, licenses and tensor contracts, and the [evaluation commands](../scripts/README.md#hockey-specific-model-evaluation) to reproduce the run.

## Candidate inventory

**Verified** means measured on Apple M5 Pro (Metal), macOS 27.3.1, Chrome 159.0.8154.113, and ONNX Runtime Web `1.31.0-dev.20260914-8d85527a0`. CPU fallback was disabled and node placement and GPU dispatches confirmed that every graph operator ran on WebGPU. Warm latency is p50 / p95 over 20 batch-1 FP32 runs on deterministic synthetic tensors. The WASM control used four threads. Timings include output readback but not photo decoding, preprocessing, or model-specific post-processing. Model sizes are decimal MB for the tested ONNX graphs.

| Model | WebGPU | ONNX MB | WebGPU p50 / p95 (ms) | WASM p50 / p95 (ms) | Potential use in RinkRank |
|---|---|---:|---:|---:|---|
| Hockey-Vision puck (`new_nano_puck.pt`) | Verified before TopK | 9.76 | 14.4 / 16.6 | 32.3 / 35.1 | Search original-resolution crops near the net or shooter for a visible puck. Use it as evidence for the best frame in a burst, not as proof of a goal or puck flight. |
| Hockey-Vision player (`new_player_model.pt`) | Verified before TopK | 9.77 | 15.1 / 17.4 | 32.3 / 34.1 | Match role boxes to existing poses so an official does not win primary-subject selection and a goalie can remain a secondary subject. Treat team labels as relative, not roster IDs. |
| Hockey-Vision digits (`new_nums.pt`) | Verified before TopK | 9.77 | 15.1 / 18.2 | 32.8 / 33.9 | Detect individual digits in pose-guided torso crops; compare grouped reads across sharp frames of the same tracklet. A partial read is not an identity. |
| Hockey-Vision rink (`new_rink_model.pt`) | Verified before TopK | 9.77 | 15.9 / 18.9 | 33.5 / 38.9 | Use goal-post and rink-marking boxes as panoramic crop anchors and camera-motion cues. These are boxes, not calibrated landmarks. |
| Hockey-Vision faceoff dots (`new_dots.pt`) | Verified before TopK | 9.76 | 15.6 / 18.1 | 34.4 / 44.4 | Supplement rink calibration when enough dots can be associated across frames. Fall back to image-motion estimates on partial views. |
| JerseyNet | Verified, published ONNX | 18.60 | 9.0 / 13.5 | 63.2 / 64.7 | Locate number regions inside original-resolution player crops and send only promising regions to a recognizer. It does not read digits. |
| OSNet-AIN x1.0 (MSMT17) | Verified; WASM faster at batch 1 | 8.74 | 19.4 / 20.8 | 13.5 / 15.2 | Aggregate embeddings from sharp player crops for within-burst association. Compare false merges and splits against SigLIP-2 on the same tracklets. |
| OSNet SportsMOT | Not tested; checkpoint unverified | — | — | — | Sports-trained challenger to general OSNet if the exact artifact and its rights can be verified. |
| HockeyOrient | Verified; WASM faster at batch 1 | 2.92 | 5.6 / 6.0 | 3.3 / 3.7 | Compare eight-way orientation against pose cues for jersey readability, player association and shooter-goalie framing. Orientation is not an action label. |
| HockeyAI | Verified | 103.60 | 27.7 / 29.4 | 401.7 / 409.2 | Test whether one larger role, goal and puck detector recovers misses from the compact detectors. Measure each capability separately. |
| HockeyRink | Verified | 185.92 | 57.1 / 64.1 | 957.0 / 1019.9 | Use 56 landmarks for image-to-rink geometry and pan compensation where enough landmarks are visible. Compare with lighter rink detections and existing image motion. |
| Highlight classifier: MobileNetV3 | Not tested; checkpoint unverified | — | — | — | Lightweight challenger to SigLIP-2 for scene or camera-view classification, not action recognition. |
| Highlight classifier: ResNet | Not tested; checkpoint unverified | — | — | — | Alternative framing baseline if a verified checkpoint becomes available. |
| Highlight classifier: EfficientNet | Not tested; checkpoint unverified | — | — | — | Alternative framing baseline if a verified checkpoint becomes available. |
| Highlight classifier: ConvNeXt | Not tested; checkpoint unverified | — | — | — | Compare only if lighter camera-view classifiers leave measurable framing errors. |
| Highlight classifier: ViT | Not tested; checkpoint unverified | — | — | — | Compare only if lighter camera-view classifiers leave measurable framing errors. |

## Export and runtime constraints

- **Hockey-Vision:** All five checkpoints use YOLO26n. The standard graph with in-graph TopK required CPU placement and failed the row-by-row parity check. Exporting the same one-to-one head before TopK passed native raw tensor parity and moved all 219 optimized nodes in each graph to WebGPU. Validate a shared JavaScript candidate selector and coordinate conversion against native detections before measuring end-to-end performance.
- **Parity:** All ten tested graphs passed WebGPU-versus-WASM raw tensor parity (`atol=1e-3`, `rtol=1e-4`). Nine also passed local native-versus-ONNX parity; JerseyNet's matching native checkpoint was not located. OSNet was the only tested graph with dynamic batch; batch 2 ran on both providers.
- **Unmeasured:** Real-photo accuracy, decoder cost, CPU/GPU allocation, VRAM reclamation and quantization. Reload timing does not prove memory was reclaimed. These results apply to the tested graph and hardware, not other browsers or devices.

## Local evaluation and rollout

1. Start with JerseyNet and Hockey-Vision digits on matching original-resolution, pose-guided crops. Compare with the existing crop-only baseline for readable-number recall, exact-read accuracy, abstentions and recognition calls per photo.
2. Compare compact puck and player detectors with existing pose, stripe and motion cues. Measure visible-puck recall and false positives, role precision, and wrongful suppression of skaters or goalies. Evaluate full views and native-resolution crops separately. Test HockeyAI only where the compact models leave measurable misses.
3. Check whether rink models improve pan compensation or panoramic crop acceptance, including partial rinks. Compare OSNet with SigLIP-2 on the same tracklets and HockeyOrient with pose-derived orientation; use WASM as a control rather than assuming the GPU is faster.

Keep images and annotations local and hold out whole Canon games. Use the [ranking evaluation plan](../docs/hockey-ranking-plan.md#success-means-more-keepers-not-more-detections) to judge blind keeper yield, burst choice and confirmed coverage, not just detector metrics. Start in shadow evaluation with existing crops and poses, one optional inference session at a time, and keep missing evidence neutral. No model enters default ranking without a held-out improvement in selections or operator effort, acceptable end-to-end cost, and resolved license and dataset rights.
