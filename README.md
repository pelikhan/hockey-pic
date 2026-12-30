# Hockey Pic Studio

Browser-sandboxed **WebGPU + File System Access API** culling and ranking studio for youth ice hockey photography (calibrated on real **Sno-King Jr. Thunderbirds 14UAA Girls & 18UC Boys** games shot on Canon EOS 7D Mark II cameras and culled on an Apple Silicon MacBook Pro M5 24 GB).

Hosted statically on **GitHub Pages** and executed 100% locally inside **Google Chrome or Microsoft Edge**. Photos and roster names never leave your Mac.

## Platform Requirements & Origin Isolation

- **Google Chrome or Microsoft Edge (124+)**: Enforced at startup via the built-in capability gate, which verifies **File System Access API** (`window.showDirectoryPicker`), **WebGPU** (`navigator.gpu` + adapter inspection), **Web Workers**, **OffscreenCanvas**, and **IndexedDB** before opening the culling studio.
- **All-Worker Architecture (60 fps UI)**: Every heavy stage runs off the UI main thread:
  - **`MetricsWorkerPool`** (parallel Dedicated Web Workers + `OffscreenCanvas`): Canon EXIF parsing, fingerprinting, oriented 768 px/320 px preview rendering, subject sharpness, exposure, motion, and 64-bit `dHash`.
  - **`InferenceWorker`** (serialized WebGPU Web Worker + `OffscreenCanvas`): YOLOv8n-pose, SigLIP-2 zero-shot scoring, and Qwen3-VL-2B / local loopback VLM inference.
  - **`ComputeWorker`** (Dedicated Web Worker): 14,000+ file SD card directory scanning, burst deduplication, live portfolio scoring/re-ranking (with latest-wins coalescing while dragging sliders), and full-resolution lossless JPEG APP1 XMP write-back to Finder.
- **GitHub Pages Shared-Origin Storage Safety**: Because all repositories published under `https://<owner>.github.io/<repo>/` share one browser origin, every IndexedDB database name and `localStorage` key is prefixed with the repository namespace (e.g., `pelikhan__hockey-pic:idb:...` on GitHub Pages, `hockey-pic:idb:...` locally) so studio checkpoints never collide with other sites on the same GitHub Pages account.
- **Real Canon `EOS_DIGITAL` Card Compatibility**: Empirically calibrated against multi-game Canon EOS 7D Mark II SD cards (`14,112` frames spanning `DCIM/100EOS7D`..`102EOS7D` at 10 fps, `f/2.8`, `1/1000s`, `ISO 2000–2500`, `70–200mm`): automatic multi-game session splitting across camera `9999 → 0001` rollovers, `minSharpnessGate = 36`, `burstHashSplitDistance = 28`, empty dasher-board/QR-code suppression, and automatic skipping of macOS AppleDouble (`._*`) resource forks and `EOSMISC/*.CTG` catalogs.

## Why a Layered Browser Pipeline?

A single hockey game shot at 15–30 fps on a Canon mirrorless/DSLR camera produces **4,000 to 8,000 frames** (100–250 GB on a removable microSD/SD card). Running a vision-language model or full RAW demosaic on every file is prohibitively slow and wastes I/O on out-of-focus frames and near-identical burst duplicates.

Hockey Pic Studio runs a **5-layer funnel** engineered for removable SD card throughput and a 24 GB unified memory budget:

```mermaid
flowchart LR
  SD["Layer 0\nCanon SD Card\nBlob.slice() EXIF & Preview\nRAW+JPG Pairing"] --> L1["Layer 1 (Web Workers)\nSubject Sharpness Gate\nIce Exposure & Panning\n64-bit dHash Burst Split"]
  L1 --> L2["Layer 2 (WebGPU)\nYOLOv8n-Pose\nFace/Eye Visibility\nStride Kinematics & Framing"]
  L2 --> L3["Layer 3 (WebGPU / Local VLM)\nSigLIP-2 Zero-Shot Aesthetics\nQwen3-VL-2B Jersey & Action\nTargeted Roster Recovery"]
  L3 --> L4["Layer 4 (Optimizer)\nRank All 4k–8k Photos\nExtract ~200 Game Picks\n>=1 (Target >=2) per Player"]
  L4 --> F["macOS Finder Write-Back\nLossless JPEG APP1 XMP\nRank-Sorted Filenames\nBy-Player Folders"]
```

### Layer Breakdown

1. **Layer 0 — Zero-Copy Canon Container & SD Scanner (`File.slice()`)**
   - Opens your Canon removable drive (`DCIM/100CANON`, etc.) or local folder via Chrome's `window.showDirectoryPicker()`.
   - Skips macOS AppleDouble resource forks (`._*`, `.DS_Store`, `.Spotlight-V100`).
   - Pairs `IMG_xxxx.CR3`/`.CR2` + `IMG_xxxx.JPG` into one logical photo asset.
   - For standalone Canon `.CR3` (ISOBMFF `moov`/`CMT1`/`CMT2` + `PRVW`) and `.CR2` (TIFF IFD0), slices **only** the box headers and camera-rendered embedded JPEG preview (~1–2 MB instead of 35 MB per RAW), cutting removable microSD read volume by >90%.
   - Uses an 8 KB head/tail slice fingerprint + IndexedDB checkpointing so interrupted 8,000-photo runs resume instantaneously.

2. **Layer 1 — Parallel Web Worker Technical Gate & Burst Sub-Clustering**
   - Evaluates **ice-rink-tuned sharpness** on an $8 \times 8$ tile grid (separating high-contrast/saturated skaters from bright white rink ice so back-focused boards don't fool global sharpness and white ice isn't penalized as overexposed).
   - Rejects blurry frames below the configurable sharpness gate while keeping deterministic ranks across all 4,000–8,000 photos.
   - Measures **optical movement cues** (subject-to-background panning blur ratio, ice-spray highlights, shutter speed prior).
   - Computes a 64-bit perceptual `dHash` to split camera bursts when panning to a new player and advances the sharpest distinct frames per sub-burst.

3. **Layer 2 — WebGPU Pose, Eyes, Movement & Cinematographic Framing (`Xenova/yolov8n-pose`)**
   - **Face Facing & Eyes Visible**: Scores frontal symmetry and confidence of `left_eye`, `right_eye`, and `nose` vs. `ears` (heavily penalizing back-of-helmet frames) plus local pixel focus inside the helmet cage/visor eye box.
   - **Movement Kinematics**: Measures knee flexion crouch, skating stride ankle spread, forward/lateral torso lean, and shooting/stickhandling arm extension.
   - **Whole Body or Cinematographic Angles**: Rewards clean head-to-skate **whole-body** framing and tight **portrait close-ups** with shallow depth of field while penalizing awkward shin-chopped crops and distant wide clutter.

4. **Layer 3 — WebGPU Semantic Reranking & Roster Jersey Identification**
   - **Stage 3A (`onnx-community/siglip2-base-patch16-256-ONNX`)**: Fast WebGPU zero-shot scoring for hockey action intensity, close-up eye/portrait impact, and clean framing.
   - **Stage 3B (`onnx-community/Qwen3-VL-2B-Instruct-ONNX` `q4f16` on WebGPU, or optional local `oMLX`/`Ollama` loopback)**: Reads visible team colors and jersey numbers using high-resolution player torso/sleeve crops, classifies hockey actions (`skating`, `shooting`, `goalie_save`, `celebration`, `portrait`, etc.), and runs a **Targeted Roster Recovery Pass** to find underrepresented roster players.
   - **Privacy by Design**: Players are matched strictly by **team + jersey number** against your local `roster.csv` — never by biometric facial recognition.

5. **Layer 4 — Global Ranking & Constrained 200-Photo Player-Quota Optimizer**
   - Ranks **every** photo in the game (`1..N`) with live-adjustable sliders (re-ranking 8,000 photos in `<20 ms`).
   - Extracts **200 photos per game** (configurable):
     - **Pass 1**: Guarantees at least **1 non-blurry photo** per identified target-team player (rarest players allocated first).
     - **Pass 2**: Targets **2+ burst-distinct photos** per player with framing complementarity (e.g., pairing a full-body skating stride with a close-up portrait).
     - **Pass 3**: Fills remaining slots up to 200 by top score with burst spacing, soft per-player diminishing returns, and game-period diversity.

## macOS Finder Integration (File System Access Write-Back)

Hockey Pic Studio loads, losslessly tags, and writes photos back to a local folder using Chrome's File System Access API so you can do final sorting and review right in **macOS Finder**:

- **Zero-Generation-Loss JPEG XMP Injection**: Injects an Adobe/Spotlight `APP1` XMP packet (`xmp:Rating` 1–5, `xmp:Label`, `dc:description`, and `dc:subject` keywords for Player Name, `#Jersey`, Team, Action, Framing, and Rank) directly into the JPEG container without re-encoding image pixels. Searchable in **macOS Finder / Spotlight** and **Preview (`⌘I`)**, and compatible with **Lightroom**, **Photo Mechanic**, and **Apple Photos**.
- **Finder Sort-by-Name Prefixes**: Writes rank-prefixed filenames such as `R0001_S96_#14-Claire-Tremblay_portrait_IMG_4821.jpg` so Finder's default alphabetical sort displays photos in exact quality rank order (`#1` → `#200`).
- **`02_By-Player/` Finder Subfolders**: Automatically organizes player copies into `#01_Chloe-Lindqvist/`, `#14_Claire-Tremblay/`, etc., sorted best-score-first.
- **Four Write-Back Modes**:
  1. **Organized Local Folder** (`01_Top-200_Ranked/` + `02_By-Player/` + `ranked-manifest.csv`)
  2. **Flat Ranked Folder** (`R0001_S96_...jpg` in one directory)
  3. **Subfolders Inside Opened Folder** (writes `Selected-Top-200/` + `By-Player/` back into your opened local folder)
  4. **Modify & Rename In-Place** (losslessly injects XMP tags and prefixes `[R0001_S96_#14]_` directly on files in a local working folder, idempotently updating prefixes on re-runs)

## Quick Start

### Use on GitHub Pages (Zero Install)

1. Open the deployed GitHub Pages site in **Google Chrome or Microsoft Edge 124+** (designed for macOS, not required; Apple Silicon M-series recommended; WebGPU enabled by default).
2. Click **Roster** to paste or upload your team's `roster.csv` — or copy-paste a tab-separated roster table directly from Sprocket Sports for [Sno-King 14UAA Girls](https://snokinghockey.sprocketsports.com/team/100318/program/20027/overview?navigationTeamID=29834) or [Sno-King 18UC Boys](https://snokinghockey.sprocketsports.com/team/62931/program/15064/overview?navigationTeamID=29863) (both share Dark Navy, Kelly Green, White, and Grey/Silver Sno-King Jr. Thunderbirds jerseys with black wire helmet cages; see [`roster.example.csv`](roster.example.csv)).
3. Insert your Canon microSD/SD card (e.g., `/Volumes/EOS_DIGITAL`) or choose a local game folder and click **Open Folder / Canon SD Card**, then select the game session you want to rank.
4. Review the automated Top 200 in the culling grid or Loupe (`←`/`→` navigate, `P` pick, `X` reject, `1`–`5` stars, **Zoom to Eyes**), then click **Write to Finder Folder**.

### Local Development & CI

```bash
npm install
npm run dev        # Start local Vite dev server
npm run lint       # Run flat ESLint checks across src/ and tests/
npm run typecheck  # Strict TypeScript check
npm run test:fast  # Fast deterministic PR unit test suite
npm run test:full  # Full test suite (unit + integration + EOS_DIGITAL read-only checks)
npm run build      # Build static GitHub Pages bundle in dist/
```

Pull requests run the fast lint, typecheck, `test:fast`, and build workflow; pushes to `main` run the full test suite before deploying `./dist` to GitHub Pages. All workflow files are SHA-pinned with least-privilege permissions and validated clean with `actionlint` and `zizmor`.

### Optional Hybrid Local VLM (`oMLX` / `Ollama`)

By default, all inference runs inside Chrome via WebGPU. If you also run a larger local VLM on your Mac (such as [oMLX](https://github.com/jundot/omlx) at `http://127.0.0.1:8000/v1` or Ollama at `http://127.0.0.1:11434/v1` with CORS enabled for your origin), switch **Inference Stack** to **Hybrid WebGPU + Local oMLX**. Non-loopback URLs are rejected so photos never leave `localhost`.