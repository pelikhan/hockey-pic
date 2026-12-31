# Hockey Pic Studio

Browser-sandboxed **WebGPU + File System Access API** culling and ranking studio for youth ice hockey photography (calibrated on real **Sno-King Jr. Thunderbirds 14UAA Girls & 18UC Boys** games shot on Canon EOS 7D Mark II cameras and culled on an Apple Silicon MacBook Pro M5 24 GB).

Hosted statically on **GitHub Pages** and executed 100% locally inside **Google Chrome or Microsoft Edge**. Your photos and roster edits never leave your computer. The team rosters in [`rosters/`](rosters) are part of the published site, so anyone who can open the site can read them.

## Platform Requirements & Origin Isolation

- **Google Chrome or Microsoft Edge (124+)**: Enforced at startup via the built-in capability gate, which verifies **File System Access API** (`window.showDirectoryPicker`), **WebGPU** (`navigator.gpu` + adapter inspection), **Web Workers**, **OffscreenCanvas**, and **IndexedDB** before opening the culling studio.
- **All-Worker Architecture (60 fps UI)**: Every heavy stage runs off the UI main thread:
  - **`MetricsWorkerPool`** (parallel Dedicated Web Workers + `OffscreenCanvas`): Canon EXIF parsing, fingerprinting, oriented 768 px/320 px preview rendering, subject sharpness, exposure, motion, and 64-bit `dHash`.
  - **`InferenceWorker`** (serialized WebGPU Web Worker + `OffscreenCanvas`): YOLOv8n-pose, SigLIP-2 zero-shot scoring, and Qwen3-VL-2B in-browser WebGPU VLM inference.
  - **`ComputeWorker`** (Dedicated Web Worker): 14,000+ file SD card directory scanning, burst deduplication, live portfolio scoring/re-ranking (with latest-wins coalescing while dragging sliders), and full-resolution saving of XMP metadata into the original JPEGs.
- **GitHub Pages Shared-Origin Storage Safety**: Because all repositories published under `https://<owner>.github.io/<repo>/` share one browser origin, every IndexedDB database name and `localStorage` key is prefixed with the repository namespace (e.g., `pelikhan__hockey-pic:idb:...` on GitHub Pages, `hockey-pic:idb:...` locally) so studio checkpoints never collide with other sites on the same GitHub Pages account.
- **Real Canon `EOS_DIGITAL` Card Compatibility**: Empirically calibrated against multi-game Canon EOS 7D Mark II SD cards (`14,112` frames spanning `DCIM/100EOS7D`..`102EOS7D` at 10 fps, `f/2.8`, `1/1000s`, `ISO 2000–2500`, `70–200mm`): automatic multi-game session splitting across camera `9999 → 0001` rollovers, `minSharpnessGate = 36`, `burstHashSplitDistance = 28`, empty dasher-board/QR-code suppression, and automatic skipping of macOS AppleDouble (`._*`) resource forks and `EOSMISC/*.CTG` catalogs.

## Why a Layered Browser Pipeline?

A single hockey game shot at 15–30 fps on a Canon mirrorless/DSLR camera produces **4,000 to 8,000 frames** (100–250 GB on a removable microSD/SD card). Running a vision-language model or full RAW demosaic on every file is prohibitively slow and wastes I/O on out-of-focus frames and near-identical burst duplicates.

Hockey Pic Studio runs a **5-layer funnel** engineered for removable SD card throughput and a 24 GB unified memory budget:

```mermaid
flowchart LR
  SD["Layer 0\nCanon SD Card\nBlob.slice() EXIF & Preview\nRAW+JPG Pairing"] --> L1["Layer 1 (Web Workers)\nSubject Sharpness Gate\nIce Exposure & Panning\n64-bit dHash Burst Split"]
  L1 --> L2["Layer 2 (WebGPU)\nYOLOv8n-Pose\nFace/Eye Visibility\nStride Kinematics & Framing"]
  L2 --> L3["Layer 3 (WebGPU)\nSigLIP-2 Zero-Shot Aesthetics\nQwen3-VL-2B Jersey & Action\nTargeted Roster Recovery"]
  L3 --> L4["Layer 4 (Optimizer)\nRank All 4k–8k Photos\nExtract ~200 Game Picks\n>=1 (Target >=2) per Player"]
  L4 --> F["Save to Folder\nRatings, Players & Rank\nin the Original JPEGs"]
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
   - **Jersey Color**: Compares the main player's torso with the ice to tell white jerseys from colored ones. Unclear jerseys are left undecided.
   - **Whole Body or Cinematographic Angles**: Rewards clean head-to-skate **whole-body** framing and tight **portrait close-ups** with shallow depth of field while penalizing awkward shin-chopped crops and distant wide clutter.

4. **Layer 3 — WebGPU Semantic Reranking & Roster Jersey Identification**
   - **Stage 3A (`onnx-community/siglip2-base-patch16-256-ONNX`)**: Fast WebGPU zero-shot scoring for hockey action intensity, close-up eye/portrait impact, and clean framing.
   - **Stage 3B (`onnx-community/Qwen3-VL-2B-Instruct-ONNX` `q4f16` on WebGPU)**: Reads visible team colors and jersey numbers using high-resolution player torso/sleeve crops, classifies hockey actions (`skating`, `shooting`, `goalie_save`, `celebration`, `portrait`, etc.), and runs a **Targeted Roster Recovery Pass** to find underrepresented roster players.
   - **Our Jerseys**: When the operator sets what the team wears, the measured jersey decides the main player's team. The slow vision model then checks our own players first, and opponents are the last choice for the selection.
   - **Privacy by Design**: Players are matched strictly by **team + jersey number** against the selected team's roster — never by biometric facial recognition.

5. **Layer 4 — Global Ranking & Constrained 200-Photo Player-Quota Optimizer**
   - Ranks **every** photo in the game (`1..N`) with live-adjustable sliders (re-ranking 8,000 photos in `<20 ms`).
   - **Player sharpness** weights focus on the detected player (29% by default). **Frame sharpness** weights the initial Layer 1 estimate (7%). Until player focus is measured, both use the frame estimate. Existing sharpness settings split roughly 80:20 without changing the total weight. Neither slider changes the blur gate.
   - Extracts **200 photos per game** (configurable):
     - **Pass 1**: Reserves the minimum number of **portraits** and **whole-body photos** for each identified target-team player (1 each by default, set separately under **Portfolio quotas**). Every player gets a first photo before anyone gets a second, starting with the players who have the fewest photos. If a player has no photo of one kind, another photo of that player is used.
     - **Pass 2**: Targets **2+ burst-distinct photos** per player with framing complementarity (e.g., pairing a full-body skating stride with a close-up portrait).
     - **Pass 3**: Fills remaining slots up to 200 by top score with burst spacing, soft per-player diminishing returns, and game-period diversity.

## Save to Folder

**Save to Folder** (`⌘E`) writes the results into the metadata of the original JPEGs. There is no dialog: a progress bar shows each file, you can stop at any time, and you can keep choosing photos while it runs. The browser asks once for permission to change the folder.

You can save as soon as photos are selected, even while analysis is running or paused. Saving uses the selection and ranks at the moment you click. Save again after the run to write any later changes.

- **What is written**: the rating (`xmp:Rating` 1–5), a green label and the `Selected-Top-200` keyword for selected photos, and a caption and keywords with player, `#Jersey`, team, action, framing, and rank. Finder and Spotlight can search the keywords, and photo apps such as Lightroom, Capture One, and Adobe Bridge show the ratings.
- **What never changes**: the image data, the file names, and the folders. No copies are made, and `.CR3`/`.CR2` files are not touched. The modified date of saved JPEGs does change.
- **Which photos**: the selected photos, plus photos saved earlier, so that their metadata stays correct after you change the selection.
- **Edits from other apps are kept**: a photo whose metadata has edits from another app, such as Lightroom, is skipped and counted in the result.
- **How**: only the metadata block at the start of the file is replaced, in a worker, through `FileSystemFileHandle.createWritable({ keepExistingData: true })`. The browser replaces a file only when it is complete, so stopping cannot damage a photo.

### Sort by Red tags in macOS Finder

The browser cannot set Finder tags. Its green XMP label is separate from Finder’s **Tags** column. To add native Red tags and preserve existing tags across browser file replacements:

1. Before saving, click **Finder Tags** next to **Save to Folder** and download the [Mac helper](public/finder-tags.swift). With Apple’s Command Line Tools installed, run `swift ~/Downloads/finder-tags.swift` in Terminal. From a checkout you can instead run `swift public/finder-tags.swift "/path/to/game"`.
2. Choose the **same folder** as in Hockey Pic and wait for **Ready**. Leave the helper running and use **Save to Folder**, including during analysis or pause. Use one tab at a time. Wait for the save report before closing the tab, stopping the helper with **Control-C**, or ejecting the drive.
3. In Finder’s List view, right-click a column header, enable **Tags**, then click **Tags** to sort.

The helper adds Red to selected JPEGs that were saved or already up to date, without duplicating or removing tags. Deselecting a photo later does not remove Red. Failed, skipped, and unprocessed files are not tagged. Without the helper, Save still writes ratings as before.

Terminal shows timestamped progress, including the number of JPEGs the browser confirmed, each file’s Red tag result, restored tag counts, and errors. If it stays at **Watching** after you save, check that both folder choices match. The helper does not log existing tag names or write a log file.

The helper needs a writable volume with macOS extended attributes. It exchanges relative paths, file details and results through a temporary `.hockey-pic-finder.json` in the chosen folder, not a network service. If the helper crashes, quit all helpers and remove that leftover file before restarting. Finder tags are filesystem metadata, so copying to a volume that does not support them can lose the tags.

## Quick Start

### Use on GitHub Pages (Zero Install)

1. Open the deployed GitHub Pages site in **Google Chrome or Microsoft Edge 124+** (designed for macOS, not required; Apple Silicon M-series recommended; WebGPU enabled by default).
2. Pick your **Team** in the header: **14UAA** (girls) or **18UC** (boys). Click **Roster** to correct players or import a CSV. Changes are saved per team in your browser, and **Restore Original** brings back the roster from the repo.
   - To add or update a team for everyone, put a CSV with the columns `team,jersey_number,player_name,position` in [`rosters/`](rosters). The file name becomes the name in the picker.
   - The two included rosters come from the club's public pages for [14UAA](https://snokinghockey.sprocketsports.com/team/100318/program/20027/roster?navigationTeamID=29834) and [18UC](https://snokinghockey.sprocketsports.com/team/62931/program/15064/roster?navigationTeamID=29863), which show first names and last initials only. Please don't add full names of minors.
3. Insert your Canon microSD/SD card (e.g., `/Volumes/EOS_DIGITAL`) or choose a local game folder and click **Open Folder / Canon SD Card**, then select the game session you want to rank.
   - Set **Our jerseys** to **White** or **Color** for each game, best before you click **Run**. You can change it after a run too, and the ranking updates at once. Games checked by an older version need **Reset** and **Run** first.
4. Review the automated Top 200 in the culling grid or Loupe (`←`/`→` navigate, `F` favorite, `X` exclude, `B` flag as blurry, `1`–`5` stars, **Zoom to Eyes**), then click **Save to Folder**. Click a completed funnel box to see the photos that passed that step, or its underlined count to see the ones dropped there. Click **Captured** to show all photos. While the filters run, click any photo under **Latest results** to open it. Click a bar on the **Game timeline** to see only the photos from that time. Favorites are always part of the selection.
5. Results are saved in your browser and reused. After an update changes the filters, click **Reset**, then **Run**, to check every photo again. Reset keeps your favorites, flags, stars, and player assignments, and needs the original card or folder.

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