# Hockey Pic Studio

Browser-sandboxed **WebGPU + File System Access API** culling and ranking studio for youth ice hockey photography (calibrated on real **Sno-King Jr. Thunderbirds 14UAA Girls & 18UC Boys** games shot on Canon EOS 7D Mark II cameras and culled on an Apple Silicon MacBook Pro M5 24 GB).

Hosted statically on **GitHub Pages** and executed locally inside **Google Chrome or Microsoft Edge**. The browser does not upload photos or roster edits. The team rosters in [`rosters/`](rosters) are part of the published site, so anyone who can open the site can read them.

## Photographic gear

Hockey Pic Studio’s photo ranking was optimized using hockey photos shot with:

- **Canon EOS 7D Mark II**
- **Tamron SP 70–200mm f/2.8 G2 — Canon EF**

This setup is not required, but results will vary with other gear and shooting conditions.

Open **Photographic gear** in the studio header to copy a prompt that asks a web-browsing AI agent to find current used listings for both items on MPB US.

## Platform Requirements & Origin Isolation

- **Google Chrome or Microsoft Edge (124+)**: Enforced at startup via the built-in capability gate, which verifies **File System Access API** (`window.showDirectoryPicker`), **WebGPU** (`navigator.gpu` + adapter inspection), **Web Workers**, **OffscreenCanvas**, and **IndexedDB** before opening the culling studio.
- **All-Worker Architecture (60 fps UI)**: Every heavy stage runs off the UI main thread:
  - **`MetricsWorkerPool`** (parallel Dedicated Web Workers + `OffscreenCanvas`): Canon EXIF parsing, fingerprinting, oriented 768 px/320 px preview rendering, exposure, motion, 64-bit `dHash`, and player sharpness after pose detection.
  - **`InferenceWorker`** (serialized WebGPU Web Worker + `OffscreenCanvas`): `Xenova/RTMO-l` + WebGPU `onnx-community/vitpose-plus-base-ONNX` two-stage pose estimation, SigLIP-2 zero-shot scoring, and Qwen3-VL-2B in-browser WebGPU VLM inference.
  - **`ComputeWorker`** (Dedicated Web Worker): 14,000+ file SD card directory scanning, burst deduplication, live portfolio scoring/re-ranking (with latest-wins coalescing while dragging sliders), saving XMP metadata into the original JPEGs, and optional enhanced JPEG export.
- **GitHub Pages Shared-Origin Storage Safety**: Because all repositories published under `https://<owner>.github.io/<repo>/` share one browser origin, every IndexedDB database name and `localStorage` key is prefixed with the repository namespace (e.g., `pelikhan__hockey-pic:idb:...` on GitHub Pages, `hockey-pic:idb:...` locally) so studio checkpoints never collide with other sites on the same GitHub Pages account.
- **Model downloads**: The studio tries to save Hugging Face weights and configuration files in IndexedDB for reuse across runs and reloads. If browser storage is full, unavailable or evicted, models may download again.
- **Clear all databases**: Sync pending learning changes first. Open **System check** in the header, choose **Clear all databases**, and confirm. This removes this deployment’s cached models, sessions, selections, previews, folder handles, saved studio settings, roster edits and local learning library, then reloads the page. Photos and libraries on disk are untouched.
- **Real Canon `EOS_DIGITAL` Card Compatibility**: Empirically calibrated against multi-game Canon EOS 7D Mark II SD cards (`14,112` frames spanning `DCIM/100EOS7D`..`102EOS7D` at 10 fps, `f/2.8`, `1/1000s`, `ISO 2000–2500`, `70–200mm`): automatic multi-game session splitting across camera `9999 → 0001` rollovers, `minSharpnessGate = 36`, `burstHashSplitDistance = 28`, empty dasher-board/QR-code suppression, and automatic skipping of macOS AppleDouble (`._*`) resource forks and `EOSMISC/*.CTG` catalogs.

## Why a Layered Browser Pipeline?

A single hockey game shot at 15–30 fps on a Canon mirrorless/DSLR camera produces **4,000 to 8,000 frames** (100–250 GB on a removable microSD/SD card). Running a vision-language model or full RAW demosaic on every file is prohibitively slow and wastes I/O on out-of-focus frames and near-identical burst duplicates.

Hockey Pic Studio runs a **5-layer funnel** engineered for removable SD card throughput and a 24 GB unified memory budget:

```mermaid
flowchart LR
  SD["Layer 0\nCanon SD Card\nBlob.slice() EXIF & Preview\nRAW+JPG Pairing"] --> L1["Layer 1 (Web Workers)\nRead Previews\nIce Exposure & Panning\n64-bit dHash"]
  L1 --> L2["Layer 2 (WebGPU & Workers)\nRTMO-l + ViTPose-Base, Eyes & Framing\nPlayer Sharpness Gate\nDistinct Burst Picks"]
  L2 --> L3["Layer 3 (WebGPU)\nSigLIP-2 Zero-Shot Aesthetics\nQwen3-VL-2B Jersey & Action\nTargeted Roster Recovery"]
  L3 --> L4["Layer 4 (Optimizer)\nRank All 4k–8k Photos\nExtract ~200 Game Picks\n>=1 (Target >=2) per Player"]
  L4 --> F["Save to Folder\nRatings, Players & Rank\nin the Original JPEGs"]
  L4 -.-> E["Enhance picks (optional)\nCorrected JPEG copies\nin a separate folder"]
```

For proposed improvements, see the [photo ranking research](docs/hockey-photo-ranking.md), [evaluation and rollout plan](docs/hockey-ranking-plan.md) and [Distinct burst selection spec](docs/distinct-bursts.md). These experiments are not part of the current pipeline.

### Layer Breakdown

1. **Layer 0 — Zero-Copy Canon Container & SD Scanner (`File.slice()`)**
   - Opens your Canon removable drive (`DCIM/100CANON`, etc.) or local folder via Chrome's `window.showDirectoryPicker()`.
   - Skips macOS AppleDouble resource forks (`._*`, `.DS_Store`, `.Spotlight-V100`).
   - Pairs `IMG_xxxx.CR3`/`.CR2` + `IMG_xxxx.JPG` into one logical photo asset.
   - For standalone Canon `.CR3` (ISOBMFF `moov`/`CMT1`/`CMT2` + `PRVW`) and `.CR2` (TIFF IFD0), slices **only** the box headers and camera-rendered embedded JPEG preview (~1–2 MB instead of 35 MB per RAW), cutting removable microSD read volume by >90%.
   - Uses an 8 KB head/tail slice fingerprint + IndexedDB checkpointing so interrupted 8,000-photo runs resume instantaneously.

2. **Layer 1 — Preview preparation (Captured)**
   - Reads and caches previews with 2–4 workers and at most two files in flight per worker. Each preview gets a 64-bit perceptual `dHash` for later burst grouping.
   - Prioritizes favorites, then exposure and motion cues (panning, ice spray and shutter speed) for the pose budget. No photo is rejected for focus or burst similarity at this point.

3. **Layer 2 — WebGPU Pose, Eyes, Movement & Cinematographic Framing (`Xenova/RTMO-l` + WebGPU `onnx-community/vitpose-plus-base-ONNX`)**
   - Prefetches at most one preview per metrics worker plus one for the GPU. Each pose passes its preview directly to a Player Sharp worker while WebGPU processes the next frame. Ranking and finalist selection wait for all focus results; GPU models still run one at a time.
   - **Player selection**: Checks each detected torso for repeated vertical black-and-white referee stripes before choosing the main player. Other players in the same frame remain eligible. Frames with only recognized officials show **No Player Found**. Manual picks and jersey assignments still apply.
   - **Face Facing & Eyes Visible**: Scores frontal symmetry and confidence of `left_eye`, `right_eye`, and `nose` vs. `ears` (heavily penalizing back-of-helmet frames) plus local pixel focus inside the helmet cage/visor eye box.
   - **Player focus**: Checks the head, visible eye areas when large enough, and jersey separately on the 768 px analysis preview. **Ultra sharp** requires strong head and torso detail, not just sharp cage wires or a soft background. The ranker uses the framed score without adding points for background separation. Soft focus can still pass the blur gate, and favorites override automatic selection. Use **Reset** then **Run** to remeasure cached results without losing manual decisions.
   - **Distinct**: While Player Sharp runs, Distinct groups photos in roughly 10-second windows of capture time, carrying unfinished bursts into the next window. Capture times and `dHash` split bursts into similar shots. The sharpest players in each group advance to action scoring. Favorites bypass the duplicate limit.
   - **Movement Kinematics**: Measures knee flexion crouch, skating stride ankle spread, forward/lateral torso lean, and shooting/stickhandling arm extension.
   - **Jersey Color**: Compares the main player's torso with the ice to tell white jerseys from colored ones. Unclear jerseys are left undecided.
   - **Player exposure**: Checks the head and jersey separately on the existing preview. The lighting score gives more weight to the worse of player and frame exposure for vision-model priority and final **Semantic quality**. Without a usable pose or on older cached results, only frame exposure is used.
   - **Whole Body or Cinematographic Angles**: Rewards clean head-to-skate **whole-body** framing and tight **portrait close-ups** with shallow depth of field while penalizing awkward shin-chopped crops and distant wide clutter.

4. **Layer 3 — WebGPU Semantic Reranking & Roster Jersey Identification**
   - **Stage 3A (`onnx-community/siglip2-base-patch16-256-ONNX`)**: Fast WebGPU zero-shot scoring for hockey action intensity, close-up eye/portrait impact, and clean framing.
   - **Off balance**: This gallery tab shows possible falls, airborne slips, stumbles and skaters bracing with a glove. It checks prominent skaters, not just the main player. Candidates share the existing action-scoring budget. The full frame must also suggest a loss of balance rather than a controlled turn, shot, save or celebration. Use **Reset → Run** to analyze older results.
   - **Review before sharing**: The app withholds off-balance candidates with missing scene evidence, possible contact or uncertain safety from automatic picks and alternate exports. Strong signs of injury or a foul can also withhold other frames. They remain in **All Ranked** for review, and manual favorites still apply. A single frame can be misleading; check the full photo and nearby frames in the Loupe.
   - **Stage 3B (`onnx-community/Qwen3-VL-2B-Instruct-ONNX` `q4f16` on WebGPU)**: After action scoring, the app makes a provisional selection. It reads jerseys on those photos only until each roster player has a confirmed photo. If needed, recovery checks up to 60 additional sharp, posed frames across different shifts within the same `maxVlmCandidates` budget. No target roster, full coverage, or a cached read means no new jersey work for those photos.
   - **Coverage**: Manual assignments and reliable team-and-number reads count. Uncertain reads and inferred identities remain available for review but do not satisfy quotas. After final ranking, the app names players with no confirmed selected photo. This does not mean they were absent. Portrait, whole-body, and preferred totals still guide selection but do not trigger more reads once everyone is represented.
   - **Our Jerseys**: When the operator sets what the team wears, the measured jersey decides the main player's team. The slow vision model then checks our own players first, and opponents are the last choice for the selection.
   - **Privacy by Design**: Players are matched strictly by **team + jersey number** against the selected team's roster — never by biometric facial recognition.

5. **Layer 4 — Global Ranking & Constrained 200-Photo Player-Quota Optimizer**
   - Ranks **every** photo in the game (`1..N`) with live-adjustable sliders (re-ranking 8,000 photos in `<20 ms`).
   - **Player sharpness** weights focus on the detected player (44% by default). **Minimum player sharpness** controls the blur gate separately. When player focus cannot be measured, the photo earns no sharpness points and is not rejected for missing focus data.
   - Lowers the score when a large, out-of-focus foreground object enters from the sides or bottom. Layer 1 looks for soft transitions from a darker silhouette to the rink in the existing preview. The penalty rises from zero at 15% estimated coverage to 18 points at 40%, without changing the blur gate or overriding favorites. Older runs need **Reset** and **Run** to measure this.
   - Extracts **200 photos per game** (configurable):
     - **Pass 1**: Reserves the minimum number of **portraits** and **whole-body photos** for each identified target-team player (1 each by default, set separately under **Portfolio quotas**). Every player gets a first photo before anyone gets a second, starting with the players who have the fewest photos. If a player has no photo of one kind, another photo of that player is used.
     - **Pass 2**: Targets **2+ burst-distinct photos** per player with framing complementarity (e.g., pairing a full-body skating stride with a close-up portrait).
     - **Pass 3**: Fills remaining slots up to 200 by top score with burst spacing, soft per-player diminishing returns, and game-period diversity.

## Learning from your own culling

Learning is optional. **Before the next game**, open **Learning** and turn on **Record my culling decisions**. Then run analysis and cull as usual. Learning data stays in this browser unless you choose a private **Learning library** folder **outside the camera card**. Recording alone doesn’t change your picks; ranking is **Off** by default.

Open **More learning tools** for the **Library**, **Review**, **Models**, and **Progress** views. No training service, account, or Python installation is needed. Visual extraction downloads public model weights on first use; photographs and feedback stay in the browser and folders you choose.

1. **Run** indexes game features, including frames that failed the automatic gates. On older results, use **Reset → Run** with recording enabled. Reset clears analysis, not the learning database. Content IDs hash JPEG coding data without APP/COM metadata, the CR2 sensor strip, or CR3 media data; unfamiliar layouts use exact bytes. This requires extra card reads, including verification of cached IDs when reopening. An unresolved identity is not a training label. Remove duplicate copies if indexing reports ambiguous payloads.
2. **Library → Import album** accepts nested folders of *retained photos only*. Repeat for additional folders or to resume after interruption. By default each containing folder is a game. Under **Import options**, you can override the game ID, select the source, or link a single edited/published export to its original's photo ID from the Loupe. Linked exports use the original, not a second training example. Edited keepers have reduced weight and do not supply technical labels. Missing rejects are never synthesized.
3. Under **Library → Visual matching**, choose **Extract visual features** for historical matching or visual training. Optionally enable this after every Run. It prioritizes decisions, finalists, threshold cases, random stage samples and burst alternatives. The vision worker normalizes SigLIP pooled features for the frame and, when a reliable pose exists, a padded player crop. Missing crops stay missing. Incompatible model output is an error, not a fake embedding. Numerical ranking and recording do not require these downloads.
4. **Cull normally** in the gallery or Loupe. Favorites, exclusions, manual ratings, burst comparisons and reversals are distinct events. Best and Tie do not reject alternatives. Saving XMP, inferred stars, automatic exclusions and untouched frames are **not** human votes. **Review → Find photos to review** draws an optional queue once per game; **Worth another look** in the gallery opens that view directly. Its random rejected-frame audit is drawn first and reviewed separately; unjudged audit frames are still unknown. **Confirm suggested selections**, under **Review options**, records an optional, undoable weak positive.
5. **Complete review** makes the open games eligible for training without adding labels. Under **Models**, train a candidate, compare variants and examine examples. Numerical, visual and combined regularized models run in a cancellable worker; an individual target abstains without supporting labels. The registry stores the exact training snapshot, feature versions, seed, weights and evaluation. **Reproduce** needs that local snapshot; standalone model export/import transfers the predictor and manifest, not the dataset. Imported models are candidates, never automatically activated.
6. Start with **Shadow** and optionally designate a shadow candidate. It computes predictions without changing selection. **Assisted** uses explicitly promoted weights and/or the independently switchable historical bonus. A low similarity never penalizes a frame. The quality adjustment is capped at eight points before normal portfolio constraints. Manual decisions and technical gates take precedence; the original portfolio wins if the proposed portfolio loses confirmed player coverage. Burst adjustments require evaluation and a separate opt-in. Promote a retired version to roll back.
7. In **Learning**, click **Sync now** after culling, importing or training. The IndexedDB journal survives reloads, but **pending changes are not on disk**. Wait until there are no changes to sync before clearing browser data. Choose the synchronized folder again to rebuild the cache. Under **Library → Library maintenance**, use **Check integrity** to verify the manifest and parts. **Back up to folder** copies the library to a separate folder; **Restore backup** replaces the local cache and queues the restored state for the next sync. Removing a game invalidates model versions, training snapshots and evaluations; sync the deletion and manage old backups separately.

The versioned manifest references immutable, checksum-named JSONL and binary parts grouped by game. The manifest is published last, so an interrupted update can be retried. A pair of 768-dimensional embeddings uses 3,072 bytes in binary16 before record overhead. Allow additional space for numerical features, historical preview thumbnails and reproducibility snapshots. No original files are required in the library. Keep the library, backups and exported models private and outside source control. Use one writing browser at a time; merging another library is not a distributed conflict-resolution system.

**Interpreting results:** evaluation holds out complete games, rinks or teams, or uses a chronological cutoff. Preprocessing and model fitting use the training fold only. Frozen scores are recorded before feedback on previously unseen frames; later reranking does not rewrite them. Held-out comparisons are distinct from inspecting two fitted models on the current game. Recall is relative to known keepers, precision counts judged frames only, and coverage and game-level intervals describe the available evidence. The targets are research goals, not guarantees. Loupe time and inspection counts do not measure time browsing the gallery. Benchmark gains on synthetic games do not establish real-world review-time savings.

## Enhance picks (optional)

Open **Enhance picks → Choose output folder** and choose a folder **outside the source folder**. Check **Export automatically after each Run** to write the final picks there. Leave it off to skip the extra work, or use **Export now** to export the current selection after manual review without running analysis again. Automatic export starts off and resets when you reload the page or switch sources.

**Background blur** defaults to **Auto**. It looks for bright ice or boards and distracting detail outside the main player, leaving smooth backgrounds alone. In **Enhance picks** or the Loupe’s **Enhancement preview**, choose **Off** to disable blur or **On** to use it whenever a player is detected. The choice is remembered for all picks, even with auto-crop off. Compare **Before** and **After** in the Loupe. The effect estimates the player’s outline from the pose, so fine details such as sticks can soften. Without a reliable player detection, only the usual color and contrast corrections are applied.

Up to three local workers decode, correct and encode photos in parallel, depending on available cores and reported device memory. Each worker opens only one original at a time and finishes writing its JPEG before requesting another. The export does not queue decoded images or accumulate finished JPEGs in memory.

Each worker estimates white balance from bright, nearly neutral areas such as ice, applies a limited percentile contrast stretch and lifts dark midtones with gamma correction. It uses the original image at its oriented dimensions, not the small analysis preview. RAW+JPEG pairs use the JPEG; RAW-only picks use the camera’s embedded JPEG, which can be smaller than the sensor image.

The output is a new high-quality JPEG named by rank and source, such as `R0001_IMG_1234.jpg`. If the name is taken, the new copy gets a numeric suffix. Camera metadata and roster names are not added. Originals, rankings and gallery previews stay unchanged. After the first photo, the progress bar shows time remaining and the expected local finish time based on recent export speed. **Stop** lets the active workers finish their current photos and keeps completed copies.

## Save to Folder

**Save to Folder** (`⌘E`) writes the results into the metadata of the original JPEGs. There is no dialog: a progress bar shows each file, you can stop at any time, and you can keep choosing photos while it runs. The browser asks once for permission to change the folder.

You can save as soon as photos are selected, even while analysis is running or paused. Saving uses the selection and ranks at the moment you click. Save again after the run to write any later changes.

- **What is written**: the rating (`xmp:Rating` 1–5), a green label and the `Selected-Top-200` keyword for selected photos, and a caption and keywords with player, `#Jersey`, team, action, framing, and rank. Finder and Spotlight can search the keywords, and photo apps such as Lightroom, Capture One, and Adobe Bridge show the ratings.
- **What never changes**: the image data, the file names, and the folders. No copies are made, and `.CR3`/`.CR2` files are not touched. The modified date of saved JPEGs does change.
- **Which photos**: the selected photos, plus photos saved earlier, so that their metadata stays correct after you change the selection.
- **Edits from other apps are kept**: a photo whose metadata has edits from another app, such as Lightroom, is skipped and counted in the result.
- **How**: only the metadata block at the start of the file is replaced, in a worker, through `FileSystemFileHandle.createWritable({ keepExistingData: true })`. The browser replaces a file only when it is complete, so stopping cannot damage a photo.

### Import picks into Apple Photos on Mac

1. In **Photos → Settings → General**, enable **Copy items to the Photos library**. For iCloud sync, use your System Photo Library and enable **iCloud Photos** in Photos settings. Referenced files outside the library don’t sync.
2. In Hockey Pic, click **Apple Photos → Download import script**. The script lists the current picks by relative path, size and modification time. It contains no image data. **Save to Folder** is optional; if you want the ratings and keywords in the copies, finish saving before downloading the script.
3. Open `Hockey Pic Import.applescript` in **Script Editor**, click **Run**, choose the same card or folder as in Hockey Pic, and confirm the import. Allow Script Editor to control Photos if prompted. Keep the source connected until Photos finishes.

The script checks all originals before importing and stops if any are missing or changed. It uses the JPEG for a RAW+JPEG pair and the original RAW for a RAW-only pick. Photos checks for duplicates, copies the files locally and handles any iCloud upload. Hockey Pic never needs your Apple Account credentials. Download a new script if you change the selection or save metadata again.

### Sort by Red tags in macOS Finder

The browser cannot set Finder tags. Its green XMP label is separate from Finder’s **Tags** column. To add native Red tags and preserve existing tags across browser file replacements:

1. Before saving, click **Finder Tags** next to **Save to Folder** and download the [Mac helper](public/finder-tags.swift). With Apple’s Command Line Tools installed, run `swift ~/Downloads/finder-tags.swift` in Terminal. From a checkout you can instead run `swift public/finder-tags.swift "/path/to/game"`.
2. Choose the **same folder** as in Hockey Pic and wait for **Ready**. Leave the helper running and use **Save to Folder**, including during analysis or pause. Use one tab at a time. Wait for the save report before closing the tab, stopping the helper with **Control-C**, or ejecting the drive.
3. In Finder’s List view, right-click a column header, enable **Tags**, then click **Tags** to sort.

The helper adds Red to selected JPEGs that were saved or already up to date, without duplicating or removing tags. Deselecting a photo later does not remove Red. Failed, skipped, and unprocessed files are not tagged. Without the helper, Save still writes ratings as before.

Terminal shows timestamped progress, including the number of JPEGs the browser confirmed, each file’s Red tag result, restored tag counts, and errors. If it stays at **Watching** after you save, check that both folder choices match. The helper does not log existing tag names or write a log file.

The helper needs a writable volume with macOS extended attributes. It exchanges relative paths, file details and results through a temporary `.hockey-pic-finder.json` in the chosen folder, not a network service. If the helper crashes, quit all helpers and remove that leftover file before restarting. Finder tags are filesystem metadata, so copying to a volume that does not support them can lose the tags.

### Find and sort the picks in Finder

Open the source folder in Finder, press `⌘F`, select the folder instead of **This Mac**, and search for `Selected-Top-200`. Spotlight must have indexed the folder; if it has not, open the folder in a photo app that reads XMP keywords. In Finder list view (`⌘2`), click **Date Modified** to put recently saved files first, or **Name** for camera filename order. Neither sorts by studio rank: Save does not rename files, and Finder cannot sort on the embedded XMP rank. For a specific rank, search for a keyword such as `Rank-0001`.

To share the picks, select the JPEGs you want in Finder, copy them (`⌘C`), and paste them (`⌘V`) into your synced OneDrive folder. OneDrive handles the upload; Hockey Pic Studio does not upload photos or store OneDrive credentials.

## Quick Start

### Use on GitHub Pages (Zero Install)

1. Open the deployed GitHub Pages site in **Google Chrome or Microsoft Edge 124+** (designed for macOS, not required; Apple Silicon M-series recommended; WebGPU enabled by default).
2. Pick your **Team** in the header: **14UAA** (girls) or **18UC** (boys). Click **Roster** to correct players or import a CSV. Changes are saved per team in your browser, and **Restore Original** brings back the roster from the repo.
   - To add or update a team for everyone, put a CSV with the columns `team,jersey_number,player_name,position` in [`rosters/`](rosters). The file name becomes the name in the picker.
   - The two included rosters come from the club's public pages for [14UAA](https://snokinghockey.sprocketsports.com/team/100318/program/20027/roster?navigationTeamID=29834) and [18UC](https://snokinghockey.sprocketsports.com/team/62931/program/15064/roster?navigationTeamID=29863), which show first names and last initials only. Please don't add full names of minors.
3. Insert your Canon microSD/SD card (e.g., `/Volumes/EOS_DIGITAL`) or choose a local game folder and click **Open Folder / Canon SD Card**, then select the game session you want to rank.
   - Set **Our jerseys** to **White** or **Color** for each game, best before you click **Run**. You can change it after a run too, and the ranking updates at once. Games checked by an older version need **Reset** and **Run** first.
   - To rank only part of a large card, click **Run**, then **Pause capture** in the **Captured** box. Reads already in progress finish, and the other stages continue through ranking. Click **Resume capture** in the same box to read the rest and rerank the game using the saved results. If analysis is still running, the remaining reads start when it finishes. The header's **Pause** still pauses all stages.
4. Review the automated Top 200 in the culling grid or Loupe (`←`/`→` navigate, `F` favorite, `X` exclude, `B` flag as blurry, `1`–`5` stars, **Zoom to Eyes**), then click **Save to Folder**. Click a completed funnel box to see the photos that passed that step, or its underlined count to see the ones dropped there. Click **Captured** to show all photos. While the filters run, the gallery and **Latest results** refresh in batches about once a second as new results arrive. Click any photo under **Latest results** to open it. **Blurry / Rejected** also includes manual rejects and unreadable files and excludes favorites, so its count can differ from **Player Sharp**. Click a bar on the **Game timeline** to see only the photos from that time. Favorites are always part of the selection.
   The Loupe shows a cached preview immediately, then switches to the local original for both full-frame review and **Zoom to Eyes**. For RAW-only photos it uses the camera's embedded JPEG. If the card or folder is disconnected, the cached preview stays visible. **Enhance preview** (`E`) is enabled by default with a draggable vertical before/after split slider so you can compare the original frame against export color-balance, contrast, and midtone adjustments (or toggle it off).
5. Results are saved in your browser and reused. After an update changes the filters, click **Reset**, then **Run**, to check every photo again. Reset keeps your favorites, flags, stars, and player assignments, and needs the original card or folder.

### Share a gallery view

Copy the address bar after choosing a team, game, gallery tab, dropped step or sort order. For example, `…/hockey-pic/#team=18UC&filter=favorites&sort=capture_time` shows **your browser's** favorites for that view. Back and Forward revisit views; stepping through the Loupe updates one history entry. Search text, player and timeline filters, edits, scoring settings and temporary burst comparisons stay local.

The fragment can include the game's start time and the queued Loupe photo's fingerprint once processed. It contains no file paths, image data or folder permissions. Studio checks the latest local cache. If there's no match, open the same card or folder and, if needed, press **Run** yourself. A changed file, different folder layout or incomplete cache may prevent a match. Studio won't substitute a different photo by filename or rank. **Dismiss link** stops waiting for a match. Opening a link doesn't grant file access, start analysis, change your saved team or write to photos.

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

To measure scheduling without a card or model downloads, run `HOCKEY_PIC_BENCH=1 npm test -- tests/pipelineIntegration.test.ts -t 'benchmarks synthetic'`. It logs elapsed milliseconds at each phase over three runs of 96 synthetic frames with fixed worker delays. Compare median time to `layer3_siglip` and `complete` on the same machine. These are scheduling measurements, not predictions of SD card or WebGPU speed.

Pull requests run the fast lint, typecheck, `test:fast`, and build workflow; pushes to `main` run the full test suite before deploying `./dist` to GitHub Pages. All workflow files are SHA-pinned with least-privilege permissions and validated clean with `actionlint` and `zizmor`.