# Development and testing

## Requirements

- Node.js
- npm
- Chrome or Edge for browser-level testing

## Commands

```bash
npm install
npm run dev        # Start Vite
npm run lint       # Run ESLint
npm run typecheck  # Check TypeScript
npm run test:fast  # Fast deterministic suite
npm run test:full  # Full unit, integration, and card checks
npm run test:raw   # Real Canon CR2/CR3 browser import, cache and JPEG export checks
npm run build      # Build the static GitHub Pages bundle
```

### Offline Pages builds

The Pages workflow enables offline use for `pelikhan/rinkrank` only by default.
Set the Actions repository variable `VITE_OFFLINE` to `true` or `false` and
redeploy to override it. Local builds default to off. To exercise offline
navigation in Chrome:

```bash
VITE_OFFLINE=true npm run build
VITE_OFFLINE=true node --test --test-name-pattern='offline' tests/serviceWorker.browser.mjs
```

The service worker caches the static build during installation, including lazy
chunks, workers and WASM. Navigations still check the network first. Visible
Studio tabs check for updates every 15 minutes, on reconnect and when returning
to the tab. Reloads wait for active imports, runs and saves to finish, then
use the new worker's cached HTML to avoid mixing builds. Cache-busting queries
on static files go to the network unchanged. Offline, only paths in the current
build can fall back to a cached file. Model
downloads use the separate [model cache](privacy.md#data-and-photos).

### Browser tests

`npm run test:raw` requires Chrome and the GitHub CLI (`gh`). On its first run it
downloads two unmodified, CC0 camera originals into the ignored
`data/fixtures/canon-raw/` directory, then verifies their pinned SHA-256 checksums:
Canon EOS 5D Mark IV CR2 (raw.pixls.us entry 983) and Canon EOS R CR3 (entry 4611).
The files are mirrored in the
[sample archive's v1 release](https://github.com/tellodaniel/revelraw-sample-raw-files/releases/tag/v1);
its README documents their CC0 provenance. Subsequent runs reuse the local files
and recheck their checksums. These browser tests verify native 6720×4480 JPEG
extraction, resized worker rendering, and IndexedDB persistence. Export checks remove the
full-size embedded JPEG and pair the RAW with a tiny synthetic JPEG, proving that exports
develop the original sensor data. They also verify that preview-selected crops map onto
full-resolution output dimensions. The same sensor-only files are decoded for the Loupe,
with native bitmap dimensions, a bounded enhancement JPEG, and bitmap release checked.
They run separately from the fast suite to avoid downloading camera files in
ordinary unit-test runs. RAW files are never committed.

`node --test tests/loupe.browser.mjs` verifies progressive worker-decoded image swaps,
navigation/close cancellation, disposal of stale bitmaps and canvas backing stores, and
the Loupe's zoom/comparison controls. Set `LOUPE_SCREENSHOTS_DIR` to an existing directory
to capture synthetic loading and full-resolution views without photographing real players.

Run `npm run build && node --test tests/inferenceMemory.browser.mjs` to check that the
inference worker closes its decoded bitmaps and releases canvas backing stores after
each photo, including on readback failure. This uses synthetic images and does not
download models. Set `INFERENCE_MEMORY_URL` to run against a deployed build instead.

Run `npm run build && node --test tests/appMemory.browser.mjs` to check that Studio
does not keep copies of the photos from earlier renders. It opens synthetic photos,
makes several decisions and counts the photo records in a heap snapshot. A callback
made in `App` keeps every value of its render, so pass handlers through
`useLatestCallback` instead of `useCallback` with dependencies.

Run `npm run build && node --test tests/stress30k.browser.mjs` to open 30,000 copies
of the AI test photos, reload them and review some in the loupe. It fails if the
gallery keeps too many images or object URLs, and prints the memory use. It needs
about 4 GB of free disk space. If you stop it, delete `rinkrank-stress-*` from your
temporary folder. The **Stress test** workflow runs it on each push to `main` and
cancels a run that a newer push replaces.

## AI-generated test card

`tests/fixtures/ai-card` holds 36 AI-generated hockey photos for testing without
access to real photos, such as in a cloud sandbox. Each is marked "Made by AI".
They cover two games, a nine-frame burst and flawed shots: blur, missed focus,
bad framing, bad exposure and blocked views. `manifest.json` lists each photo's
capture time, game, scene and intended defects.

Git does not keep file times, which Studio uses to separate games. Copy the card
to a folder with its times restored, then open that folder in Studio:

```sh
node scripts/prepare-test-card.mjs /tmp/ai-card
```

Use the card to check pipeline behavior, not to tune thresholds or measure
ranking quality. Its photos are 504 to 1536 pixels wide, far smaller than camera
originals, and their motion scores run higher than those of real photos.

## Synthetic pipeline benchmark

Folder scans keep file handles and size/time metadata, not original `File`
snapshots. Capture opens originals in bounded worker lanes; previews from
windows far ahead of a slow read are reloaded from the preview cache when
needed rather than held until that read completes.

To measure scheduling without a card or model downloads:

```bash
HOCKEY_PIC_BENCH=1 npm test -- tests/pipelineIntegration.test.ts -t 'benchmarks synthetic'
```

The benchmark runs 96 synthetic frames through fixed worker delays and reports median elapsed time. It does not predict SD-card or WebGPU speed.

## Keyboard review playtest

With Chrome installed:

```bash
node --test --test-concurrency=1 tests/loupe.browser.mjs tests/review.browser.mjs
```

The review playtest builds production fixtures for the baseline and current UI, with two synthetic 1,200-photo games and 80-frame bursts. No private images or player data are used. The baseline defaults to commit `e23510db398020e66482e96e0c7676d0cdb06b61`; override it with `REVIEW_BASELINE_REF`. That commit must be available locally.

It measures cached key-to-decoded-frame paint latency (20 transitions; p95 must be under 100 ms), a matched six-decision scripted task, keystrokes, mouse interactions, errors, undos/redos, burst replacements, and resume after reload/game changes. Functional checks cover annotation/player entry using actual key events, configurable bindings without aliases, filtered alternatives, bounded filmstrip DOM, centered active frames, synchronized comparison, persistent collapse controls, and simulated background reranking. Set `REVIEW_ARTIFACTS_DIR` to an external directory to retain synthetic before/after screenshots and JSON results; do not commit them.

The scripted decision task deliberately waits for the 200 ms accidental-key guard. Its throughput is not a human usability study. Real-game review speed, cold originals, SD-card reads, WebGPU contention, annotation error rates, and different devices still require operator trials; do not infer those results from cached synthetic previews.

One local production-fixture run measured:

| Measure | Baseline | Current |
| --- | --- | --- |
| Cached transition median | 116.6 ms | 43.5 ms |
| Cached transition p95 | 125.5 ms | 58.4 ms |
| Cached transition maximum | 125.5 ms | 75.5 ms |
| Six-decision scripted task | 1,491 ms | 1,502 ms |
| Task keys / mouse actions / decision errors | 6 / 0 / 0 | 6 / 0 / 0 |

The separate keyboard workflow completed annotation and player entry, one burst replacement, two undos/redos, and three resume checks with 100 key events and no mouse use after opening the queue. Exact annotation and player values survived reload and reranking. These results meet the cached-transition target, but do **not** establish improved throughput or human annotation accuracy. Two existing full-app tooltip/disclosure checks were blocked by the browser's platform-preflight dialog in this environment; the review fixtures do not exercise that hardware gate.

## Evaluation scripts

Offline evaluation and pose benchmarks are documented in [`scripts/README.md`](../scripts/README.md). Evaluation scripts generally require local photo folders and keep private images outside the repository.

## CI

Pull requests run lint, typecheck, the fast test suite, and build. Pushes to `main` run the full test suite before deploying `dist/` to GitHub Pages.

### Check the pipeline on the target device

For an end-to-end spot check, open your photo folder in Studio, then open
**Doctor** from the Studio header and click **Run pipeline**. Doctor uses the
open folder and settings without leaving Studio. It processes up to
24 photos in filename order, pairs RAW and JPEG files, and limits the
model-heavy passes to four candidates. Use consecutive originals to see burst timing.
Doctor checks browser support, secure context, hardware WebGPU, 16-bit shaders,
and worker and storage APIs. The **Prerequisite checks** section shows its
status while collapsed; expand it to see fixes or recheck the browser.
Doctor explains what is blocking a run next to the button and reports which
phases ran normally, then uses one preview to
check workers that the batch did not exercise. A worker probe confirms that
the operation can run, not that it found a player or rated a photo correctly.
Doctor does not save a Studio session or write to the photos.

With Chrome installed, run `npm run build && node --test tests/doctor.browser.mjs`
to check the Doctor page with a synthetic six-frame, two-burst batch.

Run `npm run build && node --test tests/workspace.browser.mjs` to check photo import,
decisions, export and restore in a photo workspace with synthetic photos.

Run `node --test tests/tooltips.browser.mjs` with Chrome installed to check that
Studio's custom tooltips are visible on hover and keyboard focus, have accessible
descriptions, and dismiss with Escape at desktop and narrow viewport sizes. This
also checks that disclosures animate in both directions and open and close
instantly when reduced motion is enabled, and that clickable, disabled, and text
controls show distinct cursors.

The Pages build sets `VITE_PUBLISHED_COMMIT_SHA` to the workflow commit. The GitHub icon next to the studio title shows the short SHA and links to that commit. Local builds without this value link to the repository instead.
