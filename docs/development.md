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
npm run build      # Build the static GitHub Pages bundle
```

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

To measure scheduling without a card or model downloads:

```bash
HOCKEY_PIC_BENCH=1 npm test -- tests/pipelineIntegration.test.ts -t 'benchmarks synthetic'
```

The benchmark runs 96 synthetic frames through fixed worker delays and reports median elapsed time. It does not predict SD-card or WebGPU speed.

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

Run `node --test tests/tooltips.browser.mjs` with Chrome installed to check that
Studio's custom tooltips are visible on hover and keyboard focus, have accessible
descriptions, and dismiss with Escape at desktop and narrow viewport sizes. This
also checks that disclosures animate in both directions and open and close
instantly when reduced motion is enabled.

The Pages build sets `VITE_PUBLISHED_COMMIT_SHA` to the workflow commit. The GitHub icon next to the studio title shows the short SHA and links to that commit. Local builds without this value link to the repository instead.
