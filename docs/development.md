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

**Florence browser integration** runs separately on relevant pull requests or manually from Actions. A fresh browser profile downloads the real Florence-2 weights from Hugging Face. The test stops as soon as the bundled worker finishes creating the WebGPU session, before OCR generation. Download progress alone cannot pass the test. Download, adapter and session errors fail the job.

The hosted Linux runner uses Chrome's SwiftShader software WebGPU adapter, not a hardware GPU. The test calls the worker directly rather than the studio's hardware-only preflight. Only WebGPU is requested. ONNX Runtime can place individual operations such as shape calculations on the host; the studio never retries Florence as a CPU model.

### Run Florence on the target device

For an end-to-end spot check, open your photo folder in Studio, then open
**Doctor** from the Studio header and click **Run pipeline**. Doctor uses the
open folder, settings, and roster without leaving Studio. It processes up to
24 photos in filename order, pairs RAW and JPEG files, and limits the
model-heavy passes to four candidates. Use consecutive originals to see burst timing.
Doctor checks browser support, secure context, hardware WebGPU, 16-bit shaders,
and worker and storage APIs. The **Prerequisite checks** section shows its
status while collapsed; expand it to see fixes or recheck the browser.
Doctor explains what is blocking a run next to the button and reports which
phases ran normally, then uses one preview to
check workers that the batch did not exercise. A worker probe confirms that
the operation can run, not that it found a player or read a jersey correctly.
Doctor does not save a Studio session or write to the photos.

With Chrome installed, run `npm run build && node --test tests/doctor.browser.mjs`
to check the Doctor page with a synthetic six-frame, two-burst batch.

Install Google Chrome and Node 22.18+ and run these commands from the checkout in a desktop session:

```bash
npm ci
npm run test:florence:device
```

This builds the studio, starts a temporary loopback server and opens Chrome with normal hardware acceleration. Keep the window open until it exits. The terminal shows the adapter, shader precision, model file progress and load time. A software adapter fails the local check. No photos or roster files are needed.

The Pages build sets `VITE_PUBLISHED_COMMIT_SHA` to the workflow commit. The GitHub icon next to the studio title shows the short SHA and links to that commit. Local builds without this value link to the repository instead.
