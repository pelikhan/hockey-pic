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

The Pages build sets `VITE_PUBLISHED_COMMIT_SHA` to the workflow commit. The GitHub icon next to the studio title shows the short SHA and links to that commit. Local builds without this value link to the repository instead.
