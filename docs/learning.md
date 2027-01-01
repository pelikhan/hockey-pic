# Learning from culling decisions

Learning is optional and local. It uses your culling decisions to rank future photos without sending them to a training service.

## Recording decisions

Before the next game:

1. Select **Learning: Off** to the right of the photo gallery filters and enable **Record my culling decisions**. The same control shows the current learning status.
2. Run analysis and cull normally.
3. Use favorites, exclusions, ratings, burst comparisons, and Loupe decisions consistently.

Recording does not change the current ranking. The learning mode is off by default.

In the Loupe, **Replace recommendation** records an explicit preference for the current frame over the previous recommendation/operator replacement. It uses the same local pairwise-learning path as other burst comparisons when recording is enabled; undo and redo reverse and restore that preference. **Keep distinct moment** retains another frame without inventing a preference or rejecting the other picks. **Prefer over checked** and **Tie checked** use only frames explicitly selected for comparison.

Human-review provenance is saved even when learning is off, independently of live AI scores: confirmations, notes, changed values, timestamps, reconsider flags, and the relevant AI assessment/build/prompt version. This is not permission to enable learning automatically, and opening photos never creates a label.

## Importing kept albums

Under **Library**, import a nested folder containing retained photos. By default, each containing folder is treated as a game.

You can:

- override the game ID
- override the source
- link an edited or published export back to its original photo ID

Linked exports become weighted examples of the original, not duplicate training examples. Missing rejects are never invented, and edited keepers receive reduced weight.

## Visual features

Visual matching can extract SigLIP frame and player-crop features. Missing crops remain missing rather than being replaced with synthetic values.

Extracted features are optional. Numerical ranking and culling decisions do not require model downloads.

## Review and weak labels

Open **Learning → Worth another look** while recording to queue photos for additional decisions. The **Review** view also keeps random audit frames separate from intentional keeps and rejects.

Confirming a suggested selection records an optional weak positive. Completing review makes open games eligible for training without adding labels.

## Models

The local trainer compares numerical, visual, or combined regularized candidates. Each candidate records:

- its training snapshot
- feature versions
- seed
- weights
- evaluation

Standalone export transfers the predictor and manifest, not the private dataset. Imported models remain candidates until promoted.

## Modes

- **Shadow** predicts without changing selections.
- **Assisted** applies explicitly promoted weights and the historical bonus.
- **Manual decisions and technical gates take precedence.**

A low visual similarity never penalizes a frame. Quality adjustments are capped before portfolio constraints.

## Synchronizing and backup

Use **Sync now** after culling, importing, or training. Pending database changes are not on disk until synchronized.

Library maintenance can verify integrity, back up a library to a private folder, and restore a previous backup. Restore replaces the local cache and queues it for the next sync.

Keep the library and backups private and outside source control. Use one writing browser at a time. The library is not a distributed conflict-resolution system.

## Evaluation

Learning evaluation holds out complete games, rinks, teams, or chronological periods. Preprocessing and model fitting use training folds only.

Recall describes known keepers. Precision counts only judged frames. Held-out comparisons and fitted-model comparisons on the current game are reported separately.
