# Local photo privacy

Never send pictures from the local filesystem to an LLM endpoint, including
synthetic test photos. Do not upload them or include their image data in prompts,
even as crops, thumbnails, or encoded copies. Inspect local pictures only with
tools that keep the image data on the machine.

# Pull request screenshots

For changes to the website's appearance or behavior, embed screenshots of the
running app in the **PR description**, not just in a comment. Show the changed
controls and the result of using them. Include before and after views when
comparing an existing screen.

Use synthetic photos and sample data. Keep private photos, player details and
local paths out of the screenshots. Upload the images as GitHub attachments,
add descriptive alt text, and verify that they appear in the PR description.
Do not commit screenshots to the repository.

# Test photos

When real photos are not available, such as in a cloud sandbox, use the
AI-generated hockey photos in `tests/fixtures/ai-card`. To open them in Studio,
first run `node scripts/prepare-test-card.mjs <output-folder>` with a folder
outside the repository, then open that folder. The script restores the file
times Studio uses to separate games.

These photos are also safe to show in pull request screenshots. Use them to
check that features work, not to tune thresholds or measure ranking quality.
See [Development and testing](docs/development.md#ai-generated-test-card).
