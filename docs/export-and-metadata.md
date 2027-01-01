# Saving metadata and exporting photos

## Save to Folder

**Save to Folder** (`⌘E`) writes metadata to selected original JPEG files. It does not modify image pixels or copy files.

The browser writes:

- XMP rating from 1–5
- a green label
- the `Selected-Top-200` keyword
- a caption and keywords containing player, jersey number, team, action, framing, and rank

Finder and Spotlight can index the keywords. Photo applications can read the ratings and label.

No metadata is written to RAW or CR3/CR2 files. Saving also updates JPEGs that were saved previously when the selection changes.

The save worker replaces only the metadata block at the start of the file. A file whose metadata has conflicting edits from another application is skipped and reported instead of overwritten.

## Apple Photos

In Photos settings, enable copying items into the library and iCloud Photos if desired.

Download the generated AppleScript import, open it in Script Editor, and choose the same source card or folder used in the studio. Save to Folder first if the Photos copies should include ratings and keywords.

The script verifies originals before importing and imports the JPEG for RAW+JPEG pairs or the original RAW for RAW-only picks.

## Finder tags on macOS

The browser cannot set Finder tags. Download the [Mac helper](../public/finder-tags.swift), install Apple's Command Line Tools if needed, and run:

```bash
swift public/finder-tags.swift "/path/to/game"
```

Choose the same folder as in Hockey Pic and keep the helper running while you save. It adds Red tags to selected JPEGs while preserving existing tags.

Deselecting a photo does not remove its Red tag. The helper does not network or write image data.

## Enhanced JPEG export

Open **Enhance picks → Choose output folder** and select a folder outside the source folder.

Enhanced export can write automatically after a run or only when **Export now** is clicked.

Up to three local workers:

- decode and correct each photo
- estimate neutral white balance from the ice
- apply a limited percentile contrast stretch
- lift dark midtones
- protect shaded eyes behind helmet cages
- soften distracting rink backgrounds around the main player
- write a high-quality JPEG outside the source folder

If the global correction would darken an already shaded eye area, the shadow guard gently lifts shadows around the main player's visible eyes. It skips uncertain detections, tiny or partially cropped eye regions and well-lit faces. Use the Loupe's **Before/After** view to preview the correction.

**Background blur** defaults to **Off**. It only activates on single-player portrait face closeups (`portrait_closeup` with a visible face) and applies a subtle defocus while keeping detected players, bulky hockey gear, and sticks sharp. In **Enhance picks** or the Loupe preview pane (separately from color balancing), choose **Auto** to soften bright rink/board backgrounds or **On** to apply it on eligible portrait face closeups. The choice is remembered for all picks, even with auto-crop off. The Loupe shows whether blur was applied or skipped.

Output names include rank and source photo name, for example `R0001_IMG_1234.jpg`. RAW+JPEG pairs use the JPEG. RAW-only picks use the embedded camera JPEG.

The export does not modify originals or ranking data.
