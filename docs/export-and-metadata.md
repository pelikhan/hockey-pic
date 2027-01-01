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

## Export Photos (enhanced JPEG export)

Open **Export Photos → Choose output folder** and select a folder outside the source folder.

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

**Background blur** defaults to **Off**. It only activates on single-player portrait face closeups (`portrait_closeup` with a visible face) and applies a subtle defocus while keeping detected players, bulky hockey gear, and sticks sharp. In **Export Photos** or the Loupe preview pane (separately from color balancing), choose **Auto** to soften bright rink/board backgrounds or **On** to apply it on eligible portrait face closeups. The choice is remembered for all picks, even with auto-crop off. The Loupe shows whether blur was applied or skipped.

Output names include rank and source photo name, for example `R0001_IMG_1234.jpg`. RAW+JPEG pairs use the JPEG. RAW-only picks use the embedded camera JPEG.

The export does not modify originals or ranking data.
