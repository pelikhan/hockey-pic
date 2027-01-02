# Exporting photos

RinkRank never changes the original photos. **Export Photos** writes edited copies to a folder that you choose.

## Export Photos

In a [photo workspace](workspace.md), exports go to its `exports` folder by default, always with one subfolder per game.

Open **Export Photos → Choose output folder** and select a folder outside the source folder.

Export Photos writes the photos that the gallery shows: the current tab (for example **Best**, **Panoramic** or **Favorites**), time range, group filter and search. Change the gallery view to export other photos. The dialog and the **Export now** button show how many photos will be written.

Export Photos writes only when **Export now** is clicked. It does not run automatically after a run.

Up to three local workers (one dedicated worker for batches containing RAW files to bound memory use):

- decode and correct each photo
- estimate neutral white balance from the ice
- apply a limited percentile contrast stretch
- lift dark midtones
- protect shaded eyes behind helmet cages
- soften distracting rink backgrounds around the main player
- write a high-quality JPEG outside the source folder

If the global correction would darken an already shaded eye area, the shadow guard gently lifts shadows around the main player's visible eyes. It skips uncertain detections, tiny or partially cropped eye regions and well-lit faces. Use the Loupe's **Before/After** view to preview the correction.

Over the Loupe photo, scroll up to zoom in and down to return to fit. Scroll left or right to move the Before/After divider when the enhancement preview is visible.

The Loupe shows the small JPEG preview immediately, then replaces it with the full-resolution image as soon as a background worker finishes decoding. For RAW photos, including RAW+JPEG pairs, this upgrade develops the RAW sensor data rather than enlarging the embedded JPEG. The resolution status reports when it is ready. Moving to another photo or closing the Loupe cancels pending decoding and releases the full-resolution bitmap, canvas and decoder worker. Full-resolution images are not cached; an unavailable original leaves the preview visible with an explanation.

For restored RAW+JPEG sessions, the Loupe checks both files against their recorded size and modification time. Older sessions without a RAW snapshot need the source folder reopened before the full-resolution RAW can be shown.

**Background blur** defaults to **Off**. It only activates on single-player portrait face closeups (`portrait_closeup` with a visible face) and applies a subtle defocus while keeping detected players, bulky hockey gear, and sticks sharp. In **Export Photos** or the Loupe preview pane (separately from color balancing), choose **Auto** to soften bright rink/board backgrounds or **On** to apply it on eligible portrait face closeups. The choice is remembered for all picks, even with auto-crop off. The Loupe shows whether blur was applied or skipped.

Output names include the Best rank (or overall rank for photos outside Best) and source photo name, for example `R0001_IMG_1234.jpg`. RAW+JPEG pairs use the RAW original for export, not the paired JPEG.

Supported RAW extensions are CR3, CR2, DNG, NEF, NRW, ARW, RAF, ORF, RW2, PEF and SRW. Reviewing RAW-only photos requires an embedded JPEG preview. Export instead develops the full-resolution sensor data locally with FlashRaw, using the camera's white balance, default image crop and orientation before applying the rink corrections. The crop selected on the JPEG preview is retained in normalized, upright image coordinates and mapped to the developed RAW's full-resolution pixels. Export never upscales a JPEG preview or substitutes one for missing or corrupt sensor data: unsupported or damaged RAW files report an export error.

On-demand JPEG previews are prepared in a background worker and cached asynchronously in IndexedDB. Resized previews and native-resolution RAW previews have separate cache entries; changing the source file's size or modification time invalidates its entry. Exports still read the original file, not the preview cache.

Non-persistent diagnostic runs do not read or write this cache. Clearing a saved session also clears the on-demand preview cache; other sessions can regenerate their previews as needed.

When the picks span multiple detected games, Export Photos writes each game's picks to its own subfolder, named by its start time in UTC (`YYYY-MM-DD_HH-mm-ss`, for example `2026-01-17_18-30-00`). The names sort chronologically and distinguish games played on the same day. Picks without a detected game go into `Unknown game` in a multi-game export. Single-game exports write directly to the chosen folder.

With **All games** selected, each game is ranked on its own, so **Photos per game** applies to every game. Three games with a target of 200 give about 600 picks. Ranks restart at 1 in each game, so each game folder starts at `R0001`. The **Best** tab, the funnel target and the Export Photos dialog show the total and the number of games.

The export does not modify originals or ranking data.

## Editing operations in EXIF

Each exported JPEG records its edits as JSON in the EXIF `UserComment` field. The other EXIF fields that RinkRank writes do not change. Originals, including the copies in a workspace, never get this field. A workspace also keeps [result previews](workspace.md#result-previews), which use the same field.

```json
{
  "app": "RinkRank",
  "v": 1,
  "source": "IMG_1234.JPG",
  "crop": null,
  "whiteBalance": { "red": 1.0558, "green": 0.9929, "blue": 0.9563 },
  "toneBalanced": true,
  "backgroundBlur": false
}
```

`crop` is `null` for a full frame. Otherwise it has `x`, `y`, `width` and `height` as fractions of the upright photo, and the crop settings. `whiteBalance` has the gain of each channel. The record has no player names or folder names. To read it, run `exiftool -UserComment photo.jpg`.
