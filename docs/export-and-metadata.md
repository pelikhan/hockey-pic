# Exporting photos

RinkRank never changes the original photos. **Export Photos** writes edited copies to a folder that you choose.

## Export Photos

In a [photo workspace](workspace.md), exports go to its `exports` folder by default, always with one subfolder per game.

Open **Export Photos → Choose output folder** and select a folder outside the source folder.

Export Photos writes the photos that the gallery shows: the current tab (for example **Best**, **Panoramic** or **Favorites**), time range, group filter and search. Change the gallery view to export other photos. The dialog and the **Export now** button show how many photos will be written.

Export Photos writes only when **Export now** is clicked. It does not run automatically after a run.

Up to three local workers:

- decode and correct each photo
- estimate neutral white balance from the ice
- apply a limited percentile contrast stretch
- lift dark midtones
- protect shaded eyes behind helmet cages
- soften distracting rink backgrounds around the main player
- write a high-quality JPEG outside the source folder

If the global correction would darken an already shaded eye area, the shadow guard gently lifts shadows around the main player's visible eyes. It skips uncertain detections, tiny or partially cropped eye regions and well-lit faces. Use the Loupe's **Before/After** view to preview the correction.

Over the Loupe photo, scroll up to zoom in and down to return to fit. Scroll left or right to move the Before/After divider when the enhancement preview is visible.

**Background blur** defaults to **Off**. It only activates on single-player portrait face closeups (`portrait_closeup` with a visible face) and applies a subtle defocus while keeping detected players, bulky hockey gear, and sticks sharp. In **Export Photos** or the Loupe preview pane (separately from color balancing), choose **Auto** to soften bright rink/board backgrounds or **On** to apply it on eligible portrait face closeups. The choice is remembered for all picks, even with auto-crop off. The Loupe shows whether blur was applied or skipped.

Output names include the Best rank (or overall rank for photos outside Best) and source photo name, for example `R0001_IMG_1234.jpg`. RAW+JPEG pairs use the JPEG. RAW-only picks use the embedded camera JPEG.

When the picks span multiple detected games, Export Photos writes each game's picks to its own subfolder, named by its start time in UTC (`YYYY-MM-DD_HH-mm-ss`, for example `2026-01-17_18-30-00`). The names sort chronologically and distinguish games played on the same day. Picks without a detected game go into `Unknown game` in a multi-game export. Single-game exports write directly to the chosen folder.

With **All games** selected, each game is ranked on its own, so **Photos per game** applies to every game. Three games with a target of 200 give about 600 picks. Ranks restart at 1 in each game, so each game folder starts at `R0001`. The **Best** tab, the funnel target and the Export Photos dialog show the total and the number of games.

The export does not modify originals or ranking data.

## Editing operations in EXIF

Each exported JPEG records its edits as JSON in the EXIF `UserComment` field. The other EXIF fields that RinkRank writes do not change. Originals, including the copies in a workspace, never get this field.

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
