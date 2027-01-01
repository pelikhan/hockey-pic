# Saving metadata and exporting photos

## Update EXIF

**Update EXIF** (`⌘E`) writes metadata to selected original JPEG files. It does not modify image pixels or copy files.

The browser writes:

- XMP rating from 1–5
- a green label
- the `Selected-Top-200` keyword
- a caption and keywords containing player, jersey number, team, action, framing, and rank

Finder and Spotlight can index the keywords. Photo applications can read the ratings and label.

No metadata is written to RAW or CR3/CR2 files. Saving also updates JPEGs that were saved previously when the selection changes.

The save worker replaces only the metadata block at the start of the file. A file whose metadata has conflicting edits from another application is skipped and reported instead of overwritten.

The browser File System Access API cannot restore the operating system's file
modification time after writing. The application refreshes the current file time
for change detection; it is not the capture time or metadata-update time.
Before saving a JPEG without a reliable camera capture date, Hockey Pic stores
the best available original time, its source and precision, and the original
file modification time in the versioned XMP namespace
`https://github.com/pelikhan/hockey-pic/ns/1.0/`. Existing camera XMP dates
are retained. Camera EXIF capture dates take precedence over inferred times.
Keep backups of original photographs.

## Export Photos

Open **Export Photos → Choose output folder** and select a folder outside the source folder.

Export Photos writes the photos that the gallery shows: the current tab (for example **Best**, **Panoramic** or **Favorites**), time range, group filter and search. Change the gallery view to export other photos. The dialog and the **Export now** button show how many photos will be written.

Export Photos can write automatically after a run or only when **Export now** is clicked. An automatic export uses the gallery view at the end of the run.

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
