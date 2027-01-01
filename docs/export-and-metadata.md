# Exporting photos

RinkRank never changes the original photos. **Export Photos** writes edited copies to a folder that you choose.

## Export Photos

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

Supported RAW extensions are CR3, CR2, DNG, NEF, NRW, ARW, RAF, ORF, RW2, PEF and SRW. RAW-only photos require an embedded JPEG preview. Export processes that JPEG at its native resolution, without the analysis preview's size limit; it does not develop sensor data or upscale a smaller embedded preview. Some cameras or RAW settings embed only a small JPEG, or none at all.

On-demand JPEG previews are prepared in a background worker and cached asynchronously in IndexedDB. Resized previews and native-resolution RAW previews have separate cache entries; changing the source file's size or modification time invalidates its entry. Exports still read the original file, not the preview cache.

Non-persistent diagnostic runs do not read or write this cache. Clearing a saved session also clears the on-demand preview cache; other sessions can regenerate their previews as needed.

When the picks span multiple detected games, Export Photos writes each game's picks to its own subfolder, named by its start time in UTC (`YYYY-MM-DD_HH-mm-ss`, for example `2026-01-17_18-30-00`). The names sort chronologically and distinguish games played on the same day. Picks without a detected game go into `Unknown game` in a multi-game export. Single-game exports write directly to the chosen folder.

With **All games** selected, each game is ranked on its own, so **Photos per game** applies to every game. Three games with a target of 200 give about 600 picks. Ranks restart at 1 in each game, so each game folder starts at `R0001`. The **Best** tab, the funnel target and the Export Photos dialog show the total and the number of games.

The export does not modify originals or ranking data.
