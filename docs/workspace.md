# Photo workspace

A photo workspace is one folder for imported photos, exported photos, and a record of every decision. You can analyze its data files without RinkRank.

## Use a workspace

1. Choose **Open Workspace** (open folder icon) and select an empty folder or an existing workspace. RinkRank refuses other folders.
2. Choose **Import Photos** (folder with a down arrow) and select a card or folder. RinkRank copies the JPEG and RAW files and sorts them by game. It never changes the source. Importing stops a run in progress; press Run again after the import.
3. Open **Games** in the workspace toolbar. Check the games to run, review and export, or choose **Only** for a single game. Set your team's jersey color per game or for all checked games. The workspace remembers both the selection and the colors, including for later imports into those games.
4. Run, review and export as usual. Exports go to the `exports` folder.

Once copying starts, the progress bar estimates the time remaining and the local finish time based on the current import speed. For a large card, choose **Stop** to finish the current photo and keep the copies so far. To continue, choose **Import Photos** again and select the same card or folder, even after reopening the workspace. RinkRank skips existing copies, restores missing copies, and adds later photos of a game to its folder. For returning files with the same source path, size, and modification time, RinkRank checks small samples of the source and saved copy instead of reading both files in full. Older records without samples and files that don't pass the quick check still use full verification, which keeps same-name photos with different content separate. Changes confined to unsampled bytes can go unnoticed by the quick check.

Import and export results pop up in the bottom corner. Choose **Close** to dismiss them.

After a page reload, the browser may ask for access to the folder again. Until you choose **Reconnect**, new decisions wait in this browser.

**Open SD Card / Folder** still works without a workspace. Decisions made there are not recorded in a workspace.

## Use a hard drive or removable drive

The workspace can be on any drive that your computer can write to, including an external one. Select an empty drive, or make a folder on it.

- **Disconnect**: eject the drive before you unplug it. If it disconnects while you work, new decisions wait in this browser. Connect the drive and choose **Reconnect** or **Retry**. If it disconnects during an import, import the same photos again to finish.
- **Use another computer**: connect the drive and choose **Open Workspace**. Photos, decisions, ratings and exports are there. The analysis results are stored in the browser, so choose **Run** again to rank the photos on that computer.

## Check drive space

Choose **Photos** in the workspace toolbar to see how much space the originals in `games/` and copies in `exports/` use across all games. A JPEG and RAW pair counts as one photo but both files contribute to the total. Studio updates the totals when you open the workspace, import or export. Reopen the workspace after changing files outside Studio.

Chrome and Edge cannot read the free space on a selected drive. The browser's own storage quota is not a measurement of that drive. To enable a warning when **less than 10 GB** (10,000,000,000 bytes) is available:

1. Install [Node.js](https://nodejs.org/) 22 or newer. In **Photos**, choose **Download the local monitor**.
2. In a terminal in your downloads folder, run `node rinkrank-space.mjs "/path/to/workspace"` with the path to the folder containing `rinkrank-workspace.json`.
3. Leave the terminal open. Stop the monitor with Ctrl+C before ejecting the drive. Start it again when you reconnect.

The monitor checks the workspace volume every 15 seconds and replaces `data/drive-space.json` with the workspace ID, available bytes and check time. It does not read photos or use the network. The **Photos** button shows only photo usage if the monitor is absent or the reading is at least 45 seconds old. The warning does not block imports or exports.

## Folder layout

```text
My season/
  rinkrank-workspace.json
  games/
    2026-01-17_18-30-00/        start of the game, UTC
      100CANON/IMG_1234.JPG
      100CANON/IMG_1234.CR3
  exports/
    2026-01-17_18-30-00/
      R0001_IMG_1234.jpg
  previews/                      derived JPEGs with results
    2026-01-17_18-30-00/
      100CANON/IMG_1234.preview.jpg
  data/
    photos.jsonl
    annotations.jsonl
    results.jsonl
    drive-space.json             optional, latest reading only
```

Do not rename or move files in `games`, because the data files refer to them by path. Photos without a usable time go to `games/unsorted`.

## Data files

Each line in the three JSONL files is one JSON object. RinkRank only adds lines. Times are in UTC.

`photo` joins the three files. It is the path below `games` without the file extension, so a RAW and JPEG pair has one value. `game` is the name of the game folder.

### photos.jsonl

One line per imported file: `photo`, `game`, `file`, `original` (path on the card), `bytes`, `sha256`, `originalTime`, `importedAt` and `transaction`. New records for files larger than 12 KiB also include `sampleSha256`, the SHA-256 of the first, middle and last 4 KiB concatenated.

### annotations.jsonl

One line per photo for each change. Lines with the same `transaction` belong to one action, such as a bulk edit.

```json
{"v":1,"id":"…","transaction":"…","at":"2026-01-18T09:12:44.120Z","type":"edit","action":"apply","label":"Favorited IMG_1234.JPG","game":"2026-01-17_18-30-00","photo":"2026-01-17_18-30-00/100CANON/IMG_1234","before":{"operatorDecision":"auto","starRating":0},"after":{"operatorDecision":"pick","starRating":4}}
```

| `type` | Meaning |
| --- | --- |
| `edit` | A decision, rating, player, crop or other photo edit. `action` is `apply`, `undo` or `redo`. |
| `jersey` | Our team's jersey color. In addition to changed photos, a row with `photo: null` records the game default in `after.teamJersey` (`white`, `color` or `null` to clear). |
| `reset` | Decisions cleared with **Reset**. |
| `game` | A game included or excluded with **Games**. |
| `import` | An import, with its counts in `details`. |
| `run` | A completed run, with its settings in `details`. |
| `export` | An exported photo, with its file and edits in `details`. |

`before` and `after` contain only the fields that changed. `null` means that the field has no value. An undo adds a line and does not remove the original line. To get the current value of a field, use the last line that has it in `after`. `photo` is `null` for lines about a whole run, import or game.

### results.jsonl

One line per photo for each completed run: `run`, `score`, `scores`, `rank`, `selected`, `reason`, `burst`, `decision`, `stars` and more. `run` is the `transaction` of the `run` line in `annotations.jsonl`.

## Example

This [DuckDB](https://duckdb.org) query, run from the workspace folder, compares the selection of the last run with your decisions:

```sql
WITH last_run AS (
  SELECT * FROM 'data/results.jsonl'
  QUALIFY row_number() OVER (PARTITION BY photo ORDER BY "at" DESC) = 1
), decisions AS (
  SELECT photo, arg_max(after->>'operatorDecision', "at") AS decision
  FROM read_json('data/annotations.jsonl', columns = {photo: 'VARCHAR', 'at': 'TIMESTAMP', after: 'JSON'})
  WHERE (after->>'operatorDecision') IS NOT NULL
  GROUP BY photo
)
SELECT r.game, r.selected, d.decision, count(*) AS photos
FROM last_run r LEFT JOIN decisions d USING (photo)
GROUP BY ALL ORDER BY ALL;
```

Exported JPEGs also record their edits. See [Editing operations in EXIF](export-and-metadata.md#editing-operations-in-exif).

The data files can contain player names. See [Privacy](privacy.md).

## Result previews

When you can write to the workspace, RinkRank saves each analyzed or edited photo's results in a small preview JPEG in `previews/`, such as `previews/2026-01-17_18-30-00/100CANON/IMG_1234.preview.jpg`. The results are JSON in the EXIF `UserComment` field. This happens in the background after a run, an edit, an undo or a reset. The status line shows how many previews remain. Keep the page open until it finishes.

```json
{"app":"RinkRank","type":"results","v":1,"preview":true,"original":"games/2026-01-17_18-30-00/100CANON/IMG_1234.JPG","decision":"pick","stars":4,"score":87.5,"rank":3,"selected":true,"pick":2,"reason":"…"}
```

- **The original is authoritative.** A preview is a derived, reduced copy for display and for storing results. Do not use it in place of the original.
- RinkRank never changes the photos in `games` or on your card.
- The record has no player names. To read it, run `exiftool -UserComment IMG_1234.preview.jpg`.
- `score`, `rank` and `selected` are from the last time that preview was saved. An edit to one photo does not update the ranks saved in other previews. `results.jsonl` has the full run.
- RinkRank does not read results back from the previews. Decisions still come from `annotations.jsonl`.
- You can delete `previews/`. RinkRank writes a preview again after the next run or edit of that photo.
