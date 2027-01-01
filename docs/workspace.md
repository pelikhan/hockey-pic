# Photo workspace

A photo workspace is one folder for imported photos, exported photos, and a record of every decision. You can analyze its data files without RinkRank.

## Use a workspace

1. Choose **Open Workspace** and select an empty folder, or a workspace that you made before. RinkRank refuses other folders.
2. Choose **Import Photos** and select a card or folder. RinkRank copies the JPEG and RAW files and sorts them by game. It never changes the source.
3. Run, review and export as usual. Exports go to the `exports` folder.

You can import again at any time. Photos that are already in the workspace are skipped, and later photos of a game join its folder. If two photos have the same name but different content, RinkRank keeps both.

After a page reload, the browser may ask for access to the folder again. Until you choose **Reconnect**, new decisions wait in this browser.

**Open SD Card / Folder** still works without a workspace. Decisions made there are not recorded in a workspace.

## Use a hard drive or removable drive

The workspace can be on any drive that your computer can write to, including an external one. Select an empty drive, or make a folder on it.

- **Disconnect**: eject the drive before you unplug it. If it disconnects while you work, new decisions wait in this browser. Connect the drive and choose **Reconnect** or **Retry**. If it disconnects during an import, import the same photos again to finish.
- **Use another computer**: connect the drive and choose **Open Workspace**. Photos, decisions, ratings and exports are there. The analysis results are stored in the browser, so choose **Run** again to rank the photos on that computer.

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
  data/
    photos.jsonl
    annotations.jsonl
    results.jsonl
```

Do not rename or move files in `games`, because the data files refer to them by path. Photos without a usable time go to `games/unsorted`.

## Data files

Each line is one JSON object. RinkRank only adds lines. Times are in UTC.

`photo` joins the three files. It is the path below `games` without the file extension, so a RAW and JPEG pair has one value. `game` is the name of the game folder.

### photos.jsonl

One line per imported file: `photo`, `game`, `file`, `original` (path on the card), `bytes`, `sha256`, `originalTime`, `importedAt` and `transaction`.

### annotations.jsonl

One line per photo for each change. Lines with the same `transaction` belong to one action, such as a bulk edit.

```json
{"v":1,"id":"…","transaction":"…","at":"2026-01-18T09:12:44.120Z","type":"edit","action":"apply","label":"Favorited IMG_1234.JPG","game":"2026-01-17_18-30-00","photo":"2026-01-17_18-30-00/100CANON/IMG_1234","before":{"operatorDecision":"auto","starRating":0},"after":{"operatorDecision":"pick","starRating":4}}
```

| `type` | Meaning |
| --- | --- |
| `edit` | A decision, rating, player, crop or other photo edit. `action` is `apply`, `undo` or `redo`. |
| `jersey` | The jersey color of our team in a game. |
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
