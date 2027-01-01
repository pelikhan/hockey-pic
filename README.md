# Hockey Pic Studio

Hockey Pic Studio is a browser-based culling and ranking tool for youth hockey photography. It runs **WebGPU and File System Access** workloads locally in Chrome or Edge, so photos and roster edits do not get uploaded.

## Quick start

1. Open the [deployed studio](https://pelikhan.github.io/hockey-pic/) in Chrome or Edge 124+.
2. Choose a team and verify or import its roster.
3. Open a game folder or Canon SD card.
4. Set the team's jersey color, then click **Run**.
5. Review the gallery or Loupe, mark favorites and exclusions, and save metadata to the originals.

Use the gallery's **Assigned** filter to show only photos with a manually assigned or automatically matched player from your team.

The roster strip shows each jersey number and its confirmed selection count. Click a jersey number to filter the gallery to that player.

The **Captured** stage defaults to processing all photos in the game. Set **Process up to** before running to process a smaller total, including any previously captured photos. Use **Resume capture** to process the remaining photos.

For a desktop, Apple Silicon macOS is recommended. WebGPU and the required browser APIs must be available.

If Jersey OCR or Action fails, choose **Report an issue** before starting another run. Review the diagnostics, then open the GitHub draft and add reproduction steps. The report includes the full commit SHA embedded when the website was built. No issue is submitted automatically. Keep photos, player information and paths out of public reports.

For local debugging, filter the browser console for `[hockey-pic]` to see the original WebGPU load error, model and adapter settings. A failed download can occur before GPU initialization.

## Main features

- **Local-only analysis**: previews, pose detection, semantic ranking, and selected-photo metadata stay in the browser and on folders you choose.
- **Five-stage ranking pipeline**: from Canon previews and technical filtering through pose, semantic scoring, and a 200-photo portfolio.
- **Roster-aware selection**: confirmed team-and-number reads help fill the roster; face recognition is never used.
- **Manual control**: favorites, exclusions, ratings, assignments, blur flags, and Loupe comparisons remain operator-controlled.
- **Optional learning**: improve rankings from your own culling decisions using a local, private learning library.
- **XMP and export workflows**: save ratings and keywords to original JPEGs, or create enhanced JPEG copies.

## Privacy

Photos are processed locally and are not uploaded by the studio. The published team rosters are available to anyone who can open the site, so add only first names and last initials for minors. Browser databases and learning data remain in the selected browser origin and folder.

See [Privacy and browser requirements](docs/privacy.md) for origin isolation and clearing local data.

## Included teams

The repository includes roster CSVs for:

- [14UAA](rosters/14UAA.csv)
- [18UC](rosters/18UC.csv)

Add or update a team with the `team,jersey_number,player_name,position` CSV format.

## Documentation

- [Architecture and ranking pipeline](docs/architecture.md)
- [Privacy and browser requirements](docs/privacy.md)
- [Learning from culling decisions](docs/learning.md)
- [Saving metadata and exporting photos](docs/export-and-metadata.md)
- [Development and testing](docs/development.md)
- [Ranking research and rollout plan](docs/hockey-ranking-plan.md)
- [Distinct burst selection proposal](docs/distinct-bursts.md)

The ranking proposals are not release guarantees and may describe experiments not yet in the live pipeline.

## Development

```bash
npm install
npm run dev
```

Run `npm run lint`, `npm run typecheck`, `npm run test:fast`, and `npm run build` for local verification. See [Development and testing](docs/development.md) for commands and CI behavior.
