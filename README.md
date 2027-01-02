# RinkRank

RinkRank is a browser-based culling and ranking tool for youth hockey photography. It runs **WebGPU and File System Access** workloads locally in Chrome or Edge, so photos and player labels do not get uploaded.

The [social preview PNG](public/rinkrank-social.png) is sized for GitHub's repository social preview. Its editable source is [the banner SVG](assets/rinkrank-social.svg).

## Quick start

1. Open the [deployed studio](https://pelikhan.github.io/rinkrank/) in Chrome or Edge 124+.
2. Choose a team from the **Team** picker.
3. Open a game folder or Canon SD card. Once selected, use the drive icon in the header to switch folders.
4. Check the sample photos and choose **White** or **Color** for your team, then click **Run** beside the phase status. For **All games**, set a jersey for each game first.
5. Review the gallery or Loupe, mark favorites and exclusions, and save metadata to the originals.

**Background ranking:** You can switch tabs during a run. If you hide or close Studio, its service worker can continue reading photos and saving previews and initial measurements while folder access lasts. Studio waits for active runs and background captures to finish before applying updates. The browser can stop that work at any time. After closing Studio, reopen it and press **Run** to reuse saved captures and finish model analysis and ranking. Reconnect the folder if prompted.

**Working offline:** Open Studio online first and let the site finish caching. Before heading to the rink, run the ranking steps you plan to use so their models download, then try reopening Studio without a connection in the same browser profile. Missing or evicted models need a connection.

To keep photos, exports and decisions together, choose **Open Workspace** and then **Import Photos** instead of step 3. The **Photos** button shows workspace storage usage. Enable the [local drive monitor](docs/workspace.md#check-drive-space) for a warning below 10 GB free.

On a card with multiple games, use **Games** to uncheck games you want to ignore. Select them again to include them; the selection lasts while the card is open.

Before capture, the empty gallery shows up to four source previews from the selected game or games. These are samples, not ranked results.

Open **Scoring controls** with the chevron to adjust scoring weights, the blur gate, auto-crop aggressiveness, or portfolio quotas. The pane starts collapsed, and closing it keeps your settings.

Toggle **List view** for compact previews. Choose a **Sort** field and click **Ascending** or **Descending** to reverse the order. Check individual rows or **Select all** matching photos, including those offscreen, then apply a decision or star rating. **Undo** reverses the whole batch. Click a preview to open the Loupe.

In the **Loupe**, press **J** to enter a jersey number and optional name, such as `#14 Alex`. New runs do not identify players automatically; existing matches stay available. Use the gallery's **Assigned** filter to show photos with a manual assignment or saved match from your team.

### Keyboard-first review

The Loupe shows AI suggestions separately from human decisions, with shortcuts beside the controls. Open **Keyboard shortcuts** to rebind the single shared map; there is no legacy preset or hidden alias. Text fields keep native editing keys.

| Default keys | Action |
| --- | --- |
| Left / Right | Previous / next queued photo |
| Up / Down | Previous / next burst frame, including filtered alternatives |
| R / N | Confirm human review / next unreviewed |
| F / X / B / T / U | Favorite / exclude / blurry / wrong team / clear decision |
| 0-5 | Human star rating |
| J / ; / G | Player and jersey / annotation / reconsider flag |
| S / D / K | Replace the burst recommendation / keep a distinct moment / select a comparison frame |
| Q / = / - | Toggle pinned burst comparison / synchronized zoom in / out |
| Shift + arrow keys | Pan both comparison photos together |
| H / backslash / I | Hide image overlays / collapse right-hand details / collapse secondary review tools |
| A | Toggle optional auto-advance |
| Ctrl/Cmd+Z / Ctrl/Cmd+Shift+Z | Undo / redo |

The burst filmstrip stays visible when secondary review tools are collapsed. **Review tools** starts collapsed and remembers its state, as does the right-hand **Details** pane. Player entry temporarily opens the tools and returns to the uncluttered view after saving or cancelling. To review with minimal chrome, collapse both sections and hide the image controls; keyboard review and burst comparison keep working.

Opening or comparing a photo never marks it reviewed. Confirmation, a saved annotation, or an explicit edit does. A reconsider flag alone does not. Human corrections, notes, timestamps, and the AI assessment/version at each decision are kept separately from live scores in browser storage, survive reranking and reloads, and participate in Undo/Redo. An explicit reset of analysis/operator data still clears them.

Gallery **Human review filters** combine review states with OR, then apply the existing game, gallery tab, search, time, and group filters with AND. Clear the review states to show all; choose **All** in the gallery to include photos outside Best. Progress is per game, and **Resume review** restores the queue and active burst frame after a restart. Notes and decisions save asynchronously; keep this browser's data to preserve them.

The **Captured** stage processes all photos in the game. If capture is paused, use **Resume capture** to process the remaining photos.

For a desktop, Apple Silicon macOS is recommended. WebGPU and the required browser APIs must be available.

If Action fails, choose **Report an issue** before starting another run. Review the diagnostics, then open the GitHub draft and add reproduction steps. The report includes the full commit SHA embedded when the website was built. No issue is submitted automatically. Keep photos, player information and paths out of public reports.

For local debugging, filter the browser console for `[hockey-pic]` to see the original WebGPU load error, model and adapter settings. A failed download can occur before GPU initialization.

## Main features

- **Local-only analysis**: previews, pose detection, semantic ranking, and exported photos stay in the browser and on folders you choose.
- **Five-stage ranking pipeline**: from camera JPEG previews and technical filtering through pose, semantic scoring, and the Best photos of each game (200 by default).
- **Team filtering**: the team preset and your selected jersey color help prioritize your team's photos.
- **Manual control**: favorites, exclusions, ratings, assignments, blur flags, and Loupe comparisons remain operator-controlled.
- **Photo workspace**: import photos into one folder, sorted by game, with a place for exports and JSONL files of all decisions for data analysis.
- **Optional learning**: improve rankings from your own culling decisions using a local, private learning library.
- **Export**: create enhanced JPEG copies of the photos shown in the gallery. Originals are never changed.

## Privacy

Photos are processed locally and are not uploaded by the studio. Studio does not ship player lists. Browser databases and learning data remain in the selected browser origin and folder.

See [Privacy and browser requirements](docs/privacy.md) for origin isolation and clearing local data.

## Built-in organization

Studio includes **SnoKing Jr Thunderbirds** as one organization with shared home and away jersey colors and crest details across divisions. For each game, use **Our jerseys** to choose **White** or **Color**. No roster or division selection is required.

## Documentation

- [Architecture and ranking pipeline](docs/architecture.md)
- [Privacy and browser requirements](docs/privacy.md)
- [Learning from culling decisions](docs/learning.md)
- [Photo workspace](docs/workspace.md)
- [Exporting photos](docs/export-and-metadata.md)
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
