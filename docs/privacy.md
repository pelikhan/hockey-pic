# Privacy and browser requirements

## Supported browsers

RinkRank requires Google Chrome or Microsoft Edge 124 or newer. Startup checks verify:

- `window.showDirectoryPicker` for the File System Access API
- WebGPU through `navigator.gpu` and adapter inspection
- Web Workers
- `OffscreenCanvas`
- IndexedDB

Apple Silicon macOS is recommended for the best tested performance, but the browser requirements are platform-independent.

## Origin isolation

GitHub Pages repositories share a browser origin at `https://<owner>.github.io/`. To prevent studio checkpoints from colliding across repositories, IndexedDB names include the deployment namespace. The studio keeps all of its data, including small preferences, in IndexedDB and does not use `localStorage`.

For example, `pelikhan/hockey-pic` uses names such as:

- `pelikhan__hockey-pic:idb:...` on GitHub Pages
- `hockey-pic:idb:...` on a local development server

## Data and photos

The studio does not upload photos or player labels. It can save a learning library in a browser or in a private folder selected outside the camera card.

Browser caches may include:

- static site files for offline use, stored in Cache Storage by deployment and build
- downloaded model weights and configuration
- previews
- session checkpoints
- rankings and selections
- manual player labels and saved photo matches
- learning records and settings
- folder permissions

Models are downloaded from public Hugging Face repositories on first use. Each completed file is cached in IndexedDB when possible. The studio still shows loading progress when it reads cached files and creates a new inference session. Interrupted files, failed cache writes (for example, when storage is full), and evicted files must be downloaded again.

Open **System check** to see the cached models, their files and sizes. **Clear downloaded models** removes only those files; models will download again when needed. Saved sessions, settings and photos are unaffected. Other open tabs may download models again.

A [photo workspace](workspace.md) is a folder that you choose. Its data files contain your decisions, file names, and the player names and jersey numbers that you assign. Check them before you share the folder. Exported JPEGs record the edits in EXIF, without player names. The [result previews](workspace.md#result-previews) in `previews/` are reduced copies of your photos.

## Clearing browser data

After synchronizing pending learning changes, select the **System check** icon beside the studio title and choose **Clear all databases**. Confirming deletes every IndexedDB database in this deployment's namespace: cached models, sessions, selections, player assignments, previews, folder handles, settings, preferences, and the learning library. Close other studio tabs if asked; they release their databases automatically.

This does not delete photos or folders on disk. Decisions that still wait to be written to a workspace are lost, so reconnect the workspace first.

## Team presets

The site includes team names but no player lists. Existing photo labels stay in your local browser or in the metadata files you have chosen to save.
