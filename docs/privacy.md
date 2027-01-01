# Privacy and browser requirements

## Supported browsers

Hockey Pic Studio requires Google Chrome or Microsoft Edge 124 or newer. Startup checks verify:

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

The studio does not upload photos or roster edits. It can save a learning library in a browser or in a private folder selected outside the camera card.

Browser caches may include:

- downloaded model weights and configuration
- previews
- session checkpoints
- rankings and selections
- roster edits
- learning records and settings
- folder permissions

Models are downloaded from public Hugging Face repositories on first use. Each completed file is cached in IndexedDB when possible. The studio still shows loading progress when it reads cached files and creates a new inference session. Interrupted files, failed cache writes (for example, when storage is full), and evicted files must be downloaded again.

## Clearing browser data

After synchronizing pending learning changes, open **System check** in the header and choose **Clear all databases**. Confirming deletes every IndexedDB database in this deployment's namespace: cached models, sessions, selections, player assignments, previews, folder handles, settings, preferences, roster edits, and the learning library. Close other studio tabs if asked; they release their databases automatically.

This does not delete photos or folders on disk.

## Roster privacy

Roster CSVs under `rosters/` become part of the published site. They are public to anyone who opens the deployment. Use only the minimum names needed for the team, and do not add full names of minors.
