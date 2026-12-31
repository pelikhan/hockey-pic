# OneDrive photo transfer scripts

## Download a shared photo collection

On macOS with Node.js 22.18+ and Google Chrome, install the npm dependencies and pass the original anonymous SharePoint sharing URL and a destination outside the repository:

```sh
npm ci
node scripts/download-onedrive-photos.mjs 'SHARE_URL' /path/to/local/photos
```

The script opens a temporary Chrome Incognito profile, prompts for the share password without echoing it, and downloads each nonempty top-level folder separately. It extracts photos while preserving subfolders and skips existing destination folders without overwriting them. Use a fresh destination to fetch updated copies of previously downloaded folders. Add `--folder 'EXACT FOLDER NAME'` to retrieve just one folder.

## Upload from Enhance output

With Node.js 22.18+, pass the Enhance output folder (or another photo folder), the Microsoft Graph ID of the destination drive, and the destination folder's `driveItem.id`:

```sh
node scripts/upload-photos.mjs \
  --source "/path/to/enhanced photos" --drive-id "DRIVE_ID" --folder-id "FOLDER_ID" --dry-run
```

To find the IDs, use [Graph Explorer](https://developer.microsoft.com/graph/graph-explorer) while signed in. Start with `GET /me/drive` for OneDrive or `GET /sites/{site-id}/drives` for SharePoint, then use `GET /drives/{drive-id}/root:/path/to/folder` for the folder (`GET /drives/{drive-id}/root` for the drive root).

Dry-run lists eligible files and sizes without a token or network access. For a live upload, make a fresh Microsoft Graph access token available in the `MS_GRAPH_ACCESS_TOKEN` environment variable from your approved OAuth client or secret manager, then omit `--dry-run`. For delegated access use `Files.ReadWrite` where sufficient; shared libraries can require a broader permission such as `Files.ReadWrite.All` as well as edit access for the signed-in account. An anonymous read link does not grant upload rights. Do not put the token on the command line or in shell history, and unset it after use.

The uploader selects visible, top-level regular image files by extension, ignores subfolders and symlinks, and stops on errors or same-name conflicts without overwriting files. After an interruption, check the destination and retry with only the missing files.

Run the offline transfer tests with `node --test scripts/*.test.mjs`.
