import { useEffect, useId, useMemo, useState } from "react";
import { HardDrive, TriangleAlert } from "lucide-react";
import type { DiscoveredAsset } from "../types";
import { scanDirectoryHandle } from "../lib/sdScanner";
import type { PhotoWorkspace } from "../lib/workspace";
import { DRIVE_CHECK_MS, LOW_SPACE_BYTES, formatSpace, photoUsage, readDriveSpace } from "../lib/workspaceStorage";
import { ActionButton } from "./ActionButton";

interface WorkspaceStorageProps {
  workspace: PhotoWorkspace;
  assets: ReadonlyMap<string, DiscoveredAsset>;
  exporting: boolean;
}

function usageText(usage: ReturnType<typeof photoUsage>) {
  const count = usage.files.toLocaleString("en-US");
  return `${formatSpace(usage.bytes)} in ${count} ${usage.files === 1 ? "file" : "files"}` +
    (usage.incomplete ? " (some files unreadable)" : "");
}

export function WorkspaceStorage({ workspace, assets, exporting }: WorkspaceStorageProps) {
  const id = useId();
  const originals = useMemo(() => photoUsage(assets.values()), [assets]);
  const [copies, setCopies] = useState<ReturnType<typeof photoUsage> | null>(null);
  const [exportError, setExportError] = useState(false);
  const [free, setFree] = useState<number | null>(null);
  const [driveError, setDriveError] = useState(false);

  useEffect(() => {
    if (exporting) return;
    let active = true;
    void scanDirectoryHandle(workspace.exports).then((files) => {
      if (!active) return;
      setCopies(photoUsage(files));
      setExportError(false);
    }).catch(() => {
      if (!active) return;
      setCopies(null);
      setExportError(true);
    });
    return () => { active = false; };
  }, [workspace, exporting]);

  useEffect(() => {
    let revision = 0;
    const refresh = async () => {
      const current = ++revision;
      try {
        const value = await readDriveSpace(workspace);
        if (current !== revision) return;
        setFree(value);
        setDriveError(false);
      } catch {
        if (current !== revision) return;
        setFree(null);
        setDriveError(true);
      }
    };
    void refresh();
    const timer = window.setInterval(refresh, DRIVE_CHECK_MS);
    window.addEventListener("focus", refresh);
    return () => {
      revision++;
      window.clearInterval(timer);
      window.removeEventListener("focus", refresh);
    };
  }, [workspace, exporting]);

  const low = free !== null && free < LOW_SPACE_BYTES;
  const total = formatSpace(originals.bytes + (copies?.bytes ?? 0));
  const partial = originals.incomplete || copies?.incomplete || !copies || exporting;
  return (
    <>
      <ActionButton
        popoverTarget={id}
        icon={low ? <TriangleAlert size={16} /> : <HardDrive size={16} />}
        className={low ? "workspace-storage--low" : ""}
        title="Workspace storage and drive monitoring"
      >
        Photos: {partial ? "at least " : ""}{total} · {low && "Low disk space: "}
        {free === null ? "Free space unknown" : `${formatSpace(free)} free`}
      </ActionButton>
      {low && <span role="alert" className="sr-only">Low disk space: less than 10 GB free on the workspace drive.</span>}
      <section id={id} popover="auto" className="finder-help" aria-label="Workspace storage">
        <h2>Workspace storage</h2>
        <p><strong>Originals ({originals.photos.toLocaleString("en-US")}):</strong> {usageText(originals)}</p>
        <p><strong>Exports:</strong> {exporting ? "Exporting..." : copies ? usageText(copies) :
          exportError ? "Could not read the exports folder." : "Checking..."}</p>
        <p className={low ? "hint--warn" : ""}>
          <strong>{low ? "Low disk space: " : "Workspace drive: "}</strong>
          {free !== null ? `${formatSpace(free)} free.` :
            driveError ? "Could not read the drive monitor." : "No recent reading."}
          {" "}Studio warns below 10 GB.
        </p>
        {free === null && (
          <>
            <p>
              Browsers cannot measure free space on a drive.{" "}
              <a href="./rinkrank-space.mjs" download>Download the local monitor</a> and run it with Node.js
              from your downloads folder, replacing the path with your workspace folder:
            </p>
            <code>node rinkrank-space.mjs "/path/to/workspace"</code>
          </>
        )}
        <p className="muted">The monitor updates every 15 seconds. Stop it with Ctrl+C before ejecting the drive.</p>
        <ActionButton popoverTarget={id} popoverTargetAction="hide">Close</ActionButton>
      </section>
    </>
  );
}
