import type { PhotoRecord } from "../types";
import template from "./applePhotos.applescript?raw";

type PhotoSource = Pick<PhotoRecord, "relativePath" | "fileSize" | "lastModified">;

export function buildPhotosImportScript(selected: readonly PhotoSource[]): string {
  // Keep camera filenames strictly data, even if they contain AppleScript syntax.
  const entries = selected.map(({ relativePath, fileSize, lastModified }) => {
    const path = relativePath.split("/").map(encodeURIComponent).join("/");
    return `{"${path}", ${Number(fileSize)}, ${Number(lastModified)}}`;
  });
  return template.replace("(* SELECTED_FILES *)", entries.join(", ¬\n        "));
}

export function downloadPhotosImport(selected: readonly PhotoSource[]): void {
  const script = buildPhotosImportScript(selected);
  const url = URL.createObjectURL(new Blob([script], { type: "text/plain;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "Hockey Pic Import.applescript";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}
