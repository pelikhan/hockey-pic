import os
import shutil
import stat
import sys
import tempfile
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath


IMAGE_EXTENSIONS = frozenset("""
    .jpg .jpeg .jpe .jfif .png .webp .heic .heif .avif .gif .bmp .tif .tiff
    .dng .cr2 .cr3 .arw .nef .raf
""".split())


def folded(value):
    return unicodedata.normalize("NFD", str(value)).casefold()


def safe_name(name):
    return (
        name not in {"", ".", ".."}
        and not any(c in name for c in "/\\:")
        and not any(ord(c) < 32 for c in name)
    )


def extract(archive, dest, folder, expected):
    if not safe_name(folder) or dest.is_symlink() or not dest.is_dir():
        raise ValueError("Invalid destination.")
    if any(folded(p.name) == folded(folder) for p in dest.iterdir()):
        raise ValueError("Folder already exists; refusing to overwrite.")

    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(prefix=".onedrive-", dir=dest) as tmp:
        root = Path(tmp) / folder
        root.mkdir()
        infos = z.infolist()
        if not infos:
            raise ValueError("Archive is empty.")
        wrapped = all(PurePosixPath(i.filename).parts[:1] == (folder,) for i in infos)
        photos, keys, direct, total, skipped = [], set(), set(), 0, 0
        for info in infos:
            parts = PurePosixPath(info.filename).parts
            mode = stat.S_IFMT(info.external_attr >> 16)
            if (
                not parts or any(not safe_name(p) for p in parts)
                or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
            ):
                raise ValueError("Archive contains an unsafe entry.")
            if wrapped:
                parts = parts[1:]
            if not parts and info.is_dir():
                continue
            if not parts:
                raise ValueError("Archive entry lacks a filename.")
            direct.add(parts[0])
            if info.is_dir():
                continue
            rel = Path(*parts)
            if rel.suffix.lower() not in IMAGE_EXTENSIONS:
                skipped += 1
                continue
            key = folded(rel)
            if key in keys or info.file_size == 0:
                raise ValueError("Archive contains a duplicate or empty photo.")
            keys.add(key)
            photos.append((info, rel))
            total += info.file_size

        if len(direct) < expected:
            raise ValueError(f"Archive contains {len(direct)} direct entries, fewer than OneDrive lists ({expected}).")
        if not photos:
            raise ValueError("Archive contains no supported photos.")
        if total > shutil.disk_usage(root).free:
            raise ValueError("Insufficient free disk space.")

        for info, rel in photos:
            output = root / rel
            output.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, output.open("xb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if output.stat().st_size != info.file_size:
                raise ValueError(f"Extracted size differs for {rel}.")
            stamp = datetime(*info.date_time).timestamp()
            os.utime(output, (stamp, stamp))

        final = dest / folder
        final.mkdir()
        # Publish only after all photos pass ZIP CRC and size checks.
        try:
            root.replace(final)
        except OSError:
            final.rmdir()
            raise
        print(f"Saved {folder}: {len(photos)} verified photos, {total} bytes, {skipped} nonphoto files skipped.")


if __name__ == "__main__":
    try:
        archive_path, destination, folder_name, expected_count = sys.argv[1:]
        extract(Path(archive_path), Path(destination), folder_name, int(expected_count))
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        sys.exit(str(error))
