const RAW_EXTENSIONS = ["cr3", "cr2", "dng", "nef", "nrw", "arw", "raf", "orf", "rw2", "pef", "srw"] as const;

export function isRawFileName(name: string): boolean {
  const extension = name.split(".").pop()?.toLowerCase();
  return extension !== undefined && RAW_EXTENSIONS.some((value) => value === extension);
}

export function rawExtensionPriority(extension: string): number | undefined {
  const index = RAW_EXTENSIONS.indexOf(extension as typeof RAW_EXTENSIONS[number]);
  return index < 0 ? undefined : RAW_EXTENSIONS.length - index;
}
