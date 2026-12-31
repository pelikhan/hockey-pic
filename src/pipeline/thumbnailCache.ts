export interface UrlDriver {
  createObjectURL(blob: Blob): string;
  revokeObjectURL(url: string): void;
}

const defaultUrlDriver: UrlDriver = {
  createObjectURL: (blob) => URL.createObjectURL(blob),
  revokeObjectURL: (url) => URL.revokeObjectURL(url),
};

/**
 * Bounded LRU cache for browser Blob `objectURL` handles.
 * Prevents multi-gigabyte memory retention when browsing 4,000–9,000 Canon game photos.
 */
export class ThumbnailObjectUrlCache {
  private readonly entries = new Map<string, string>();

  constructor(
    private readonly maxEntries = 600,
    private readonly driver: UrlDriver = defaultUrlDriver,
  ) {}

  get(photoId: string): string | undefined {
    const existing = this.entries.get(photoId);
    if (!existing) return undefined;
    // Refresh recency
    this.entries.delete(photoId);
    this.entries.set(photoId, existing);
    return existing;
  }

  getOrCreate(
    photoId: string,
    blob: Blob,
    protectedIds?: ReadonlySet<string>,
  ): string {
    const hit = this.get(photoId);
    if (hit) return hit;

    const url = this.driver.createObjectURL(blob);
    this.entries.set(photoId, url);
    this.evictIfNeeded(protectedIds);
    return url;
  }

  revoke(photoId: string): void {
    const url = this.entries.get(photoId);
    if (!url) return;
    this.entries.delete(photoId);
    this.driver.revokeObjectURL(url);
  }

  clear(): void {
    for (const url of this.entries.values()) {
      this.driver.revokeObjectURL(url);
    }
    this.entries.clear();
  }

  get size(): number {
    return this.entries.size;
  }

  private evictIfNeeded(protectedIds?: ReadonlySet<string>): void {
    if (this.entries.size <= this.maxEntries) return;
    for (const [id, url] of this.entries.entries()) {
      if (this.entries.size <= this.maxEntries) break;
      if (protectedIds?.has(id)) continue;
      this.entries.delete(id);
      this.driver.revokeObjectURL(url);
    }
    // Hard fallback if all entries were marked protected
    while (this.entries.size > this.maxEntries * 1.5) {
      const oldest = this.entries.entries().next().value as
        | [string, string]
        | undefined;
      if (!oldest) break;
      this.entries.delete(oldest[0]);
      this.driver.revokeObjectURL(oldest[1]);
    }
  }
}
