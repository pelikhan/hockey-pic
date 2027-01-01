import { SNOKING_ORGANIZATION, type PhotoRecord } from "../types";
import { FUNNEL_STEPS } from "./filterFunnel";
import {
  DEFAULT_GALLERY_VIEW,
  GALLERY_SORTS,
  type GalleryFilter,
  type GalleryView,
} from "./photoPresentation";

export interface GalleryLink extends Pick<GalleryView, "filter" | "sort" | "reverse"> {
  organization: typeof SNOKING_ORGANIZATION.id;
  /** A partial cache may number games differently from the full card. */
  game: number | null;
  photo: string | null;
}

const filters: readonly GalleryFilter[] = [
  "selected", "panoramic", "off_balance", "all", "assigned", "favorites", "rejected",
  ...FUNNEL_STEPS.filter((step) => step !== "captured" && step !== "selected"),
  ...FUNNEL_STEPS.filter((step) => step !== "captured").map((step) => `dropped:${step}` as const),
];
// Before Layer 1, the fingerprint is a relative path, size and timestamp, not a digest.
const digest = /^[a-f0-9]{32}$/;

export function parseGalleryLink(hash: string): GalleryLink | null {
  if (!hash.startsWith("#") || hash.length > 512) return null;
  const params = new URLSearchParams(hash.slice(1));
  for (const key of params.keys()) {
    if (!["organization", "game", "filter", "sort", "reverse", "photo"].includes(key) || params.getAll(key).length !== 1) {
      return null;
    }
  }
  if (params.get("organization") !== SNOKING_ORGANIZATION.id) return null;
  const start = params.get("game");
  const game = start === null ? null : Number(start);
  const photo = params.get("photo");
  const storedFilter = params.get("filter") ?? DEFAULT_GALLERY_VIEW.filter;
  const filter = /^(?:dropped:)?jersey(?:_ocr)?$/.test(storedFilter) ? DEFAULT_GALLERY_VIEW.filter
    : filters.find((f) => f === storedFilter);
  const sort = GALLERY_SORTS.find((s) => s.value === (params.get("sort") ?? DEFAULT_GALLERY_VIEW.sort))?.value;
  if (!filter || !sort) return null;
  if (start !== null && (!/^[1-9]\d{0,15}$/.test(start) || !Number.isSafeInteger(game))) return null;
  if (photo !== null && !digest.test(photo)) return null;
  if (params.has("reverse") && params.get("reverse") !== "1") return null;
  return {
    organization: SNOKING_ORGANIZATION.id, game, filter, sort, photo,
    ...(params.has("reverse") ? { reverse: true } : {}),
  };
}

export function galleryHash({ organization, game, filter, sort, reverse, photo }: GalleryLink): string {
  const params = new URLSearchParams({ organization, filter, sort });
  if (reverse) params.set("reverse", "1");
  if (game && game > 0 && Number.isSafeInteger(game)) params.set("game", String(game));
  if (photo && digest.test(photo)) params.set("photo", photo);
  return `#${params}`;
}

export function linkedPhoto(photos: readonly PhotoRecord[], fingerprint: string) {
  const matches = photos.filter((photo) => photo.fingerprint === fingerprint);
  if (matches.length !== 1) return null;
  const match = matches[0];
  // The Loupe uses IDs internally; even a unique digest must map to just one record.
  return photos.some((p) => p !== match && p.id === match.id) ? null : match;
}
