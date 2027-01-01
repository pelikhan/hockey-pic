import type { PhotoRecord } from "../types";

export type ReviewFilter = "unreviewed" | "reviewed" | "corrected" | "flagged";

export interface HumanReviewEvent {
  id: string;
  timestamp: number;
  kind: "confirmation" | "annotation" | "correction" | "flag";
  fields: string[];
  changes: Array<{ field: string; before: unknown; after: unknown }>;
  comparisons: Array<{ action: string; preferredOver: string[]; tie: boolean }>;
  note?: string;
  reconsider: boolean;
  assessment: {
    score: number;
    selected: boolean;
    burstLeader: boolean;
    sharpness: number;
    semantic: PhotoRecord["layer3"];
    version: { build: string | null; prompt: number | null };
  };
}

export interface HumanReview {
  confirmedAt?: number;
  corrected: boolean;
  events: HumanReviewEvent[];
}

export const isHumanReviewed = (photo: PhotoRecord) => photo.humanReview?.confirmedAt !== undefined;

/** Status choices are OR-ed together; other gallery constraints are AND-ed with them. */
export function matchesReviewFilters(photo: PhotoRecord, filters: readonly ReviewFilter[] = []) {
  return filters.length === 0 || filters.some((filter) => {
    switch (filter) {
      case "unreviewed": return !isHumanReviewed(photo);
      case "reviewed": return isHumanReviewed(photo);
      case "corrected": return photo.humanReview?.corrected === true;
      case "flagged": return photo.reviewReconsider === true;
    }
  });
}

export function reviewProgress(photos: readonly PhotoRecord[]) {
  return {
    total: photos.length,
    reviewed: photos.filter(isHumanReviewed).length,
    corrected: photos.filter((p) => p.humanReview?.corrected).length,
    flagged: photos.filter((p) => p.reviewReconsider).length,
  };
}

export function nextUnreviewed(photos: readonly PhotoRecord[], currentId: string) {
  const index = photos.findIndex((p) => p.id === currentId);
  for (let offset = 1; offset <= photos.length; offset++) {
    const photo = photos[(index + offset) % photos.length];
    if (photo.id !== currentId && !isHumanReviewed(photo)) return photo;
  }
}

export interface ReviewPosition {
  photoId: string;
  activeFrameId?: string;
  orderedIds: string[];
  updatedAt: number;
}
