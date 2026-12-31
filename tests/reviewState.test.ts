import { describe, expect, it } from "vitest";
import {
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type PhotoRecord,
} from "../src/types";
import { parseRosterCsv, DEFAULT_14UAA_ROSTER_CSV } from "../src/lib/roster";
import {
  applyManualJerseyOverride,
  applyOperatorDecision,
  DEFAULT_GALLERY_FILTER,
  filterAndSortPhotos,
  stepSelectionIndex,
  summarizeExportPlan,
} from "../src/pipeline/reviewState";

function makePhoto(id: string, overrides: Partial<PhotoRecord> = {}): PhotoRecord {
  return {
    id,
    sessionId: "s1",
    stemKey: id,
    fileName: `${id}.JPG`,
    rawFileName: null,
    relativePath: `DCIM/100EOS7D/${id}.JPG`,
    fingerprint: id,
    fileSize: 5_000_000,
    lastModified: 1700000000000,
    stageStatus: "layer3_scored",
    burstId: `burst-${id}`,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs: 1700000000000,
      exposureTimeSec: 0.001,
      shutterLabel: "1/1000",
      fNumber: 2.8,
      iso: 3200,
      focalLengthMm: 200,
      orientation: 1,
      cameraModel: "Canon EOS 7D Mark II",
      width: 5472,
      height: 3648,
    },
    layer1: {
      width: 5472,
      height: 3648,
      sharpnessScore: 85,
      globalSharpnessScore: 80,
      backgroundBlurRatio: 1.5,
      opticalMotionScore: 76,
      exposureScore: 82,
      technicalQuality: 84,
      dHashHex: "0123456789abcdef",
      dominantSwatchHex: "#1c3d72",
      isBlurry: false,
    },
    layer2: null,
    layer3: null,
    matchedPlayers: [],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    starRating: 4,
    sharpnessSubScore: 85,
    faceEyeSubScore: 80,
    movementSubScore: 78,
    framingSubScore: 82,
    editorialSubScore: 80,
    finalScore: 81,
    globalRank: 1,
    selectedForGame: true,
    selectionRank: 1,
    selectionReason: "top_ranked",
    ...overrides,
  };
}

describe("reviewState", () => {
  const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV);

  it("filters by tab, jersey number, and search query cleanly", () => {
    const photos = [
      makePhoto("P1", {
        finalScore: 92,
        selectionRank: 1,
        matchedPlayers: [
          {
            team: "North Stars 14UAA",
            jerseyNumber: "14",
            playerName: "Claire Tremblay",
            confidence: 0.95,
            isTargetTeam: true,
            isPrimary: true,
          },
        ],
      }),
      makePhoto("P2", {
        finalScore: 55,
        selectedForGame: false,
        selectionRank: null,
        stageStatus: "rejected_blur",
      }),
      makePhoto("P3", {
        finalScore: 80,
        selectionRank: 2,
        operatorDecision: "pick",
      }),
    ];

    expect(filterAndSortPhotos(photos, DEFAULT_GALLERY_FILTER).map((p) => p.id)).toEqual([
      "P1",
      "P3",
    ]);
    expect(
      filterAndSortPhotos(photos, {
        ...DEFAULT_GALLERY_FILTER,
        tab: "blurry",
      }).map((p) => p.id),
    ).toEqual(["P2"]);
    expect(
      filterAndSortPhotos(photos, {
        ...DEFAULT_GALLERY_FILTER,
        jerseyFilter: "14",
      }).map((p) => p.id),
    ).toEqual(["P1"]);
    expect(
      filterAndSortPhotos(photos, {
        ...DEFAULT_GALLERY_FILTER,
        searchQuery: "tremblay",
      }).map((p) => p.id),
    ).toEqual(["P1"]);
  });

  it("re-ranks when applying manual jersey overrides and operator decisions", () => {
    const photos = [
      makePhoto("P1", { finalScore: 82 }),
      makePhoto("P2", { finalScore: 76 }),
    ];

    const overridden = applyManualJerseyOverride(
      photos,
      "P2",
      "14",
      null,
      DEFAULT_SCORING_WEIGHTS,
      roster,
      DEFAULT_PORTFOLIO_CONFIG,
      "Sno-King Jr. Thunderbirds 14UAA",
    );
    const p2 = overridden.photos.find((p) => p.id === "P2")!;
    expect(p2.matchedPlayers[0]?.playerName).toBe("Claire Tremblay");

    const rejected = applyOperatorDecision(
      overridden.photos,
      "P1",
      "reject",
      DEFAULT_SCORING_WEIGHTS,
      roster,
      DEFAULT_PORTFOLIO_CONFIG,
      "Sno-King Jr. Thunderbirds 14UAA",
    );
    expect(rejected.photos.find((p) => p.id === "P1")?.selectedForGame).toBe(false);
    expect(rejected.photos.find((p) => p.id === "P2")?.selectedForGame).toBe(true);
  });

  it("steps keyboard navigation bounds and builds Finder export preview plan", () => {
    const photos = [makePhoto("A"), makePhoto("B"), makePhoto("C")];
    expect(stepSelectionIndex(null, photos, 1)).toBe("A");
    expect(stepSelectionIndex("A", photos, 1)).toBe("B");
    expect(stepSelectionIndex("C", photos, 1)).toBe("C");
    expect(stepSelectionIndex("A", photos, -1)).toBe("A");

    const plan = summarizeExportPlan(
      photos,
      roster,
      "Sno-King Jr. Thunderbirds 14UAA",
      DEFAULT_EXPORT_OPTIONS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    expect(plan.photoCount).toBe(3);
    expect(plan.totalEstimatedBytes).toBe(15_000_000);
    expect(plan.sampleFileNames[0]).toMatch(/^R0001_S\d+_/);
    expect(plan.missingRosterPlayers.length).toBe(16);
  });
});
