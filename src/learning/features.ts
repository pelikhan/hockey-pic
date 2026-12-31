import { InferenceWorkerClient, type WorkerLike } from "../pipeline/workerClient";
import { DEFAULT_PIPELINE_CONFIG, type Layer2PoseAnalysis, type PhotoRecord } from "../types";
import type { PhotoFeatures } from "./contracts";

export const FEATURE_VERSION = "hockey-3";
export const LEGACY_FEATURE_VERSION = "hockey-2";
export const ENCODER_ID = DEFAULT_PIPELINE_CONFIG.siglipModelId;
const DEFAULT_PADDING = 0.2;
const preprocessingVersion = (padding: number) => `rgb256-pooler-fp32-l2-v1-pad${padding}`;
export const PREPROCESSING_VERSION = preprocessingVersion(DEFAULT_PADDING);

type Measurement = number | null | undefined;
const scale = (value: Measurement, max = 100) => value == null ? undefined : value / max;
const indicator = (value: boolean | null | undefined) => value == null ? undefined : Number(value);
const stops = (value: Measurement, reference: number, range: number) =>
  value != null && value > 0 ? Math.log2(value / reference) / range : undefined;

function realSubject(pose?: Layer2PoseAnalysis | null) {
  return pose?.playerCount && !pose.fallbackReason && pose.primarySubjectBox ? pose : undefined;
}

type FeatureSource = Partial<Pick<PhotoRecord,
  "id" | "layer1" | "layer2" | "layer3" | "exif" | "burstSize" | "burstIndex" | "panoramicAction"
>>;

// This order is the persisted numerical schema. Never derive inputs from the
// operator's edits, roster, selection, ranks or the model being trained.
function measurements(source: FeatureSource) {
  const {
    layer1: frame,
    layer2: analysis,
    layer3: semantic,
    exif,
    burstSize,
    burstIndex,
    panoramicAction,
  } = source;
  const pose = realSubject(analysis);
  const box = pose?.primarySubjectBox;
  const points = pose?.primaryKeypoints;
  const scores = pose?.poseScores;
  const orientation = pose?.faceOrientation === "unknown" ? undefined : pose?.faceOrientation;
  const siglip = semantic?.siglipFallbackReason ? undefined : semantic;
  const vlm = semantic?.vlmAnalyzed ? semantic : undefined;
  const pano = analysis?.fallbackReason ? undefined : panoramicAction;
  const panoScore = pano?.scoreBreakdown;
  const corridor = pano?.corridor;
  const shooterSharp = pano?.shooter?.sharpnessHiRes ?? pano?.shooter?.sharpnessPreview;
  const goalieSharp = pano?.goalie?.sharpnessHiRes ?? pano?.goalie?.sharpnessPreview;
  const group = pose?.groupInteraction ?? undefined;
  const groupModel = group?.modelFeatureSummary;
  const groupJerseyColors = group
    ? [...group.subjects, ...(group.excludedSubjects ?? [])]
        .map((s) => s.team.jerseyColor)
        .filter((c): c is "white" | "color" => c === "white" || c === "color")
    : [];
  return {
    shutterSpeed: stops(exif?.exposureTimeSec, 1, -14),
    aperture: stops(exif?.fNumber, 1, 5),
    iso: stops(exif?.iso, 50, 12),
    focalLength: scale(exif?.focalLengthMm, 600),
    burstSize: scale(burstSize, 30),
    burstPosition: burstSize != null && burstSize > 1 && burstIndex != null
      ? burstIndex / (burstSize - 1)
      : undefined,
    obstruction: frame?.foregroundObstructionRatio,
    opticalMotion: scale(frame?.opticalMotionScore),
    exposure: scale(frame?.exposureScore),
    technicalQuality: scale(frame?.technicalQuality),
    playerCount: analysis?.fallbackReason ? undefined : scale(analysis?.playerCount, 12),
    playerSharpness: scale(pose?.playerSharpnessScore),
    headSharpness: scale(pose?.headSharpnessScore),
    eyeDetail: scale(pose?.eyeDetailScore),
    torsoSharpness: scale(pose?.torsoSharpnessScore),
    subjectSharpness: scale(pose?.subjectSharpnessScore),
    subjectFocus: scale(pose?.subjectFocusRatio, 5),
    subjectBackgroundBlur: scale(pose?.subjectBackgroundBlurRatio, 5),
    playerExposure: scale(pose?.playerExposureScore),
    faceEyes: scale(pose?.faceEyeScore),
    eyesVisible: indicator(pose?.eyesVisible),
    frontal: indicator(orientation && orientation === "frontal"),
    away: indicator(orientation && orientation === "away"),
    framing: scale(pose?.framingScore),
    wholeBody: indicator(pose && pose.framingType === "whole_body"),
    portrait: indicator(pose && pose.framingType === "portrait_closeup"),
    awkwardCrop: indicator(pose && pose.framingType === "awkward_crop"),
    subjectArea: box ? (box.x2 - box.x1) * (box.y2 - box.y1) : undefined,
    subjectCenterX: box ? (box.x1 + box.x2) / 2 : undefined,
    subjectCenterY: box ? (box.y1 + box.y2) / 2 : undefined,
    edgeMargin: box ? Math.min(box.x1, box.y1, 1 - box.x2, 1 - box.y2) : undefined,
    visibleKeypoints: points?.length ? points.filter(p => p.score >= 0.35).length / points.length : undefined,
    poseMovement: scale(pose?.poseMovementScore),
    poseAesthetic: scale(pose?.poseAestheticScore),
    onSkates: scale(scores?.onSkates),
    skatingStride: scale(scores?.skatingStride),
    shootingReach: scale(scores?.shootingReach),
    collision: scale(scores?.collision),
    falling: scale(scores?.falling),
    flying: scale(scores?.flying),
    goalieSave: scale(scores?.goalieSave),
    celebration: scale(scores?.celebration),
    siglipAction: scale(siglip?.siglipActionScore),
    siglipPortrait: scale(siglip?.siglipPortraitScore),
    siglipFraming: scale(siglip?.siglipFramingScore),
    vlmCoolness: scale(vlm?.vlmCoolnessScore),
    vlmEyesVisible: indicator(vlm?.vlmFaceEyesVisible),
    // Panoramic Action (hockey-3) — strictly objective image/pipeline features, never operator overrides.
    panoGeomScore: scale(pano?.geomScore, 1),
    panoScore: scale(panoScore?.panoramicScore),
    panoShooterSharpness: scale(shooterSharp),
    panoGoalieSharpness: scale(goalieSharp),
    panoJointSharpness: scale(panoScore?.jointSharpness),
    panoShootingPosture: scale(panoScore?.shootingPosture),
    panoGoalieReaction: scale(panoScore?.goalieReaction),
    panoCorridorSpan: corridor?.horizontalSpan,
    panoCorridorSlope: corridor?.slopeRatio,
    panoCorridorQuality: scale(corridor?.corridorQualityScore),
    panoDefenderCount: corridor ? scale(corridor.defenderIndices.length, 6) : undefined,
    panoHasGoalStructure: pano ? indicator(Boolean(pano.goalStructure)) : undefined,
    panoSiglipShotOnGoal: scale(siglip ? pano?.siglip?.panoShotOnGoalScore : undefined),
    panoSiglipActionStory: scale(siglip ? pano?.siglip?.panoActionStoryScore : undefined),
    // Multi-subject group interaction (hockey-3) — pure model measurements; zero operator-edit or roster leakage.
    groupSubjectCount: group
      ? scale(groupModel?.subjectCount ?? group.subjects.length, 3)
      : undefined,
    groupCompactness: scale(groupModel?.compactness ?? group?.geometry.groupCompactnessScore),
    groupScaleRatio: groupModel?.meanScaleRatio ?? group?.geometry.meanScaleRatio,
    groupMutualFacing: scale(groupModel?.mutualFacing ?? group?.geometry.mutualFacingScore),
    groupContactEmbrace: scale(groupModel?.contactEmbrace ?? group?.geometry.contactEmbraceScore),
    groupSameTeam:
      groupModel !== undefined
        ? (groupModel.sameTeamByColor ?? undefined)
        : groupJerseyColors.length >= 2
          ? Number(groupJerseyColors.every((c) => c === groupJerseyColors[0]))
          : undefined,
    groupMixedTeams:
      groupModel !== undefined
        ? (groupModel.mixedTeamsByColor ?? undefined)
        : groupJerseyColors.length >= 2
          ? Number(groupJerseyColors.includes("color") && groupJerseyColors.includes("white"))
          : undefined,
    groupWeightedSharpness: scale(
      groupModel !== undefined ? groupModel.weightedSharpness : group?.sharpness.weightedSharpness,
    ),
    groupMinSubjectSharpness: scale(
      groupModel !== undefined
        ? groupModel.minSubjectSharpness
        : group?.sharpness.minSubjectSharpness,
    ),
    groupSharpVisibleFaces: group
      ? (groupModel?.sharpVisibleFaceRatio ??
          group.sharpness.sharpVisibleFaceCount / Math.max(1, group.subjects.length))
      : undefined,
    groupInteractionScore: scale(
      groupModel?.groupInteractionScore ?? group?.groupInteractionScore,
    ),
    siglipCelebrationGroup: scale(siglip?.siglipGroup?.celebrationGroupScore),
    siglipSharedPortrait: scale(siglip?.siglipGroup?.sharedPortraitScore),
    siglipConnectionGroup: scale(siglip?.siglipGroup?.connectionGroupScore),
    siglipDuelGroup: scale(siglip?.siglipGroup?.duelGroupScore),
  };
}

export const NUMERICAL_FEATURE_NAMES = Object.freeze(Object.keys(measurements({})));

/**
 * Backward-compatibly align a persisted `hockey-2` (or shorter `hockey-3`) feature record to
 * the current `hockey-3` schema by marking newly appended columns as missing (`missingFeatures[i] = 1`).
 */
export function migratePhotoFeatures(features: PhotoFeatures): PhotoFeatures {
  if (
    features.featureVersion === FEATURE_VERSION &&
    features.numericalFeatures.length === NUMERICAL_FEATURE_NAMES.length
  ) {
    return features;
  }
  if (
    (features.featureVersion !== LEGACY_FEATURE_VERSION &&
      features.featureVersion !== FEATURE_VERSION) ||
    features.numericalFeatures.length >= NUMERICAL_FEATURE_NAMES.length
  ) {
    return features;
  }
  const total = NUMERICAL_FEATURE_NAMES.length;
  const padded = new Float32Array(total);
  padded.set(features.numericalFeatures);
  const missing = new Uint8Array(total);
  missing.fill(1);
  missing.set(features.missingFeatures);
  return {
    ...features,
    featureVersion: FEATURE_VERSION,
    numericalFeatures: padded,
    missingFeatures: missing,
  };
}

function assemble(source: FeatureSource, padding = DEFAULT_PADDING): PhotoFeatures {
  const values = measurements(source);
  const columns = Object.values(values);
  return {
    photoId: source.id ?? "",
    featureVersion: FEATURE_VERSION,
    encoderId: ENCODER_ID,
    preprocessingVersion: preprocessingVersion(padding),
    numericalFeatures: Float32Array.from(columns, value =>
      value != null && Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0),
    missingFeatures: Uint8Array.from(columns, value => Number(!Number.isFinite(value))),
    provenance: {
      poseAvailable: !!realSubject(source.layer2),
      semanticModelAvailable: [
        values.siglipAction, values.siglipPortrait, values.siglipFraming, values.vlmCoolness, values.vlmEyesVisible,
      ].some(Number.isFinite),
      playerCropAvailable: false,
      editedDerivative: false,
    },
  };
}

export function numericalFeatures(photo: PhotoRecord): PhotoFeatures {
  return assemble(photo);
}

export class FeatureExtractor {
  private readonly client: InferenceWorkerClient;
  private readonly padding: number;

  constructor(options: { padding?: number; createWorker?: () => WorkerLike } = {}) {
    this.padding = options.padding ?? DEFAULT_PADDING;
    if (!Number.isFinite(this.padding) || this.padding < 0 || this.padding > 1) {
      throw new RangeError("Player padding must be between 0 and 1.");
    }
    this.client = new InferenceWorkerClient(options.createWorker);
  }

  /** Both historical and live inputs are oriented analysis previews, never original RAW files. */
  async extract(image: Blob, photo?: PhotoRecord, editedDerivative = false): Promise<PhotoFeatures> {
    const photoId = photo?.id ?? "";
    const result = await this.client.runSiglipEmbeddings({
      photoId,
      imageBlob: image,
      siglipModelId: ENCODER_ID,
      playerBox: realSubject(photo?.layer2)?.primarySubjectBox ?? null,
      padding: this.padding,
      measureFrame: !photo?.layer1,
      poseModelId: photo ? undefined : DEFAULT_PIPELINE_CONFIG.poseModelId,
    });
    const features = assemble({
      ...photo,
      layer1: photo?.layer1 ?? result.layer1,
      layer2: photo?.layer2 ?? result.layer2,
    }, this.padding);
    features.fullFrameEmbedding = result.fullFrameEmbedding;
    features.playerEmbedding = result.playerEmbedding;
    features.provenance.playerCropAvailable = !!result.playerEmbedding;
    features.provenance.editedDerivative = editedDerivative;
    return features;
  }

  terminate(): void {
    this.client.terminate();
  }
}
