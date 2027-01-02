/**
 * Shared TypeScript contracts for RinkRank.
 * All pipeline layers, Web Workers, storage, ranker, and UI components conform to these types.
 */

export type SupportedContainerKind = "jpeg" | "cr3" | "cr2" | "raw" | "png" | "webp" | "heic";

export type HockeyAction =
  | "skating"
  | "shooting"
  | "passing"
  | "stickhandling"
  | "battle"
  | "checking"
  | "goalie_save"
  | "goal"
  | "celebration"
  | "penalty"
  | "scoreboard"
  | "faceoff"
  | "portrait"
  | "team"
  | "unknown";

export const ALLOWED_HOCKEY_ACTIONS: readonly HockeyAction[] = [
  "skating",
  "shooting",
  "passing",
  "stickhandling",
  "battle",
  "checking",
  "goalie_save",
  "goal",
  "celebration",
  "penalty",
  "scoreboard",
  "faceoff",
  "portrait",
  "team",
  "unknown",
] as const;

export type FramingType =
  | "whole_body"
  | "portrait_closeup"
  | "three_quarter"
  | "distant_wide"
  | "awkward_crop"
  | "no_subject";

export type PipelineStageStatus =
  | "discovered"
  | "rejected_blur"
  | "burst_duplicate"
  | "layer1_passed"
  | "layer2_scored"
  | "layer3_scored"
  | "error";

export type OperatorDecision = "auto" | "pick" | "reject";

export type BurstSelectionPolicy = "control" | "shadow" | "distinct-v1";

export type BurstDecisionReason =
  | "outside_scope"
  | "control_policy"
  | "operator_protected"
  | "insufficient_evidence"
  | "not_repeat"
  | "no_safe_alternative"
  | "different_pose"
  | "hockey_aesthetic";

export type SelectionReason =
  | "manual_pick"
  | "player_quota_1"
  | "player_quota_2"
  | "top_ranked"
  | "not_selected"
  | "excluded_blurry"
  | "excluded_review"
  | "excluded_wrong_team"
  | "excluded_manual";

export type CaptureTimeSource =
  | "exif_original"
  | "exif_digitized"
  | "xmp_original"
  | "preserved_original"
  | "exif_datetime"
  | "filesystem"
  | "unknown";

export interface CaptureTime {
  timestampMs: number | null;
  source: CaptureTimeSource;
  precisionMs: number | null;
  confidence: "high" | "medium" | "low" | "unknown";
  originalValue?: string;
  subsecondValue?: string;
  utcOffsetMinutes?: number;
  preservedSource?: CaptureTimeSource;
  originalFileModifiedTimeMs?: number;
}

export interface ExifMetadata {
  captureTimeMs: number | null;
  captureTime?: CaptureTime;
  timestampConflictMs?: number;
  exposureTimeSec: number | null;
  shutterLabel: string | null;
  fNumber: number | null;
  iso: number | null;
  focalLengthMm: number | null;
  orientation: number; // EXIF 1..8, defaults to 1
  cameraModel: string | null;
  width: number | null;
  height: number | null;
}

export interface ContainerInspection {
  kind: SupportedContainerKind;
  exif: ExifMetadata;
  previewBlob: Blob;
  previewHasOwnOrientation: boolean;
  previewByteOffset: number;
  previewByteLength: number;
}

export interface DiscoveredAsset {
  id: string;
  cachedIdentityMismatch?: boolean;
  stemKey: string;
  fileName: string;
  relativePath: string;
  primaryFile?: File;
  primaryHandle?: FileSystemFileHandle;
  primaryReadFailed?: boolean;
  rawFile?: File;
  rawHandle?: FileSystemFileHandle;
  rawFileName?: string;
  rawFileSize?: number;
  rawLastModified?: number;
  jpegFile?: File;
  jpegHandle?: FileSystemFileHandle;
  fileSize: number;
  lastModified: number;
  /** Original file time of a copied photo. Copies get a new `lastModified`. */
  cameraLastModified?: number;
}

export type EnhanceCropMode = "original" | "adaptive" | "none";

export type CropAggressiveness =
  | "conservative"
  | "balanced"
  | "aggressive"
  | "very_aggressive";

export const DEFAULT_CROP_AGGRESSIVENESS: CropAggressiveness = "balanced";

export const CROP_AGGRESSIVENESS_LEVELS: readonly CropAggressiveness[] = [
  "conservative",
  "balanced",
  "aggressive",
  "very_aggressive",
] as const;

export const CROP_AGGRESSIVENESS_LABELS: Record<CropAggressiveness, string> = {
  conservative: "Conservative",
  balanced: "Balanced",
  aggressive: "Aggressive",
  very_aggressive: "Very aggressive",
};

export interface SecondaryPlayerBox {
  box: BoundingBoxNormalized;
  score: number;
  isReferee?: boolean;
}

export interface SmartCropInput {
  mode: EnhanceCropMode;
  /** Global cropping aggressiveness preset (defaults to "balanced"). */
  aggressiveness?: CropAggressiveness;
  /** Per-photo operator tightness adjustment in [-100, +100] (negative = looser, positive = tighter). */
  cropAdjustment?: number;
  layer2: Layer2PoseAnalysis | null;
  actions?: HockeyAction[];
  iso?: number | null;
  foregroundObstructionRatio?: number;
  /** Operator opt-out of group-aware cropping (reverts to single-subject crop). */
  disableGroupAutoCrop?: boolean;
  /** Operator group category override for immediate crop recomputation before rerank. */
  manualGroupCategory?: GroupInteractionCategory | null;
  /** Operator-excluded subject IDs for immediate crop recomputation before rerank. */
  manualExcludedSubjectIds?: string[];
  panoramicAction?: PanoramicActionAnalysis | null;
  panoramicOverride?: PanoramicOperatorOverride | null;
}

export interface AutoCropResult {
  applied: boolean;
  reason: string;
  profile: string | null;
  rect: BoundingBoxNormalized;
  leadDirection: number;
  zoomFactor: number;
  aspectRatio: number;
  mode: EnhanceCropMode;
  aggressiveness?: CropAggressiveness;
  cropAdjustment?: number;
}

export type BackgroundBlurMode = "auto" | "on" | "off";

export interface BlurPlayerMask {
  box: BoundingBoxNormalized;
  keypoints?: Keypoint2D[] | null;
  eyeFocusBox?: BoundingBoxNormalized | null;
}

export interface BlurSubject extends BlurPlayerMask {
  mode: "auto" | "on";
  keypoints: Keypoint2D[] | null;
  eyeFocusBox: BoundingBoxNormalized | null;
  otherPlayers?: BlurPlayerMask[];
}

export interface EnhancementSource {
  original: FileSystemFileHandle | File;
  fileSize: number;
  lastModified: number;
  rank: number;
  crop?: SmartCropInput;
  cropDecision?: AutoCropResult;
  blurSubject?: BlurSubject;
  eyeBox?: BoundingBoxNormalized | null;
}

/** What an export changed. Stored in the JPEG, so it never names a player or a folder. */
export interface ExportEdits {
  app: "RinkRank";
  v: 1;
  source: string;
  /** Fractions of the upright source photo. Null keeps the full frame. */
  crop: {
    x: number;
    y: number;
    width: number;
    height: number;
    profile: string | null;
    /** Crop settings are null when the crop was supplied without them. */
    mode: EnhanceCropMode | null;
    aggressiveness: CropAggressiveness | null;
    adjustment: number | null;
  } | null;
  whiteBalance: { red: number; green: number; blue: number };
  toneBalanced: true;
  backgroundBlur: boolean;
}

export interface EnhancedPickResult {
  cropped: boolean;
  panoramic: boolean;
  /** Path below the destination folder. */
  file: string;
  edits: ExportEdits;
}

export interface EnhancementPreviewOptions {
  cropRect?: BoundingBoxNormalized | null;
  colorBalance?: boolean;
  blurSubject?: BlurSubject;
  eyeBox?: BoundingBoxNormalized | null;
  maxDim?: number;
}

export interface FullResolutionImage {
  bitmap: ImageBitmap;
  width: number;
  height: number;
  previewBlob: Blob;
}

export interface Layer1Metrics {
  width: number;
  height: number;
  foregroundObstructionRatio?: number; // Estimated frame fraction; absent on older runs
  /** 0..100 deterministic LED/arena scoreboard visual likelihood; absent on older runs. */
  scoreboardLikelihood?: number;
  opticalMotionScore: number;   // 0..100 panning blur + ice spray + shutter cue
  exposureScore: number;        // 0..100 ice-rink-tuned exposure & dynamic range
  technicalQuality: number;     // 0..100 exposure and motion priority before pose detection
  dHashHex: string;             // 16-char 64-bit difference hash
  dominantSwatchHex: string;    // Dominant non-ice foreground color hex (#rrggbb)
}

/**
 * COCO 17 keypoint indices:
 * 0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear,
 * 5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow,
 * 9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip,
 * 13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle
 */
export interface Keypoint2D {
  x: number; // Normalized 0..1
  y: number; // Normalized 0..1
  score: number; // 0..1 visibility/confidence
}

export interface BoundingBoxNormalized {
  x1: number; // 0..1
  y1: number; // 0..1
  x2: number; // 0..1
  y2: number; // 0..1
}

export interface PoseDetection {
  box: BoundingBoxNormalized;
  score: number;
  keypoints: Keypoint2D[]; // Length 17
}

/** In a hockey game one team wears white and the other wears a dark or strong color. */
export type JerseyColor = "white" | "color";

/** What the operator set for the game, and what was measured on the main player. */
export interface GameJersey {
  team: JerseyColor;
  mainPlayer: JerseyColor | null;
}

export type HockeyPoseArchetype =
  | "flying"
  | "falling"
  | "collision"
  | "goalie_save"
  | "celebration"
  | "shooting_reach"
  | "skating_stride"
  | "gliding_upright"
  | "portrait_upper"
  | "unknown";

export interface PoseArchetypeScores {
  onSkates: number;      // 0..100 upright/balanced on skates (vs. downed, flying, or butterfly)
  skatingStride: number; // 0..100 dynamic power stride, knee drive, edge lean
  shootingReach: number; // 0..100 shot wind-up, follow-through, or extended stick reach
  collision: number;     // 0..100 multi-player physical contact, board battle, or crease scrum
  falling: number;       // 0..100 down on the ice, sliding, tumbling, or ice pileup
  flying: number;        // 0..100 airborne leap, feet-off-ice lift, or horizontal diving lunge
  goalieSave: number;    // 0..100 goalie butterfly / pad split / crease save posture
  celebration: number;   // 0..100 arms-raised goal celebration emotion
}

export type PlayerFocusQuality =
  | "tack_sharp"
  | "sharp"
  | "soft"
  | "back_focused"
  | "blurry";

export type GroupSubjectRole = "primary" | "secondary" | "tertiary";

export type TeamAffiliation = "target" | "opponent" | "unknown";

export type TeamAffiliationSource =
  | "jersey_color_provisional"
  | "vlm_confirmed"
  | "roster_confirmed"
  | "operator_override"
  | "none";

export type GroupConfirmationState = "provisional" | "confirmed" | "operator_override";

export type GroupInteractionCategory =
  | "group_celebration"
  | "shared_portrait"
  | "player_connection"
  | "duel"
  | "coordinated_play"
  | "goal_mouth_action"
  | "group_reaction"
  | "incidental_group"
  | "unknown";

export const GROUP_INTERACTION_CATEGORIES: readonly GroupInteractionCategory[] = [
  "group_celebration",
  "shared_portrait",
  "player_connection",
  "duel",
  "coordinated_play",
  "goal_mouth_action",
  "group_reaction",
  "incidental_group",
  "unknown",
] as const;

export interface SubjectTeamAffiliation {
  affiliation: TeamAffiliation;
  confidence: number; // 0..1
  source: TeamAffiliationSource;
  jerseyColor?: JerseyColor | null;
  jerseyNumber?: string | null;
  playerName?: string | null;
}

export interface SubjectSharpnessMetrics {
  playerSharpnessScore: number | null;       // 0..100
  headSharpnessScore: number | null;         // 0..100
  eyeDetailScore: number | null;             // 0..100
  torsoSharpnessScore: number | null;        // 0..100
  subjectSharpnessScore: number | null;      // 0..100
  subjectFocusRatio: number | null;          // >1 sharper than background
  subjectBackgroundBlurRatio: number | null;
  playerFocusQuality: PlayerFocusQuality | null;
  sharpnessChecked: boolean;
}

export interface SubjectVisibilityMetrics {
  faceEyeScore: number; // 0..100
  eyesVisible: boolean;
  faceOrientation: Layer2PoseAnalysis["faceOrientation"];
  framingType: FramingType;
  poseArchetype: HockeyPoseArchetype;
  poseMovementScore: number; // 0..100
  poseAestheticScore: number; // 0..100
  playerExposureScore: number | null; // 0..100
  keypointVisibilityRatio: number; // 0..1
}

export interface SubjectProminenceMetrics {
  areaFraction: number;          // (x2-x1)*(y2-y1)
  heightFraction: number;        // y2-y1
  relativeScaleToPrimary: number; // boxHeight / primaryBoxHeight
  centralityScore: number;       // 0..100
  detectionScore: number;        // 0..1
  isOccludedForeground: boolean;
}

export interface SubjectInteractionParticipation {
  participationScore: number; // 0..100
  facingPeerScore: number;    // 0..100
  facingCameraScore: number;  // 0..100
  raisedArmsScore: number;    // 0..100
  embraceContactScore: number; // 0..100
  sharedAttentionScore: number; // 0..100
}

export interface GroupSubjectRecord {
  subjectId: string; // "p1" | "p2" | "p3"
  role: GroupSubjectRole;
  detectionIndex: number;
  box: BoundingBoxNormalized;
  eyeFocusBox: BoundingBoxNormalized | null;
  jerseyCropBox: BoundingBoxNormalized | null;
  keypoints: Keypoint2D[];
  refinedWithVitPose: boolean;
  sharpness: SubjectSharpnessMetrics;
  visibility: SubjectVisibilityMetrics;
  prominence: SubjectProminenceMetrics;
  team: SubjectTeamAffiliation;
  participation: SubjectInteractionParticipation;
}

export interface GroupCategoryEvidence {
  category: GroupInteractionCategory;
  geometricScore: number;        // 0..100
  semanticScore: number | null;  // 0..100 from SigLIP-2 v3 + VLM when available
  fusedScore: number;            // 0..100
  confidence: number;            // 0..1
}

export interface GroupGeometrySummary {
  pairCount: number;
  minCenterDistNorm: number;
  meanCenterDistNorm: number;
  headLevelDiffNorm: number;
  meanScaleRatio: number;
  mutualFacingScore: number;        // 0..100
  coFacingCameraScore: number;      // 0..100
  divergentOrientationScore: number; // 0..100
  contactEmbraceScore: number;      // 0..100
  armReachScore: number;            // 0..100
  raisedArmsGroupScore: number;     // 0..100
  sharedAttentionScore: number;     // 0..100
  overlappingNonOccludingScore: number; // 0..100
  groupCompactnessScore: number;    // 0..100
}

export interface GroupSharpnessSummary {
  weightedSharpness: number | null;
  minSubjectSharpness: number | null;
  harmonicMeanSharpness: number | null;
  sharpnessVariance: number | null;
  sharpSubjectCount: number;
  sharpVisibleFaceCount: number;
  measuredSubjectCount: number;
}

export interface GroupModelFeatureSummary {
  subjectCount: number;
  compactness: number;
  meanScaleRatio: number;
  mutualFacing: number;
  contactEmbrace: number;
  weightedSharpness: number | null;
  minSubjectSharpness: number | null;
  sharpVisibleFaceRatio: number;
  groupInteractionScore: number;
  sameTeamByColor: number | null;
  mixedTeamsByColor: number | null;
}

export interface GroupInteractionAnalysis {
  schemaVersion: 1;
  confirmationState: GroupConfirmationState;
  subjects: GroupSubjectRecord[]; // 1..3 ordered primary -> secondary -> tertiary
  /** Subjects removed via operator exclusion, retained so Restore / Undo remain lossless. */
  excludedSubjects?: GroupSubjectRecord[];
  /** Pure pre-override model metrics preserved when operator overrides exist so learning features never leak edits. */
  modelFeatureSummary?: GroupModelFeatureSummary;
  candidateCount: number;
  refereeCount: number;
  primaryCategory: GroupInteractionCategory;
  categories: GroupCategoryEvidence[];
  interactionConfidence: number; // 0..1
  geometry: GroupGeometrySummary;
  sharpness: GroupSharpnessSummary;
  sameTeamConfirmedCount: number;
  opponentCount: number;
  unknownTeamCount: number;
  groupInteractionScore: number; // 0..100
  appliedRankingBonus: number;   // 0..6.0 after guardrails & anti-double-counting
  explanationTags: string[];
}

export interface SiglipGroupScores {
  /** Teammates celebrating / hugging / raising sticks vs normal play / stoppage (0..100). */
  celebrationGroupScore: number;
  /** Posed / candid shared portrait looking toward camera vs crowded mid-action (0..100). */
  sharedPortraitScore: number;
  /** Warm teammate connection (fist bump, arm around shoulder) vs unrelated bystanders (0..100). */
  connectionGroupScore: number;
  /** Intense 1v1 puck battle / body check / crease duel vs separated players (0..100). */
  duelGroupScore: number;
}

export type PanoramicActionType =
  | "shot_on_goal"
  | "breakaway"
  | "one_timer"
  | "cross_ice_pass"
  | "goalie_save"
  | "goal_scored"
  | "offensive_rush"
  | "unknown";

export type ShotOnGoalPhase =
  | "approach"
  | "windup"
  | "release"
  | "puck_in_flight"
  | "deflection"
  | "goalie_reaction"
  | "save"
  | "goal"
  | "aftermath"
  | "unknown";

export type PanoramicNarrativePerspective =
  | "offensive"
  | "defensive"
  | "neutral"
  | "opponent_only";

export type JointSharpnessMethod =
  | "weighted_mean"
  | "harmonic_mean"
  | "min_gated";

/**
 * Compact per-player pose summary retained from RTMO-l inside Layer2PoseAnalysis
 * so both Panoramic Action and future Group Interaction share multi-player poses without re-running GPU inference.
 */
export interface CandidatePlayerPose {
  detectionIndex: number;
  box: BoundingBoxNormalized;
  score: number;
  isReferee?: boolean;
  keypoints?: Keypoint2D[];
  jerseyColor?: JerseyColor | null;
  shootingReachScore?: number;
  goalieSaveScore?: number;
  offBalance?: OffBalanceCue;
  facingDirX?: number;
  sharpnessPreview?: number | null;
  sharpnessHiRes?: number | null;
}

export interface PanoramicAnchor {
  role: "shooter" | "goalie" | "goal_structure" | "defender" | "puck";
  detectionIndex?: number | null;
  box: BoundingBoxNormalized;
  confidence: number;
  directionX?: number;
  jerseyColor?: JerseyColor | null;
  isTargetTeam?: boolean | null;
  sharpnessPreview?: number | null;
  sharpnessHiRes?: number | null;
  effectiveHeightPx?: number | null;
  roleScore?: number;
  source: "pose_geometry" | "color_geometry" | "specialized_detector" | "operator";
}

export interface ActionCorridor {
  bounds: BoundingBoxNormalized;
  start: { x: number; y: number };
  end: { x: number; y: number };
  playDirection: 1 | -1;
  horizontalSpan: number;
  slopeRatio: number;
  defenderIndices: number[];
  openIceRatio: number | null;
  corridorQualityScore: number;
}

export interface PanoramicSiglipSignals {
  panoShotOnGoalScore: number | null;
  panoActionStoryScore: number | null;
  inferenceMode: "full_frame" | "pano_band" | "both" | "none";
  bandDelta?: number | null;
}

export interface PanoramicScoreBreakdown {
  shooterQuality: number | null;
  goalieQuality: number | null;
  shootingPosture: number | null;
  goalieReaction: number | null;
  corridorSpatial: number | null;
  decisiveMoment: number | null;
  compositionQuality: number | null;
  puckEvidence: number | null;
  jointSharpness: number | null;
  jointSharpnessMethod: JointSharpnessMethod;
  effectiveWeightCoverage: number;
  panoramicScore: number;
}

export interface PanoramicActionAnalysis {
  version: number;
  isCandidate: boolean;
  geomScore?: number;
  type: PanoramicActionType;
  confidence: number;
  phase: ShotOnGoalPhase;
  phaseConfidence: number;
  perspective: PanoramicNarrativePerspective;
  shooter: PanoramicAnchor | null;
  goalie: PanoramicAnchor | null;
  goalStructure: PanoramicAnchor | null;
  puck: PanoramicAnchor | null;
  corridor: ActionCorridor | null;
  siglip?: PanoramicSiglipSignals;
  hiResVerified: boolean;
  scoreBreakdown?: PanoramicScoreBreakdown;
  recommendedCrop?: AutoCropResult | null;
}

export interface PanoramicOperatorOverride {
  status?: "confirmed" | "rejected";
  shooterDetectionIndex?: number | null;
  shooterBox?: BoundingBoxNormalized | null;
  goalieDetectionIndex?: number | null;
  goalieBox?: BoundingBoxNormalized | null;
  preferredAspect?: number | "auto" | null;
  verticalOffset?: number;
  heightScale?: number;
  disablePanoramicCrop?: boolean;
}

export interface Layer2PoseAnalysis {
  playerCount: number;
  primarySubjectBox: BoundingBoxNormalized | null;
  jerseyCropBox: BoundingBoxNormalized | null;
  eyeFocusBox: BoundingBoxNormalized | null;
  primaryKeypoints: Keypoint2D[] | null;
  /** Up to 6 non-primary person detections (including officials) for battle union cropping & edge cleanliness. */
  otherPlayerBoxes?: SecondaryPlayerBox[];
  /** Multi-subject interaction analysis for 2–3 interacting skaters (null for solo frames). */
  groupInteraction?: GroupInteractionAnalysis | null;
  /** Up to 8 non-referee candidate poses retained for Panoramic Action and multi-player analysis. */
  candidatePoses?: CandidatePlayerPose[];
  /** 0..100 sharpness measured directly on the detected player pose region (null when pixel data is unavailable or no player is found). */
  subjectSharpnessScore?: number | null;
  /** >1 when the player pose is sharper than the surrounding background; <1 when back-focused on boards/crowd. */
  subjectBackgroundBlurRatio?: number | null;
  faceEyeScore: number;      // 0..100 frontal face & visible eyes + local eye focus
  eyesVisible: boolean;
  faceOrientation: "frontal" | "three_quarter" | "profile" | "away" | "unknown";
  poseMovementScore: number; // 0..100 stride, knee flexion, torso lean, stick reach & pose drama
  framingType: FramingType;
  framingScore: number;      // 0..100 favors whole_body and cinematic portrait_closeup
  /** Jersey of the main player, measured on the torso. Null when unclear, missing in older results. */
  jerseyColor?: JerseyColor | null;
  /** 0..100 lighting on the head and torso; absent on older analyses. */
  playerExposureScore?: number | null;
  poseArchetype?: HockeyPoseArchetype;
  poseScores?: PoseArchetypeScores;
  poseAestheticScore?: number; // 0..100 hockey-photojournalism pose aesthetic & drama score
  playerSharpnessScore?: number; // 0..100 noise-resistant framed-player edge sharpness (head + torso/jersey)
  headSharpnessScore?: number;   // 0..100 local head/helmet/eye-plane focus sharpness
  eyeDetailScore?: number;       // Close-up eye neighborhoods, when resolved on the preview
  torsoSharpnessScore?: number;  // Shoulder-to-hip detail, excluding the cage
  subjectFocusRatio?: number;    // Relative edge steepness vs background, not absolute player detail
  playerFocusQuality?: PlayerFocusQuality;
  /** True once the secondary Player Sharp phase has evaluated sharpness on the detected pose. */
  playerSharpnessChecked?: boolean;
  /** Set when the pose model could not run and this is a pixel silhouette estimate instead. */
  fallbackReason?: string;
}

export type JerseyReadLocation =
  | "back"
  | "left_sleeve"
  | "right_sleeve"
  | "helmet"
  | "pants"
  | "chest"
  | "unknown";

export type OcclusionSide = "left" | "right" | "both" | "none" | "unknown";

export interface PartialIdentityObservation {
  /** Index into Layer3SemanticAnalysis.detectedPlayers when aligned, or -1 if standalone. */
  playerIndex: number;
  isPrimary: boolean;
  isGoalie?: boolean;
  team?: string | null;
  jerseyColor?: JerseyColor | null;
  /** Partial pattern using '_' or '?' for missing digits (e.g. "8_", "_6", "14 or 19"). */
  partialDigits?: string | null;
  occludedSide?: OcclusionSide;
  /** Inferred total digit count on the jersey (1 or 2) when visible geometry supports it. */
  digitCountHint?: 1 | 2 | null;
  location?: JerseyReadLocation;
  /** Visible uppercase letters on the back shoulder yoke nameplate (use '_' for occluded gaps, e.g. "CA_HAN"). */
  nameplateText?: string | null;
  /** Approximate total letter count estimated from nameplate width when letters are blurred. */
  nameplateEstimatedLength?: number | null;
  /** Front-chest captaincy letter when visible. */
  captainLetter?: "C" | "A" | null;
  /** Optional normalized bounding box when anchored to a specific detection/ROI. */
  box?: BoundingBoxNormalized | null;
  confidence: number; // 0..1
}

export type JerseyScanRoiKind =
  | "back_number"
  | "nameplate"
  | "left_sleeve"
  | "right_sleeve"
  | "helmet";

export interface JerseyScanRoi {
  kind: JerseyScanRoiKind;
  box: BoundingBoxNormalized;
  /** Clockwise rotation angle (radians) required to bring the ROI upright. */
  angleRad: number;
  confidence: number; // 0..1
}

export interface DetectedJerseyPlayer {
  team: string | null;
  jerseyNumber: string | null;
  confidence: number; // 0..1
  isPrimary: boolean;
  /** Jersey as described by the vision model. */
  jerseyColor?: JerseyColor | null;
  /** Origin of a saved legacy OCR read or of a result deduced from other cues. */
  source?: "jersey_ocr" | "burst_propagation" | "goalie_backfill" | "partial_deduction";
}

export type PlayerMatchSource =
  | "manual"
  | "vlm"
  | "jersey_ocr"
  | "burst_propagation"
  | "goalie_backfill"
  | "partial_deduction"
  | "pose_inference";

export interface JerseyOcrInferenceResult {
  /** True when offline OCR resolved the player cleanly. */
  resolved: boolean;
  semantic: Omit<
    Layer3SemanticAnalysis,
    "siglipActionScore" | "siglipPortraitScore" | "siglipFramingScore"
  >;
  escalationReason?: string;
}

export interface MatchedPlayer {
  team: string;
  jerseyNumber: string;
  playerName: string | null; // Manually entered or retained from a saved match
  position?: string;
  confidence: number;
  isTargetTeam: boolean;
  isPrimary: boolean;
  source?: PlayerMatchSource;
}

export interface PoseFeatureVector {
  /** Aspect-ratio-corrected, scale-free pose cues (null when underlying keypoints are occluded). */
  statureHelmetUnits: number | null;
  legToTorso: number | null;
  thighToTorso: number | null;
  armToTorso: number | null;
  neckToTorso: number | null;
  /** Signed (leftWrist.y - rightWrist.y) / torso; positive = left-shot grip, negative = right-shot grip. */
  wristDyNorm: number | null;
  /** Confidence of both wrists + shoulders for handedness voting (0..1). */
  handednessConfidence: number;
  /** Covariates used for pose cleanliness filtering. */
  yawProxy: number;
  crouchProxy: number;
  torsoLean: number;
  visibleBodyCount: number;
  observedDims: number;
}

export interface PlayerPosePrototype {
  jerseyNumber: string;
  playerName: string | null;
  team: string;
  sampleCount: number;
  /** Median values for the 5 anthropometric pose dimensions (null if unavailable). */
  medians: {
    statureHelmetUnits: number | null;
    legToTorso: number | null;
    thighToTorso: number | null;
    armToTorso: number | null;
    neckToTorso: number | null;
  };
  /** Learned shooting handedness from two-hand wrist height offset across confirmed frames. */
  handedness: "L" | "R" | "unknown";
  handednessConfidence: number;
  leftGripVotes: number;
  rightGripVotes: number;
  /** Capture timestamps (ms) of confirmed appearances for on-ice shift proximity tie-breaking. */
  seenTimestampsMs: number[];
}

export interface PlayerPoseCorpus {
  version: number;
  targetTeamName: string;
  prototypes: PlayerPosePrototype[];
  /** Pooled within-player variance per anthropometric dimension (with shrinkage floor). */
  pooledVariance: {
    statureHelmetUnits: number;
    legToTorso: number;
    thighToTorso: number;
    armToTorso: number;
    neckToTorso: number;
  };
  totalSamplesUsed: number;
}

export interface PosePlayerInference {
  jerseyNumber: string;
  playerName: string | null;
  team: string;
  confidence: number; // 0..1 calibrated similarity score (always below confirmed VLM/manual)
  distance: number; // Normalized diagonal Mahalanobis distance
  runnerUpGap: number; // Margin over the next-best comparable player
  handednessMatch: boolean | null;
  sampleCount: number; // Number of confirmed frames that built the matched player's pose model
}

export interface OffBalanceCue {
  kind: "fall" | "airborne" | "bracing" | "stumble";
  score: number;
  possibleContact: boolean;
}

export interface SiglipMomentScores {
  /** Shot loading / release vs pass, poke check, faceoff, coasting (0..100). */
  effortScore: number;
  /** Active goalie save / lateral reach vs idle butterfly / stoppage (0..100). */
  goalieSaveScore: number;
  /** Goal net / red posts visible with crease play vs open ice / boards / mesh (0..100). */
  netActionScore: number;
  /** Goal celebration / raised arms / bench cheer vs line change / referee signal (0..100). */
  reactionScore: number;
  /** Panoramic shot-on-goal contrast axis (0..100; SigLIP prompt version >= 3). */
  panoShotOnGoalScore?: number;
  /** Panoramic complete-play story vs routine wide rink (0..100; SigLIP prompt version >= 3). */
  panoActionStoryScore?: number;
  /** Independent full-frame contrasts, not calibrated probabilities (prompt set v4). */
  offBalance?: { lossOfControl: number; injury: number; foul: number };
  /** Arena scoreboard display vs on-ice hockey action (0..100; SigLIP prompt version >= 5). */
  scoreboardScore?: number;
  /** Referee penalty call, roughing collision, or penalty box stoppage (0..100; SigLIP prompt version >= 5). */
  penaltyScore?: number;
}

export type ScoreboardDetectionSource =
  | "operator"
  | "vlm"
  | "siglip"
  | "visual_led"
  | "combined";

export type ScoreboardBacktrackEventKind =
  | "goal_shot"
  | "goal_celebration"
  | "penalty";

export type ScoreboardOperatorOverride = "confirmed" | "rejected";

export interface ScoreboardAnchorAnnotation {
  /** Deterministic event identifier grouping consecutive burst shots of the same scoreboard. */
  eventId: string;
  /** Confidence (0..100) that this frame is an arena scoreboard bookmark photo. */
  confidence: number;
  source: ScoreboardDetectionSource;
  /** Number of preceding candidate moments linked to this scoreboard event. */
  linkedPhotoCount: number;
  /** Primary inferred event kind from preceding plays or scoreboard caption. */
  inferredEventKind: ScoreboardBacktrackEventKind | "unknown";
}

export interface ScoreboardBacktrackAnnotation {
  /** Matching scoreboard event identifier. */
  eventId: string;
  /** Photo ID of the scoreboard anchor that triggered this backtrack match. */
  anchorPhotoId: string;
  /** File name of the scoreboard anchor for concise UI presentation. */
  anchorFileName: string;
  /** Elapsed seconds before the scoreboard photo (null when EXIF timestamps are unavailable). */
  secondsBeforeScoreboard: number | null;
  /** Classified event hypothesis for this preceding play. */
  eventKind: ScoreboardBacktrackEventKind;
  /** Match strength (0..100) combining event cues and temporal proximity. */
  confidence: number;
  /** Bounded finalScore bonus applied during Layer 4 ranking. */
  rankingBonus: number;
  /** Concise human-readable cues that identified this moment. */
  reasons: string[];
}

export interface Layer3SemanticAnalysis {
  siglipActionScore: number | null;    // 0..100 zero-shot hockey action/movement
  siglipPortraitScore: number | null;  // 0..100 zero-shot close-up eye/portrait aesthetic
  siglipFramingScore: number | null;   // 0..100 zero-shot whole-body/clean framing
  /** Hockey-specific SigLIP contrast axes captured in the same full-frame pass. */
  siglipMoments?: SiglipMomentScores;
  /** Group interaction SigLIP-2 v3 semantic contrast axes captured in the same full-frame pass. */
  siglipGroup?: SiglipGroupScores;
  /** Version marker for SigLIP prompt sets so cached runs remain distinguishable. */
  siglipPromptVersion?: number;
  /** Set when the SigLIP model could not run and the three scores are a pixel estimate. */
  siglipFallbackReason?: string | null;
  /** True when this frame was screened via a burst mosaic window without individual SigLIP refinement. */
  burstActionScreened?: boolean;
  vlmAnalyzed: boolean;
  detectedPlayers: DetectedJerseyPlayer[];
  /** Structured partial jersey-digit, nameplate, and captaincy observations for roster narrowing & exclusion. */
  partialObservations?: PartialIdentityObservation[];
  actions: HockeyAction[];
  caption: string;
  vlmCoolnessScore: number | null;     // 0..100
  vlmFaceEyesVisible: boolean | null;
  needsJerseyReview: boolean;
  modelUsed: string | null;
}

export interface PhotoRecord {
  id: string;
  /** Content identity, distinct from the scanner's path and the analysis cache key. */
  learningId?: string;
  learningGameId?: string;
  learningKey?: string;
  identityError?: string;
  /** Transient: supplied only to the live portfolio worker, never used by analysis. */
  personalization?: {
    prediction: import("./learning/contracts").PersonalizedPrediction;
    mode: "shadow" | "assisted";
    strength: number;
    baselineRank?: number;
    personalizedRank?: number;
    baselineScore?: number;
  };
  sessionId: string;
  stemKey: string;
  fileName: string;
  rawFileName: string | null;
  rawFileSize?: number;
  rawLastModified?: number;
  relativePath: string;
  fingerprint: string;
  fileSize: number;
  lastModified: number;
  /** File time before the first save, because saving metadata changes `lastModified`. */
  cameraLastModified?: number;

  stageStatus: PipelineStageStatus;
  burstId: string;
  burstIndex: number;
  burstSize: number;
  isBurstLeader: boolean;

  exif: ExifMetadata;
  layer1: Layer1Metrics | null;
  layer2: Layer2PoseAnalysis | null;
  layer3: Layer3SemanticAnalysis | null;
  /** Pipeline-computed player-aware auto-crop recommendation (visible in previews & Enhance). */
  autoCrop?: AutoCropResult | null;
  /** Pipeline-computed panoramic action detection, anchors, scoring, and crop recommendation. */
  panoramicAction?: PanoramicActionAnalysis | null;
  /** Reversible operator overrides for panoramic classification, anchor assignment, and crop tuning. */
  panoramicOverride?: PanoramicOperatorOverride;
  /** Detected arena scoreboard bookmark metadata (set during Layer 4 chronological backtracking). */
  scoreboardAnchor?: ScoreboardAnchorAnnotation | null;
  /** Backtracked key event link when this photo precedes a detected scoreboard photo. */
  scoreboardBacktrack?: ScoreboardBacktrackAnnotation | null;
  /** Reversible operator override confirming or dismissing this photo as a scoreboard bookmark. */
  scoreboardOverride?: ScoreboardOperatorOverride;

  /** What the operator's team wears in this game. Missing when the operator has not set it. */
  teamJersey?: JerseyColor;
  matchedPlayers: MatchedPlayer[];
  /**
   * Experimental Burst Player Identification shadow evidence, keyed by observation.
   * Never feeds `matchedPlayers`, ranking, quotas or export metadata.
   */
  burstIdentity?: BurstIdentityShadow;
  /** Experimental hockey detector boxes. Adds bounded puck/goalie ranking evidence and flags official-only frames; never exported. */
  hockeyDetections?: HockeyDetectionShadow;
  /** Non-face pose-based player estimate when jersey number is unreadable (null = evaluated/abstained, undefined = not yet evaluated). */
  poseInference?: PosePlayerInference | null;
  manualJerseyNumber: string | null;
  manualPlayerName: string | null;
  operatorDecision: OperatorDecision;
  /** Human provenance is never an AI score and survives analysis/ranking updates. */
  humanReview?: import("./lib/review").HumanReview;
  reviewNote?: string;
  reviewReconsider?: boolean;
  burstChoice?: "replacement" | "distinct";
  /** The operator excluded this photo because it is blurry. Used only with "reject". */
  operatorBlurry?: boolean;
  /** The operator excluded this photo because the main player is on the wrong team. Used only with "reject". */
  operatorWrongTeam?: boolean;
  /** Operator opt-out: keep full frame in previews and Enhance export for this photo. */
  disableAutoCrop?: boolean;
  /** Per-photo operator tightness adjustment in [-100, +100] (negative = looser, positive = tighter). */
  cropAdjustment?: number;
  /** Optional per-photo aspect mode override ("original" or "adaptive"); undefined follows global mode. */
  cropModeOverride?: Exclude<EnhanceCropMode, "none">;
  /** Operator opt-out: keep single-subject auto-crop instead of group-aware crop. */
  disableGroupAutoCrop?: boolean;
  /** Operator group category override (null = no override; "incidental_group" = not a meaningful group). */
  manualGroupCategory?: GroupInteractionCategory | null;
  /** Operator-excluded subject IDs (e.g., ["p3"]) removed from group interaction & cropping. */
  manualExcludedSubjectIds?: string[];
  /** Operator-promoted primary subject ID (e.g., "p2"). */
  manualPrimarySubjectId?: string | null;
  /** Operator bookmark for exceptional group celebration / shared portrait moments. */
  exceptionalGroup?: boolean;
  starRating: number; // 0..5

  // Computed by Layer 4 Ranker
  sharpnessSubScore: number;
  faceEyeSubScore: number;
  movementSubScore: number;
  framingSubScore: number;
  editorialSubScore: number;
  finalScore: number;         // 0..100 composite score
  globalRank: number;         // 1..N across ALL photos in the game
  selectedForGame: boolean;   // True if in the extracted ~200 portfolio
  selectionRank: number | null; // 1..200 within selected portfolio
  selectionReason: SelectionReason;
}

/** One local recognizer output on a rectified pose-guided jersey crop. */
export interface BurstIdentityRead {
  /** Cache key: version, model, observation geometry and pose. */
  cacheKey: string;
  kind: JerseyScanRoiKind;
  text: string;
  /** Minimum per-token probability of the greedy decode (0..1). */
  confidence: number;
  roiConfidence: number;
}

/**
 * - `confirmed`: the tracklet's number is in the learned game roster and no read contradicts it.
 * - `read`: one confident read that the roster has not corroborated yet.
 * - `partial`: only partial or weak digits.
 * - `conflict`: contradictory reads, or a same-frame teammate claims the same number.
 * - `unknown`: nothing legible.
 */
export type BurstIdentityState = "confirmed" | "read" | "partial" | "conflict" | "unknown";

export interface BurstIdentityObservation {
  /** Photo ID plus detection geometry; stable across reruns with the same pose. */
  key: string;
  box: BoundingBoxNormalized;
  isPrimary: boolean;
  /** Jersey group the observation belongs to, or null when the team is unclear. */
  team: JerseyColor | null;
  /** Observation key of the tracklet's first detection, so it does not depend on burst indices. */
  trackletKey: string;
  state: BurstIdentityState;
  /** Set only for `confirmed`; a shadow suggestion, not a confirmed identity. */
  suggestedNumber: string | null;
  /** `direct` when this observation's own crop was read, `manual` for an operator label, else `inferred`. */
  provenance: "direct" | "manual" | "inferred" | null;
  /** Partial pattern or conflicting numbers, for review and evaluation. */
  detail?: string;
}

export interface BurstIdentityShadow {
  version: number;
  modelId: string;
  observations: BurstIdentityObservation[];
  /** Cached recognizer outputs for this photo, reused when geometry and model match. */
  reads: BurstIdentityRead[];
}

export interface HockeyDetectProgress {
  modelCount: number;
  /** 1-based index of the running detector; 0 before the phase starts. */
  modelIndex: number;
  modelId: HockeyDetectorId | null;
  completed: number;
  total: number;
  finished: boolean;
}

export interface BurstIdentitySummary {
  /** Learned numbers per jersey group, sorted numerically. */
  roster: Array<{ team: JerseyColor; jerseyNumbers: string[] }>;
  tracklets: number;
  suggested: number;
  conflicts: number;
  photosRead: number;
  cachedPhotos: number;
  cropsRead: number;
  failedPhotos: number;
  elapsedMs: number;
  /** Why the phase stopped reading early, for example when WebGPU is unavailable. */
  stoppedReason?: string;
}

export interface RosterPlayer {
  team: string;
  jerseyNumber: string; // Normalized string (e.g., "7", "14", "00")
  playerName: string;
  position?: string;
  /** Optional explicit uppercase back-of-jersey nameplate string (overrides surname extraction). */
  nameplate?: string;
  /** Optional captaincy letter on chest ("C" or "A"). */
  captaincy?: "C" | "A";
}

export interface ScoringWeights {
  playerSharpness: number; // Layer 2 player focus (Default 44)
  faceEyes: number;  // Default 16
  movement: number;  // Default 22
  framing: number;   // Default 12
  editorial: number; // Default 6
}

export const DEFAULT_SCORING_WEIGHTS: ScoringWeights = {
  playerSharpness: 44,
  faceEyes: 16,
  movement: 22,
  framing: 12,
  editorial: 6,
};

export interface PortfolioConfig {
  targetCount: number;           // Default 200
  minPortraitsPerPlayer: number; // Default 1
  minBodyPerPlayer: number;      // Default 1, whole-body photos
  preferredMinPerPlayer: number; // Default 2
  maxPerBurst: number;           // Default 1
  softMaxPerPlayer: number;      // Default 18 (diminishing returns beyond this)
  minSharpnessGate: number;      // Default 44 (minimum measured player focus)
}

export const DEFAULT_PORTFOLIO_CONFIG: PortfolioConfig = {
  targetCount: 200,
  minPortraitsPerPlayer: 1,
  minBodyPerPlayer: 1,
  preferredMinPerPlayer: 2,
  maxPerBurst: 1,
  softMaxPerPlayer: 18,
  minSharpnessGate: 44,
};

export interface PipelineConfig {
  targetTeamName: string;
  teamDescriptions: string[];
  burstGapMs: number;            // Default 800: keeps half-press taps in one tracked play
  burstHashSplitDistance: number; // Default 14
  burstDetectionMode?: "timestamp" | "adaptive";
  cadenceMultiplier?: number;
  minimumBurstGapMs?: number;
  maximumBurstGapMs?: number;
  maxSurvivorsPerSubBurst: number; // Default 2
  burstSelectionPolicy?: BurstSelectionPolicy; // Default "distinct-v1"
  maxActionCandidates: number;   // SigLIP action-scoring limit (default 450)
  poseModelId: string;
  /** Optional Stage-2 WebGPU top-down pose refinement model (e.g. ViTPose); null disables refinement. */
  poseRefinementModelId?: string | null;
  siglipModelId: string;
  /**
   * Burst Player Identification, on unless explicitly false (internal opt-out; not
   * user-facing or persisted). Reads jerseys on a few legible pose-guided crops per
   * burst tracklet and learns the game's observed numbers. Results are shadow
   * suggestions only; they never change ranking or export.
   */
  burstIdentityEnabled?: boolean;
  /** Local image-to-text model used by Burst Player Identification. */
  burstIdentityModelId?: string;
  /**
   * Optional Hockey-Vision ONNX detectors, none by default. Each runs alone on the shared
   * inference worker after Player Sharp and before jersey reads, then is unloaded. Puck,
   * goalie and official boxes adjust ranking (see `hockeyVisionScoring.ts`), never export.
   */
  hockeyDetectors?: HockeyDetectorModel[];
}

export type HockeyDetectorId =
  | "hockey-vision-puck"
  | "hockey-vision-player"
  | "hockey-vision-jersey-digits"
  | "hockey-vision-rink"
  | "hockey-vision-faceoff-dots";

export interface HockeyDetectorModel {
  id: HockeyDetectorId;
  /** URL of the FP32 ONNX graph exported before TopK (see `scripts/export-hockey-onnx.py`). */
  url: string;
}

export interface HockeyDetection {
  label: string;
  score: number;
  box: BoundingBoxNormalized;
}

export interface HockeyDetectionShadow {
  version: number;
  models: Array<{ detectorId: HockeyDetectorId; url: string; detections: HockeyDetection[] }>;
}

export const SNOKING_ORGANIZATION = {
  id: "snoking-jr-thunderbirds",
  name: "SnoKing Jr Thunderbirds",
  url: "https://snokinghockey.com",
  colors: ["navy", "kelly-green", "white", "grey-silver"] as const,
  uniformDescriptions: [
    "Home/Dark: dark navy blue jerseys with kelly green, grey/silver, and white sleeve/waist stripes, Thunderbird shoulder patch, white sleeve and back numbers, dark navy/black helmets with full black wire cages and number decals, navy pant shells",
    "Away/White: white jerseys with 'SEATTLE / JR THUNDERBIRDS' chest crest, dark navy shoulder yokes, kelly green, grey/silver, and navy sleeve/sock stripes, dark navy sleeve and back numbers, dark navy/black helmets with full black wire cages, navy pant shells",
  ],
} as const;

export const DEFAULT_PIPELINE_CONFIG: PipelineConfig = {
  targetTeamName: SNOKING_ORGANIZATION.name,
  teamDescriptions: [
    ...SNOKING_ORGANIZATION.uniformDescriptions.map((description) => `${SNOKING_ORGANIZATION.name} ${description}`),
    "Opponents (e.g., Seattle Jr. Kraken navy/ice-blue teal or contrasting club jerseys and helmet colors)",
  ],
  burstGapMs: 800,
  burstHashSplitDistance: 28,
  burstDetectionMode: "timestamp",
  cadenceMultiplier: 2.5,
  minimumBurstGapMs: 150,
  maximumBurstGapMs: 600,
  maxSurvivorsPerSubBurst: 2,
  burstSelectionPolicy: "distinct-v1",
  maxActionCandidates: 450,
  poseModelId: "Xenova/RTMO-l",
  poseRefinementModelId: "onnx-community/vitpose-plus-base-ONNX",
  siglipModelId: "onnx-community/siglip2-base-patch16-256-ONNX",
};

export interface RosterCoverageSummary {
  player: RosterPlayer;
  /** Confirmed selections only; unverified matches remain available for review. */
  selectedCount: number;
  /** Selected photos that still need to be portraits or whole-body photos of the player. */
  missingPortraits: number;
  missingBody: number;
  candidateCount: number; // Non-blurry photos mapped to this player
  bestScore: number | null;
  bestPhotoId: string | null;
  status: "met" | "partial" | "missing"; // all minimums reached -> met, 0 photos -> missing
}

export interface RankedPhotoPatch {
  id: string;
  matchedPlayers?: MatchedPlayer[];
  sharpnessSubScore: number;
  faceEyeSubScore: number;
  movementSubScore: number;
  framingSubScore: number;
  editorialSubScore: number;
  finalScore: number;
  globalRank: number;
  selectedForGame: boolean;
  selectionRank: number | null;
  selectionReason: SelectionReason;
  scoreboardAnchor?: PhotoRecord["scoreboardAnchor"];
  scoreboardBacktrack?: PhotoRecord["scoreboardBacktrack"];
  panoramicAction?: PhotoRecord["panoramicAction"];
  personalization?: PhotoRecord["personalization"];
  /** Present when ranking updated groupInteraction; subject keypoints are stripped and reattached on the main thread. */
  groupInteraction?: GroupInteractionAnalysis | null;
}

export interface CompactRankedGameOutput {
  patches: RankedPhotoPatch[];
  selectedIds: string[];
  rosterCoverage: RosterCoverageSummary[];
  underrepresentedPlayers: RosterPlayer[];
  learningComparison?: RankedGameOutput["learningComparison"];
}

export interface RankedGameOutput {
  photos: PhotoRecord[]; // All photos updated with scores, globalRank, selectedForGame
  selectedPhotos: PhotoRecord[]; // Ordered 1..M
  rosterCoverage: RosterCoverageSummary[];
  underrepresentedPlayers: RosterPlayer[]; // Players with candidateCount < preferredMinPerPlayer
  learningComparison?: {
    baselineCovered: number;
    personalizedCovered: number;
    eligiblePlayers: number;
    comparisonMs: number;
    preservedBaseline: boolean;
  };
}

export interface ModelLoadDiagnostic {
  stage: "siglip" | "jersey_reader";
  state: "loading" | "ready" | "failed";
  precision: "fp16" | "fp32";
  attempt: number;
  elapsedMs: number;
  filesLoaded: number;
  filesStarted: number;
}

export type ModelFileProgress =
  | { file: string; status: "start" | "progress" | "done"; percent: number | null }
  | { status: "reset" };

export interface ModelDownload {
  modelId: string;
  file: string;
  percent: number | null;
}

export interface PipelineProgress {
  phase:
    | "idle"
    | "scanning"
    | "layer2_pose"
    | "layer2_player_sharp"
    | "hockey_detect"
    | "burst_identity"
    | "grouping_bursts"
    | "layer3_siglip"
    | "layer4_ranking"
    | "complete"
    | "paused"
    | "error";
  message: string;
  totalDiscovered: number;
  /** Capture stopped early; the remaining stages only see this run's subset. */
  capturePaused?: boolean;
  layer1Completed: number;
  layer2Completed: number;
  layer2Total: number;
  /** Whole-card expected Pose total used by full-run time forecasts while Capture is open. */
  layer2PlannedTotal?: number;
  /** Photos kept by Pose & Eyes so far (having preview + detected pose). */
  poseSurvivors?: number;
  /** Finalized captured photos dropped before or during Pose & Eyes (`not analyzed`). */
  poseSkipped?: number;
  playerSharpCompleted: number;
  playerSharpTotal: number;
  /** Whole-card expected Player Sharp total used by full-run time forecasts while Pose is open. */
  playerSharpPlannedTotal?: number;
  playerSharpSurvivors: number;
  distinctCompleted: number;
  /** Sharp posed candidates queued into Distinct so far (`<= playerSharpSurvivors`). */
  distinctTotal?: number;
  distinctSurvivors: number;
  distinctDuplicates: number;
  /** Identifies the pass owning the shared semantic counters (including panoramic verification). */
  semanticPass?: "action" | "panoramic_verify";
  layer3Completed: number;
  layer3Total: number;
  /** Expected Action finalist budget for full-run time forecasts while Distinct is open. */
  layer3PlannedTotal?: number;
  /** Distinct survivors that have received Action analysis (`siglipActionScore !== null`). */
  layer3Survivors?: number;
  /** Finalized Distinct survivors skipped by the Action finalist cap (`not finalists`). */
  layer3Dropped?: number;
  selectedCount: number;
  modelDownloadPercent: number | null;
  activeModelLabel: string | null;
  modelDownloads?: ModelDownload[];
  modelFailures?: Partial<Record<"siglip", string>>;
  modelLoads?: Partial<Record<ModelLoadDiagnostic["stage"], ModelLoadDiagnostic>>;
  /** Progress of the optional jersey reader, which does not filter photos. */
  jerseyReader?: {
    status: "running" | "complete" | "skipped" | "failed";
    done: number;
    total: number | null;
  };
  /** Result of the Burst Player Identification phase, when it ran. */
  burstIdentity?: BurstIdentitySummary;
  /** User-facing reason when jersey reading could not produce a result. */
  burstIdentityError?: string;
  /** Set when an optional hockey detector could not finish; ranking continues without its results. */
  hockeyDetectError?: string;
  /** Present when hockey detectors are configured for this run. */
  hockeyDetect?: HockeyDetectProgress;
  startedAtMs: number | null;
  elapsedMs: number;
  errorDetail?: string;
  /** Last active pipeline phase when the run stopped with an error. */
  failedPhase?: PipelineProgress["phase"];
}

export interface WebGpuCapabilityReport {
  webgpuAvailable: boolean;
  fp16Supported: boolean;
  adapterDescription: string;
  maxBufferSizeMb: number | null;
}

export type FinderWriteMode =
  | "organized_folder"   // Writes 01_Top-200_Ranked/ + 02_By-Player/ into chosen local folder
  | "flat_ranked"        // Writes flat Finder-sortable R0001_S96_... files into chosen local folder
  | "in_place_subfolder" // Writes Best/ + By-Player/ directly inside opened source folder (readwrite)
  | "in_place_rename";   // Modifies JPEGs with embedded XMP & renames [R0001_S96_#14]_ORIG in-place in local folder

export type ExportScope =
  | "selected_only"            // Extracted ~200 game selections
  | "selected_plus_alternates" // Top 200 + next 200 alternates
  | "all_ranked";              // Every ranked photo in the game

export interface ExportOptions {
  writeMode: FinderWriteMode;
  exportScope: ExportScope;
  embedXmpInJpeg: boolean;         // Losslessly inject APP1 XMP keywords/rating/score into written JPEGs
  createByPlayerFolders: boolean;  // Also populate 02_By-Player/#14_Player-Name/ Finder folders
  includeRaw: boolean;             // Copy paired .CR3/.CR2 RAW files alongside JPEGs
  includeJpeg: boolean;            // Write modified/tagged .JPG (or extracted RAW preview .JPG)
  writeXmpSidecars: boolean;       // Write .xmp sidecars alongside RAW/JPEG
  writeCsvManifest: boolean;       // Write Finder-friendly ranked-manifest.csv
  renameWithRankAndPlayer: boolean; // Prefix filenames with R0001_S96_#14-Name_action_ for Finder Sort-by-Name
}

export const DEFAULT_EXPORT_OPTIONS: ExportOptions = {
  writeMode: "organized_folder",
  exportScope: "selected_only",
  embedXmpInJpeg: true,
  createByPlayerFolders: true,
  includeRaw: false,
  includeJpeg: true,
  writeXmpSidecars: true,
  writeCsvManifest: true,
  renameWithRankAndPlayer: true,
};

export interface ExportSummary {
  exportedPhotos: number;
  copiedFiles: number;
  modifiedJpegs: number;
  sidecarsWritten: number;
  byPlayerFilesWritten: number;
  manifestWritten: boolean;
  destinationName: string;
}

/** The file on disk after its metadata was written. */
export interface SavedFile {
  photoId: string;
  fileSize: number;
  lastModified: number;
  captureTime?: CaptureTime;
}

export interface CompletionEstimate {
  secondsLeft: number;
  finishAtMs: number;
}

export interface SaveProgress {
  completed: number;
  total: number;
  currentFile?: string;
  enhancedFolder?: string;
  estimate?: CompletionEstimate;
}

export interface SaveSummary {
  saved: number;
  enhancedFolder?: string;
  /** Number of enhanced picks auto-cropped around the player. */
  cropped?: number;
  /** Number of enhanced picks exported with a panoramic action crop. */
  panoramic?: number;
  /** The file already had the same metadata. */
  unchanged: number;
  /** There is no JPEG to write to, only a RAW file or another format. */
  skippedNoJpeg: number;
  /** Another app, such as Lightroom, stored its own edits in the file. */
  skippedOtherEdits: number;
  failedFiles: string[];
  stopped: boolean;
  /** Set when saving ended early because files could not be written. */
  error: string | null;
}

/* ---------------- Worker Message Protocols ---------------- */

export interface MetricsWorkerAnalyzeRequest {
  type: "analyze_file";
  collectIdentity?: boolean;
  requestId: string;
  file: Blob;
  fileName: string;
  relativePath: string;
  lastModified: number;
  thumbnailMaxDim?: number; // Default 320
  analysisMaxDim?: number;  // Default 768
}

export interface GroupSubjectSharpnessInput {
  subjectId: string;
  box: BoundingBoxNormalized;
  eyeFocusBox: BoundingBoxNormalized | null;
  keypoints: Keypoint2D[];
  eyesVisible: boolean;
  framingType: FramingType;
}

export interface GroupSubjectSharpnessOutput {
  subjectId: string;
  sharpness: SubjectSharpnessMetrics;
}

export interface MetricsWorkerPlayerSharpRequest {
  type: "measure_player_sharpness";
  requestId: string;
  photoId: string;
  imageBlob: Blob;
  primarySubjectBox: BoundingBoxNormalized;
  eyeFocusBox: BoundingBoxNormalized | null;
  primaryKeypoints: Keypoint2D[];
  eyesVisible: boolean;
  framingType: FramingType;
  /** Optional 1..3 selected group subjects to measure on the same single decoded RGBA buffer. */
  groupSubjects?: GroupSubjectSharpnessInput[];
  maxDim?: number; // Default 1024
}

export interface MetricsWorkerPanoramicFocusRequest {
  type: "verify_panoramic_focus";
  requestId: string;
  photoId: string;
  /** Original file (RAW/JPEG) or high-res preview blob to decode on the worker. */
  file?: Blob;
  fileName?: string;
  imageBlob?: Blob;
  shooterBox: BoundingBoxNormalized | null;
  shooterKeypoints?: Keypoint2D[] | null;
  goalieBox: BoundingBoxNormalized | null;
  goalieKeypoints?: Keypoint2D[] | null;
  /** Default 2048px longest edge so small distant anchors are measured sharply. */
  maxDim?: number;
}

export type MetricsWorkerRequest =
  | MetricsWorkerAnalyzeRequest
  | MetricsWorkerPlayerSharpRequest
  | MetricsWorkerPanoramicFocusRequest;

export interface MetricsWorkerAnalyzeSuccess {
  type: "analyze_result";
  learningId?: string;
  identityError?: string;
  requestId: string;
  ok: true;
  fingerprint: string;
  containerKind: SupportedContainerKind;
  exif: ExifMetadata;
  layer1: Layer1Metrics;
  thumbnailBlob: Blob;
  analysisBlob: Blob;
}

export interface MetricsWorkerAnalyzeError {
  type: "analyze_result";
  requestId: string;
  ok: false;
  error: string;
}

export interface MetricsWorkerPlayerSharpSuccess {
  type: "player_sharpness_result";
  requestId: string;
  photoId: string;
  ok: true;
  subjectSharpnessScore: number | null;
  subjectBackgroundBlurRatio: number | null;
  playerSharpnessScore?: number;
  headSharpnessScore?: number;
  eyeDetailScore?: number;
  torsoSharpnessScore?: number;
  subjectFocusRatio?: number;
  playerFocusQuality?: PlayerFocusQuality;
  groupSubjectSharpness?: GroupSubjectSharpnessOutput[];
}

export interface MetricsWorkerPlayerSharpError {
  type: "player_sharpness_result";
  requestId: string;
  photoId: string;
  ok: false;
  error: string;
}

export interface MetricsWorkerPanoramicFocusSuccess {
  type: "panoramic_focus_result";
  requestId: string;
  photoId: string;
  ok: true;
  shooterSharpnessHiRes: number | null;
  goalieSharpnessHiRes: number | null;
  goalStructure: PanoramicAnchor | null;
  measuredWidth: number;
  measuredHeight: number;
}

export interface MetricsWorkerPanoramicFocusError {
  type: "panoramic_focus_result";
  requestId: string;
  photoId: string;
  ok: false;
  error: string;
}

export type MetricsWorkerResponse =
  | MetricsWorkerAnalyzeSuccess
  | MetricsWorkerAnalyzeError
  | MetricsWorkerPlayerSharpSuccess
  | MetricsWorkerPlayerSharpError
  | MetricsWorkerPanoramicFocusSuccess
  | MetricsWorkerPanoramicFocusError;

export interface SiglipEmbeddingRequest {
  photoId: string;
  imageBlob: Blob;
  siglipModelId: string;
  playerBox: BoundingBoxNormalized | null;
  /** Fraction of the subject width/height added to each side. */
  padding: number;
  /** Historical previews can arrive without prior frame or pose measurements. */
  measureFrame: boolean;
  poseModelId?: string;
}

export interface SiglipEmbeddingResult {
  fullFrameEmbedding: Float32Array;
  playerEmbedding?: Float32Array;
  layer1?: Layer1Metrics;
  layer2?: Layer2PoseAnalysis;
}

/** One pose-guided detection whose jersey crops the worker should read. */
export interface JerseyReadTarget {
  observationKey: string;
  cacheKey: string;
  box: BoundingBoxNormalized;
  keypoints: Keypoint2D[];
  /** Maximum number of rectified crops to read for this detection. */
  maxCrops: number;
}

export interface JerseyReadTargetResult {
  observationKey: string;
  reads: BurstIdentityRead[];
}

export type InferenceWorkerRequest =
  | ({ type: "run_siglip_embeddings"; requestId: string } & SiglipEmbeddingRequest)
  | {
      type: "check_capabilities";
      requestId: string;
    }
  | {
      type: "run_layer2_pose";
      requestId: string;
      photoId: string;
      imageBlob: Blob;
      poseModelId: string;
      poseRefinementModelId?: string | null;
    }
  | {
      type: "run_layer3_siglip";
      requestId: string;
      photoId: string;
      imageBlob: Blob;
      siglipModelId: string;
    }
  | {
      type: "run_jersey_reads";
      requestId: string;
      photoId: string;
      /** Oriented preview the detections were located on. */
      imageBlob: Blob;
      /** Optional full-size display JPEG, used when its orientation matches the preview. */
      originalBlob?: Blob | null;
      modelId: string;
      targets: JerseyReadTarget[];
    }
  | {
      type: "run_hockey_detect";
      requestId: string;
      photoId: string;
      imageBlob: Blob;
      model: HockeyDetectorModel;
    }
  | {
      type: "unload_models";
      requestId: string;
    };

export type JerseyReaderFailure = "model_load_failed" | "timed_out" | "worker_failed";

export type InferenceWorkerResponse =
  | {
      type: "siglip_embeddings_result";
      requestId: string;
      photoId: string;
      ok: true;
      result: SiglipEmbeddingResult;
    }
  | {
      type: "model_progress";
      load?: ModelLoadDiagnostic;
      fileProgress?: ModelFileProgress;
      modelId: string;
      percent: number;
      statusText: string;
    }
  | {
      type: "capabilities_result";
      requestId: string;
      ok: true;
      capabilities: WebGpuCapabilityReport;
    }
  | {
      type: "layer2_pose_result";
      requestId: string;
      photoId: string;
      ok: true;
      analysis: Layer2PoseAnalysis;
    }
  | {
      type: "layer3_siglip_result";
      requestId: string;
      photoId: string;
      ok: true;
      siglipActionScore: number;
      siglipPortraitScore: number;
      siglipFramingScore: number;
      siglipMoments?: SiglipMomentScores;
      siglipGroup?: SiglipGroupScores;
      siglipPromptVersion?: number;
      siglipFallbackReason: string | null;
    }
  | {
      type: "jersey_reads_result";
      requestId: string;
      photoId: string;
      ok: true;
      reads: JerseyReadTargetResult[];
    }
  | {
      type: "hockey_detect_result";
      requestId: string;
      photoId: string;
      ok: true;
      detections: HockeyDetection[];
    }
  | {
      type: "unload_result";
      requestId: string;
      ok: true;
    }
  | {
      type: "worker_error";
      requestId: string;
      photoId?: string;
      ok: false;
      error: string;
      jerseyReaderFailure?: JerseyReaderFailure;
    };

export interface WhiteBalanceGains {
  gr: number;
  gg: number;
  gb: number;
}

export interface EnhancementMetrics {
  whiteBalance: WhiteBalanceGains;
  backgroundBlurApplied: boolean;
  low: number;
  median: number;
  high: number;
  black: number;
  white: number;
  gamma: number;
  contrastStretched: boolean;
}

export type ComputeWorkerRequest =
  | {
      type: "decode_original";
      requestId: string;
      file: Blob;
      fileName: string;
    }
  | {
      type: "render_preview";
      requestId: string;
      file: Blob;
      fileName: string;
      cacheKey: string;
      pathname: string;
      maxDim?: number;
      persistToIdb?: boolean;
    }
  | {
      type: "scan_directory";
      requestId: string;
      dirHandle: FileSystemDirectoryHandle;
      verifyCached?: Map<string, Pick<PhotoRecord, "fileSize" | "lastModified" | "learningId">>;
    }
  | {
      type: "assign_bursts";
      requestId: string;
      photos: PhotoRecord[];
      burstGapMs: number;
      burstHashSplitDistance: number;
      burstDetectionMode?: PipelineConfig["burstDetectionMode"];
      cadenceMultiplier?: number;
      minimumBurstGapMs?: number;
      maximumBurstGapMs?: number;
      maxSurvivorsPerSubBurst: number;
      burstSelectionPolicy?: BurstSelectionPolicy;
      minSharpnessGate?: number;
    }
  | {
      type: "score_and_rank";
      requestId: string;
      photos: PhotoRecord[];
      weights: ScoringWeights;
      roster: RosterPlayer[];
      portfolioConfig: PortfolioConfig;
      targetTeamName: string;
      /** Photo IDs per game; each game gets its own portfolio. */
      gameGroups?: string[][];
    }
  | {
      type: "enhance_pick";
      requestId: string;
      destination: FileSystemDirectoryHandle;
      source: EnhancementSource;
      organizePanoramicSubfolders?: boolean;
    }
  | ({
      type: "enhance_preview";
      requestId: string;
      blob: Blob;
    } & EnhancementPreviewOptions);

export type ComputeWorkerResponse =
  | ({
      type: "decode_original_result";
      requestId: string;
      ok: true;
    } & FullResolutionImage)
  | {
      type: "render_preview_result";
      requestId: string;
      ok: true;
      blob: Blob | null;
    }
  | {
      type: "scan_progress";
      requestId: string;
      count: number;
    }
  | {
      type: "scan_directory_result";
      requestId: string;
      ok: true;
      assets: DiscoveredAsset[];
    }
  | {
      type: "assign_bursts_result";
      requestId: string;
      ok: true;
      photos: PhotoRecord[];
    }
  | {
      type: "score_and_rank_result";
      requestId: string;
      ok: true;
      ranked: CompactRankedGameOutput;
    }
  | ({
      type: "enhance_pick_result";
      requestId: string;
      ok: true;
    } & EnhancedPickResult)
  | {
      type: "enhance_preview_result";
      requestId: string;
      ok: true;
      bitmap: ImageBitmap;
      width: number;
      height: number;
      metrics: EnhancementMetrics;
    }
  | {
      type: "compute_error";
      requestId: string;
      ok: false;
      error: string;
    };
