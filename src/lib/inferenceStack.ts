import {
  AutoModel,
  AutoProcessor,
  AutoTokenizer,
  AutoModelForImageTextToText,
  Florence2ForConditionalGeneration,
  RawImage,
  SiglipVisionModel,
  Tensor,
  env,
  pipeline,
  type ImageToTextPipeline,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type Processor,
  type ProgressCallback,
  type ProgressInfo,
  type ZeroShotImageClassificationOutput,
  type ZeroShotImageClassificationPipeline,
} from "@huggingface/transformers";

import type {
  BoundingBoxNormalized,
  GameJersey,
  JerseyOcrInferenceResult,
  Keypoint2D,
  Layer2PoseAnalysis,
  Layer3SemanticAnalysis,
  ModelLoadDiagnostic,
  PipelineConfig,
  PoseDetection,
  RosterPlayer,
  SiglipEmbeddingRequest,
  SiglipEmbeddingResult,
  SiglipGroupScores,
  SiglipMomentScores,
  WebGpuCapabilityReport,
} from "../types";
import { selectVitPoseMaxDetections } from "./groupInteraction";
import {
  applyHockeyIdentityHeuristics,
  buildHockeyVlmPrompt,
  detectOpponentTorsoFromRgb,
  isGoaliePosition,
  isSnoKingTargetTeam,
  parseVlmJsonWithMeta,
  type VlmSemanticPayload,
} from "./vlmPrompt";
import {
  evaluatePoseAndFraming,
  postProcessRtmoPoseOutput,
  postProcessYolo26End2EndPoseOutput,
  postProcessYoloPoseOutput,
  transposeYoloOutput,
} from "./poseScoring";
import {
  hasActiveVitPoseRefinementSession,
  refineDetectionsWithVitPose,
  unloadVitPoseRefinementSession,
} from "./vitposeRefinement";
import { selectPanoramicVitPosePriorityIndices } from "./panoramicDetection";
import { buildRectifiedJerseyDetailStripRgba, warpRectifiedCropRgba } from "./jerseyRoi";
import {
  DEFAULT_JERSEY_OCR_MODEL_ID,
  computePrimaryPlayerOcrCropBox,
  interpretJerseyOcrReads,
  mapFlorenceOcrRegionsToReads,
  planJerseyOcrRois,
  type JerseyOcrRawRead,
} from "./jerseyOcr";
import { applyTeamJersey } from "./teamJersey";
import { defaultExifMetadata } from "./canonContainer";
import { computeLayer1MetricsFromRgba } from "./imageMetrics";
import { createModelCache } from "./modelCache";
import { MODEL_DB_NAME } from "../pipeline/storageNamespace";

/**
 * Configure ONNX Runtime / Transformers.js for static hosting (e.g. GitHub Pages)
 * where COOP/COEP `SharedArrayBuffer` headers are absent.
 */
export function configureTransformersEnv(): void {
  env.allowLocalModels = false;
  if ("indexedDB" in globalThis) {
    const name = typeof DedicatedWorkerGlobalScope !== "undefined" ? self.name : MODEL_DB_NAME;
    env.customCache ??= createModelCache(name);
    env.useCustomCache = true;
  }
  if (!globalThis.crossOriginIsolated && env.backends?.onnx?.wasm) {
    env.backends.onnx.wasm.numThreads = 1;
  }
}

const fetchModelFile = env.fetch;
env.fetch = async (input, init) => {
  try {
    return await fetchModelFile(input, init);
  } catch (cause) {
    const url = new URL(input, globalThis.location?.href);
    throw new Error(`Failed to fetch ${url.hostname}/${url.pathname.split("/").pop()}`, { cause });
  }
};

configureTransformersEnv();

export type ModelProgressCallback = (
  modelId: string,
  percent: number,
  /** Human-readable status; callers display the percentage separately. */
  statusText: string,
  load?: ModelLoadDiagnostic,
) => void;

export const SIGLIP_PROMPT_VERSION = 5;

export interface SiglipZeroShotScores {
  siglipActionScore: number;
  siglipPortraitScore: number;
  siglipFramingScore: number;
  /** Hockey-specific moment contrast evidence captured in the same full-frame pass. */
  siglipMoments?: SiglipMomentScores;
  /** Group interaction SigLIP-2 v3 semantic contrast axes captured in the same full-frame pass. */
  siglipGroup?: SiglipGroupScores;
  /** Prompt-set version marker (omitted when falling back to pixel estimates). */
  siglipPromptVersion?: number;
  /** Set when the scores are a pixel estimate because the model could not run. */
  siglipFallbackReason: string | null;
}

function describeFallback(stage: string, err: unknown): string {
  const reason = err instanceof Error ? err.message : String(err);
  console.warn(`[hockey-pic] ${stage} fell back to a pixel estimate: ${reason}`);
  return reason || "unknown error";
}

const SIGLIP_CANDIDATE_LABELS = {
  actionPos1:
    "intense girls ice hockey action photo of a player skating hard in a low stride, shooting, stickhandling, or battling for the puck",
  actionPos2:
    "dynamic ice hockey game play with fast movement, flying ice spray, or goalie save",
  actionNeg:
    "static hockey players standing upright during a stoppage whistle or sitting still on the bench",
  portraitPos1:
    "sharp close-up sports portrait of a youth hockey player or goalie facing the camera with eyes clearly visible through a black wire helmet cage or goalie mask",
  portraitPos2:
    "frontal hockey player face and helmet cage with visible eyes in crisp focus",
  portraitNeg:
    "back of a hockey player's helmet and back jersey numbers turned completely away from the camera",
  framingPos1:
    "well-framed full-body ice hockey photograph showing a skater cleanly from helmet crown down to skate blades or a goalie in a dynamic crease stance",
  framingPos2:
    "cinematic tightly framed sports portrait or clean action shot of a prominent main hockey player",
  framingNeg:
    "awkwardly cropped, obstructed, or tiny distant hockey players behind cluttered rink boards and glass",
} as const;

const SIGLIP_MOMENT_LABELS = {
  effortPos1:
    "ice hockey player loading a shot with stick flexed and weight transferring forward",
  effortPos2:
    "ice hockey player releasing a powerful shot, arms driving through the puck with stick follow-through",
  effortNeg1:
    "ice hockey player coasting upright, waiting for a pass, or standing at a faceoff",
  effortNeg2:
    "ice hockey players in a casual stick battle, poke check, or routine pass",
  goaliePos1:
    "ice hockey goalie reaching out with glove or blocker making an active save at the net",
  goaliePos2:
    "ice hockey goaltender diving or extending leg pad laterally across the crease to stop a shot",
  goalieNeg1:
    "ice hockey goalie resting still in butterfly or standing idle in the crease during a stoppage",
  netPos1:
    "ice hockey goal net and red goal frame clearly visible with game action in front of the crease",
  netPos2:
    "hockey players battling or shooting right in front of the goal net and red goal posts",
  netNeg1:
    "open ice hockey rink, dasher boards, glass, or protective arena netting with no goal frame in play",
  reactionPos1:
    "ice hockey players celebrating a goal with raised arms, hugging teammates, or excited smiles",
  reactionPos2:
    "hockey team bench cheering and reacting excitedly after a big play or goal",
  reactionNeg1:
    "routine hockey line change at the bench, referee signaling, or players skating calmly",
  panoShotPos1:
    "wide ice hockey action shot showing a skater shooting the puck across the ice toward the goalie and red goal net",
  panoShotPos2:
    "panoramic ice hockey photograph with both the shooter and the goaltender in the crease visible in one wide frame",
  panoShotNeg1:
    "close-up ice hockey photo of a single player or goalie without the opposing shooter or net",
  panoShotNeg2:
    "wide hockey rink view during a faceoff, line change, or stoppage with players standing around",
  panoStoryPos1:
    "dramatic wide-angle ice hockey scoring chance connecting an attacking shooter, open ice, and a diving goaltender",
  panoStoryPos2:
    "cinematic panoramic ice hockey breakaway or one-timer shot on goal with clear separation between shooter and net",
  panoStoryNeg1:
    "cluttered ice hockey scrum or distant spectators with no clear shot on goal",
  scoreboardPos1:
    "indoor ice hockey arena electronic LED scoreboard displaying scores, game clock, period, and penalty time",
  scoreboardPos2:
    "overhead digital hockey rink scoreboard or jumbotron with glowing red and yellow numbers on a dark display",
  scoreboardNeg1:
    "ice hockey players skating, shooting, or battling on the white ice rink",
  scoreboardNeg2:
    "close-up sports photo of a hockey player or goaltender wearing jersey and helmet",
  penaltyPos1:
    "ice hockey referee with raised arm calling a penalty or players colliding, tripping, and falling on the ice",
  penaltyPos2:
    "ice hockey roughing foul, hard board check, scrum, or player skating toward the penalty box during a stoppage",
  penaltyNeg1:
    "clean open-ice hockey skating, smooth passing, or calm faceoff with no collision",
  penaltyNeg2:
    "hockey players smiling in a portrait or hugging in a goal celebration",
} as const;

const SIGLIP_BALANCE_LABELS = {
  slip: "an ice hockey skater slipping on open ice and catching a harmless fall with a glove",
  airborne: "an ice hockey skater losing balance midair with skates flying up and arms flailing",
  stumble: "a hockey player stumbling sideways, arms spread trying to regain balance during play",
  controlled: "a balanced ice hockey player leaning into a turn, striding, shooting or reaching for the puck",
  deliberate: "an ice hockey goalie making a diving save or a skater deliberately sliding to block a shot",
  celebration: "an ice hockey player jumping or sliding on the knees to celebrate a goal",
  injury: "an injured hockey player lying motionless on the ice or clutching a painful body part",
  assistance: "a trainer or teammates kneeling beside a hurt hockey player during a stoppage",
  trip: "an ice hockey player tripping or hooking another player with a stick or skate",
  hit: "a dangerous hockey hit from behind into the boards, high stick to the head or cross-check",
} as const;

const SIGLIP_GROUP_LABELS = {
  celebrationPos1:
    "two or three ice hockey teammates hugging, embracing, raising sticks, and celebrating a goal together",
  celebrationPos2:
    "hockey teammates in a joyous huddle or fist-bumping with big smiles after scoring",
  celebrationNeg1:
    "hockey players skating separately during normal play or waiting calmly for a faceoff",
  portraitPos1:
    "two or three youth hockey teammates standing close together smiling and looking directly at the camera for a shared portrait",
  portraitPos2:
    "sharp candid shared portrait of hockey teammates side by side facing the camera with visible faces",
  portraitNeg1:
    "crowded mid-action hockey scramble with players looking away or faces obscured",
  connectionPos1:
    "two hockey teammates sharing a warm moment, arm around shoulder, helmet tap, or fist bump on the ice or bench",
  connectionPos2:
    "hockey teammates encouraging each other with close eye contact and supportive body language",
  connectionNeg1:
    "unrelated hockey players standing near each other without interacting",
  duelPos1:
    "intense one-on-one ice hockey puck battle, board check, or crease duel between opposing players",
  duelPos2:
    "two opposing hockey players contesting the puck aggressively stick-to-stick",
  duelNeg1:
    "isolated hockey players skating far apart with no physical battle",
} as const;

export const ALL_SIGLIP_LABELS: string[] = [
  SIGLIP_CANDIDATE_LABELS.actionPos1,
  SIGLIP_CANDIDATE_LABELS.actionPos2,
  SIGLIP_CANDIDATE_LABELS.actionNeg,
  SIGLIP_CANDIDATE_LABELS.portraitPos1,
  SIGLIP_CANDIDATE_LABELS.portraitPos2,
  SIGLIP_CANDIDATE_LABELS.portraitNeg,
  SIGLIP_CANDIDATE_LABELS.framingPos1,
  SIGLIP_CANDIDATE_LABELS.framingPos2,
  SIGLIP_CANDIDATE_LABELS.framingNeg,
  SIGLIP_MOMENT_LABELS.effortPos1,
  SIGLIP_MOMENT_LABELS.effortPos2,
  SIGLIP_MOMENT_LABELS.effortNeg1,
  SIGLIP_MOMENT_LABELS.effortNeg2,
  SIGLIP_MOMENT_LABELS.goaliePos1,
  SIGLIP_MOMENT_LABELS.goaliePos2,
  SIGLIP_MOMENT_LABELS.goalieNeg1,
  SIGLIP_MOMENT_LABELS.netPos1,
  SIGLIP_MOMENT_LABELS.netPos2,
  SIGLIP_MOMENT_LABELS.netNeg1,
  SIGLIP_MOMENT_LABELS.reactionPos1,
  SIGLIP_MOMENT_LABELS.reactionPos2,
  SIGLIP_MOMENT_LABELS.reactionNeg1,
  SIGLIP_GROUP_LABELS.celebrationPos1,
  SIGLIP_GROUP_LABELS.celebrationPos2,
  SIGLIP_GROUP_LABELS.celebrationNeg1,
  SIGLIP_GROUP_LABELS.portraitPos1,
  SIGLIP_GROUP_LABELS.portraitPos2,
  SIGLIP_GROUP_LABELS.portraitNeg1,
  SIGLIP_GROUP_LABELS.connectionPos1,
  SIGLIP_GROUP_LABELS.connectionPos2,
  SIGLIP_GROUP_LABELS.connectionNeg1,
  SIGLIP_GROUP_LABELS.duelPos1,
  SIGLIP_GROUP_LABELS.duelPos2,
  SIGLIP_GROUP_LABELS.duelNeg1,
  SIGLIP_MOMENT_LABELS.panoShotPos1,
  SIGLIP_MOMENT_LABELS.panoShotPos2,
  SIGLIP_MOMENT_LABELS.panoShotNeg1,
  SIGLIP_MOMENT_LABELS.panoShotNeg2,
  SIGLIP_MOMENT_LABELS.panoStoryPos1,
  SIGLIP_MOMENT_LABELS.panoStoryPos2,
  SIGLIP_MOMENT_LABELS.panoStoryNeg1,
  ...Object.values(SIGLIP_BALANCE_LABELS),
  SIGLIP_MOMENT_LABELS.scoreboardPos1,
  SIGLIP_MOMENT_LABELS.scoreboardPos2,
  SIGLIP_MOMENT_LABELS.scoreboardNeg1,
  SIGLIP_MOMENT_LABELS.scoreboardNeg2,
  SIGLIP_MOMENT_LABELS.penaltyPos1,
  SIGLIP_MOMENT_LABELS.penaltyPos2,
  SIGLIP_MOMENT_LABELS.penaltyNeg1,
  SIGLIP_MOMENT_LABELS.penaltyNeg2,
];

type RuntimeDevice = "webgpu" | "wasm" | "cpu";

function defaultCpuFallbackDevice(): "wasm" | "cpu" {
  const proc = (globalThis as { process?: { release?: { name?: string } } }).process;
  return proc?.release?.name === "node" ? "cpu" : "wasm";
}

interface VisionModelSession {
  modelId: string;
  device: RuntimeDevice;
  model: PreTrainedModel;
  processor: Processor;
}

interface CachedSiglipTextBank {
  embedDim: number;
  textEmbeds: Float32Array;
  logitScale: number;
  logitBias: number;
  singleTextInputs: Record<string, unknown>;
}

interface SiglipModelSession {
  modelId: string;
  device: RuntimeDevice;
  classifier: ZeroShotImageClassificationPipeline;
  fastTextBank?: CachedSiglipTextBank | null;
}

type JerseyOcrModelSession =
  | {
      kind: "florence2";
      modelId: string;
      model: PreTrainedModel;
      processor: Processor;
      tokenizer: PreTrainedTokenizer;
    }
  | {
      kind: "image_to_text";
      modelId: string;
      recognizer: ImageToTextPipeline;
    };

interface VlmModelSession {
  modelId: string;
  device: RuntimeDevice;
  model: PreTrainedModel;
  processor: Processor;
}

type VisionStage = "pose" | "encoder";
type ModelStage = VisionStage | "siglip" | "jersey_ocr" | "vlm";

let cachedCapabilities: WebGpuCapabilityReport | null = null;
const visionSessions: Partial<Record<VisionStage, VisionModelSession>> = {};
let siglipSession: SiglipModelSession | null = null;
let jerseyOcrSession: JerseyOcrModelSession | null = null;
let vlmSession: VlmModelSession | null = null;
const failedModelLoads = new Map<string, string>();
// Tracks a confirmed active target-team goalie number seen during the current game session
// so subsequent front-facing goalie frames (where back numbers are never visible) inherit it.
const inferredActiveGoalieByTeam = new Map<string, string>();

function normalizeGoalieTeamKey(teamName: string): string {
  return teamName
    .toLowerCase()
    .split(":")[0]
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function getKnownActiveGoalie(config: PipelineConfig): string | null {
  const key = normalizeGoalieTeamKey(config.targetTeamName);
  if (!key) {
    return null;
  }
  return inferredActiveGoalieByTeam.get(key) ?? null;
}

function recordConfirmedActiveGoalie(
  payload: VlmSemanticPayload,
  config: PipelineConfig,
  rosterHint: RosterPlayer[],
): void {
  const targetKey = normalizeGoalieTeamKey(config.targetTeamName);
  if (!targetKey || rosterHint.length === 0) {
    return;
  }
  const targetGoalieNumbers = new Set(
    rosterHint
      .filter((r) => {
        if (!isGoaliePosition(r.position)) {
          return false;
        }
        const rKey = normalizeGoalieTeamKey(r.team);
        return (
          !rKey ||
          rKey === targetKey ||
          rKey.includes(targetKey) ||
          targetKey.includes(rKey)
        );
      })
      .map((r) => r.jerseyNumber.trim()),
  );
  if (targetGoalieNumbers.size === 0) {
    return;
  }
  for (const player of payload.detectedPlayers) {
    if (!player.jerseyNumber || player.confidence < 0.7) {
      continue;
    }
    const num = player.jerseyNumber.trim();
    if (!targetGoalieNumbers.has(num)) {
      continue;
    }
    if (player.team) {
      const pKey = normalizeGoalieTeamKey(player.team);
      if (
        pKey &&
        pKey !== targetKey &&
        !pKey.includes(targetKey) &&
        !targetKey.includes(pKey)
      ) {
        continue;
      }
    }
    inferredActiveGoalieByTeam.set(targetKey, num);
    return;
  }
}

function modelFailureKey(stage: ModelStage, modelId: string): string {
  return `${stage}:${modelId}`;
}

function hasOtherResidentSessions(stage: ModelStage): boolean {
  return Boolean(
    (stage !== "encoder" && visionSessions.encoder) ||
    (stage !== "pose" && (visionSessions.pose || hasActiveVitPoseRefinementSession())) ||
    (stage !== "siglip" && siglipSession) ||
    (stage !== "jersey_ocr" && jerseyOcrSession) ||
    (stage !== "vlm" && vlmSession),
  );
}

function isLikelyNetworkOrNotFoundError(err: unknown): boolean {
  const msg = err instanceof Error ? `${err.name} ${err.message}` : String(err);
  return /(404|not found|failed to fetch|networkerror|enotfound|econnrefused|unauthorized|forbidden|modelfilenotfounderror)/i.test(
    msg,
  );
}

async function unloadOtherSessions(stage: ModelStage): Promise<void> {
  if (stage !== "encoder") await unloadVisionSession("encoder");
  if (stage !== "pose") {
    await unloadVisionSession("pose");
    await unloadVitPoseRefinementSession();
  }
  if (stage !== "siglip") await unloadSiglipSession();
  if (stage !== "jersey_ocr") await unloadJerseyOcrSession();
  if (stage !== "vlm") await unloadVlmSession();
}

// Serializes model residency transitions and GPU session execution
let executionChain: Promise<unknown> = Promise.resolve();

function serializeInference<T>(fn: () => Promise<T>): Promise<T> {
  const next = executionChain.then(fn, fn);
  executionChain = next.then(
    () => undefined,
    () => undefined,
  );
  return next;
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}

function roundScore(value: number): number {
  return Math.round(clamp(value, 0, 100) * 10) / 10;
}

function createProgressBridge(
  modelId: string,
  onProgress?: ModelProgressCallback,
): ProgressCallback | undefined {
  if (!onProgress) {
    return undefined;
  }
  let lastPercent = -1;
  let lastEmitMs = 0;

  return (info: ProgressInfo) => {
    const now = Date.now();
    if (info.status === "initiate" || info.status === "download") {
      if (now - lastEmitMs >= 100) {
        lastEmitMs = now;
        onProgress(
          modelId,
          Math.max(0, lastPercent),
          `Loading ${info.file ?? modelId}...`,
        );
      }
      return;
    }

    if (info.status === "progress_total" || info.status === "progress") {
      const pct = Math.round(clamp(info.progress ?? 0, 0, 100));
      if (pct !== lastPercent && (pct >= 100 || pct - lastPercent >= 1 || now - lastEmitMs >= 120)) {
        lastPercent = pct;
        lastEmitMs = now;
        const target = info.status === "progress" && info.file ? info.file : modelId;
        onProgress(modelId, pct, `Loading ${target}`);
      }
      return;
    }

    if (info.status === "ready") {
      lastPercent = 100;
      onProgress(modelId, 100, `${modelId} ready`);
    }
  };
}

/**
 * Recursively disposes ONNX Runtime / WebGPU Tensor instances inside nested objects/arrays.
 */
function disposeTensors(target: unknown, visited = new Set<unknown>()): void {
  if (!target || typeof target !== "object" || visited.has(target)) {
    return;
  }
  visited.add(target);

  const candidate = target as { dispose?: unknown };
  if (
    typeof candidate.dispose === "function" &&
    ("ort_tensor" in (target as Record<string, unknown>) ||
      "dims" in (target as Record<string, unknown>))
  ) {
    try {
      (candidate.dispose as () => void)();
    } catch {
      // Ignore already-disposed tensor errors
    }
    return;
  }

  if (Array.isArray(target)) {
    for (const item of target) {
      disposeTensors(item, visited);
    }
    return;
  }

  for (const val of Object.values(target as Record<string, unknown>)) {
    disposeTensors(val, visited);
  }
}

async function unloadVisionSession(stage: VisionStage): Promise<void> {
  const current = visionSessions[stage];
  if (!current) {
    return;
  }
  delete visionSessions[stage];
  try {
    await current.model.dispose();
  } catch {
    // Ignore session disposal errors
  }
}

async function unloadSiglipSession(): Promise<void> {
  if (!siglipSession) {
    return;
  }
  const current = siglipSession;
  siglipSession = null;
  disposeTensors(current.fastTextBank?.singleTextInputs);
  try {
    await current.classifier.dispose();
  } catch {
    // Ignore session disposal errors
  }
}

async function unloadJerseyOcrSession(): Promise<void> {
  if (!jerseyOcrSession) {
    return;
  }
  const current = jerseyOcrSession;
  jerseyOcrSession = null;
  try {
    if (current.kind === "florence2") {
      await current.model.dispose();
    } else {
      await current.recognizer.dispose();
    }
  } catch {
    // Ignore session disposal errors
  }
}

async function unloadVlmSession(): Promise<void> {
  if (!vlmSession) {
    return;
  }
  const current = vlmSession;
  vlmSession = null;
  try {
    await current.model.dispose();
  } catch {
    // Ignore session disposal errors
  }
}

/**
 * Releases all resident WebGPU / WASM ONNX inference sessions to free unified memory.
 */
export async function unloadAllModels(): Promise<void> {
  await serializeInference(async () => {
    failedModelLoads.clear();
    inferredActiveGoalieByTeam.clear();
    await Promise.all([
      unloadVisionSession("pose"),
      unloadVitPoseRefinementSession(),
      unloadVisionSession("encoder"),
      unloadSiglipSession(),
      unloadJerseyOcrSession(),
      unloadVlmSession(),
    ]);
  });
}

/**
 * Probes browser / worker WebGPU adapter availability, shader-f16 support, and buffer limits.
 */
export async function probeWebGpuCapabilities(): Promise<WebGpuCapabilityReport> {
  configureTransformersEnv();

  const nav = (globalThis as { navigator?: Navigator | WorkerNavigator }).navigator;
  const gpu = nav?.gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    const report: WebGpuCapabilityReport = {
      webgpuAvailable: false,
      fp16Supported: false,
      adapterDescription: "WebGPU unavailable",
      maxBufferSizeMb: null,
    };
    cachedCapabilities = report;
    return report;
  }

  try {
    const adapter = await gpu.requestAdapter({
      powerPreference: "high-performance",
    });

    if (!adapter) {
      const report: WebGpuCapabilityReport = {
        webgpuAvailable: false,
        fp16Supported: false,
        adapterDescription: "No compatible WebGPU adapter found",
        maxBufferSizeMb: null,
      };
      cachedCapabilities = report;
      return report;
    }

    const fp16Supported = Boolean(adapter.features?.has?.("shader-f16"));
    let info = adapter.info;
    if (!info && typeof adapter.requestAdapterInfo === "function") {
      try {
        info = await adapter.requestAdapterInfo();
      } catch {
        info = undefined;
      }
    }

    const descParts = [
      info?.description,
      info?.device,
      info?.vendor,
      info?.architecture,
    ]
      .map((s) => (typeof s === "string" ? s.trim() : ""))
      .filter((s, idx, arr) => Boolean(s) && arr.indexOf(s) === idx);

    const maxBufferBytes = adapter.limits?.maxBufferSize;
    const maxBufferSizeMb =
      typeof maxBufferBytes === "number" && maxBufferBytes > 0
        ? Math.round(maxBufferBytes / (1024 * 1024))
        : null;

    const report: WebGpuCapabilityReport = {
      webgpuAvailable: true,
      fp16Supported,
      adapterDescription:
        descParts.length > 0 ? descParts.join(" · ") : "WebGPU High-Performance Adapter",
      maxBufferSizeMb,
    };
    cachedCapabilities = report;
    return report;
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    const report: WebGpuCapabilityReport = {
      webgpuAvailable: false,
      fp16Supported: false,
      adapterDescription: `WebGPU probe failed (${detail})`,
      maxBufferSizeMb: null,
    };
    cachedCapabilities = report;
    return report;
  }
}

async function getCapabilities(): Promise<WebGpuCapabilityReport> {
  if (cachedCapabilities) {
    return cachedCapabilities;
  }
  return probeWebGpuCapabilities();
}

/**
 * Pure TypedArray sub-rectangle crop on a `RawImage` (works identically in Worker, Browser, and Node).
 */
function cropRawImageNormalized(
  image: RawImage,
  box: BoundingBoxNormalized,
): RawImage | null {
  const w = image.width;
  const h = image.height;
  const c = image.channels;
  if (w < 4 || h < 4) {
    return null;
  }

  const x0 = clamp(Math.floor(box.x1 * w), 0, w - 1);
  const y0 = clamp(Math.floor(box.y1 * h), 0, h - 1);
  const x1 = clamp(Math.ceil(box.x2 * w), x0 + 1, w);
  const y1 = clamp(Math.ceil(box.y2 * h), y0 + 1, h);

  const cropW = x1 - x0;
  const cropH = y1 - y0;
  if (cropW < 8 || cropH < 8) {
    return null;
  }

  const out = new Uint8ClampedArray(cropW * cropH * c);
  const src = image.data;
  const rowStride = cropW * c;
  for (let row = 0; row < cropH; row++) {
    const srcStart = ((y0 + row) * w + x0) * c;
    const dstStart = row * rowStride;
    out.set(src.subarray(srcStart, srcStart + rowStride), dstStart);
  }

  return new RawImage(out, cropW, cropH, c);
}

/**
 * Pure bilinear resizer on `RawImage` so resizing works identically in Web Workers and headless Node.
 */
function resizeRawImageBilinear(
  image: RawImage,
  targetWidth: number,
  targetHeight: number,
): RawImage {
  const srcW = image.width;
  const srcH = image.height;
  const channels = image.channels;
  const dstW = Math.max(1, Math.round(targetWidth));
  const dstH = Math.max(1, Math.round(targetHeight));

  if (dstW === srcW && dstH === srcH) {
    return image;
  }

  const src = image.data;
  const dst = new Uint8ClampedArray(dstW * dstH * channels);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  for (let y = 0; y < dstH; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = clamp(Math.floor(fy), 0, srcH - 1);
    const y1 = Math.min(y0 + 1, srcH - 1);
    const wy = clamp(fy - y0, 0, 1);

    for (let x = 0; x < dstW; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = clamp(Math.floor(fx), 0, srcW - 1);
      const x1 = Math.min(x0 + 1, srcW - 1);
      const wx = clamp(fx - x0, 0, 1);

      const idx00 = (y0 * srcW + x0) * channels;
      const idx10 = (y0 * srcW + x1) * channels;
      const idx01 = (y1 * srcW + x0) * channels;
      const idx11 = (y1 * srcW + x1) * channels;
      const dstIdx = (y * dstW + x) * channels;

      for (let c = 0; c < channels; c++) {
        const top = src[idx00 + c] * (1 - wx) + src[idx10 + c] * wx;
        const bot = src[idx01 + c] * (1 - wx) + src[idx11 + c] * wx;
        dst[dstIdx + c] = Math.round(top * (1 - wy) + bot * wy);
      }
    }
  }

  return new RawImage(dst, dstW, dstH, channels);
}

function boundRawImageDimensions(
  image: RawImage,
  minLongSide: number,
  maxLongSide: number,
): RawImage {
  const longSide = Math.max(image.width, image.height);
  if (longSide <= 0) {
    return image;
  }
  if (longSide > maxLongSide) {
    const scale = maxLongSide / longSide;
    return resizeRawImageBilinear(
      image,
      Math.max(28, Math.round(image.width * scale)),
      Math.max(28, Math.round(image.height * scale)),
    );
  }
  if (longSide < minLongSide) {
    const scale = minLongSide / longSide;
    return resizeRawImageBilinear(
      image,
      Math.max(28, Math.round(image.width * scale)),
      Math.max(28, Math.round(image.height * scale)),
    );
  }
  return image;
}

async function decodeImageSafely(imageBlob: Blob): Promise<RawImage | null> {
  try {
    return await RawImage.fromBlob(imageBlob);
  } catch {
    if (typeof createImageBitmap === "function" && typeof OffscreenCanvas !== "undefined") {
      try {
        const bmp = await createImageBitmap(imageBlob);
        const canvas = new OffscreenCanvas(bmp.width, bmp.height);
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.drawImage(bmp, 0, 0);
          const data = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
          bmp.close();
          return new RawImage(data, canvas.width, canvas.height, 4);
        }
        bmp.close();
      } catch {
        return null;
      }
    }
    return null;
  }
}

/**
 * Deterministic Canvas/RGBA foreground silhouette fallback used ONLY when offline
 * or when remote ONNX model weights cannot be fetched, ensuring the UI never deadlocks.
 */
function computeDeterministicPoseFallback(
  rawImage: RawImage | null,
): Layer2PoseAnalysis {
  if (!rawImage || rawImage.width < 8 || rawImage.height < 8) {
    return evaluatePoseAndFraming([], 1000, 1000);
  }

  const rgbaImg = rawImage.clone().rgba();
  const w = rgbaImg.width;
  const h = rgbaImg.height;
  const data = rgbaImg.data;

  // Locate non-ice foreground skater silhouette (saturated or dark uniform pixels vs bright white ice)
  const stepX = Math.max(1, Math.floor(w / 64));
  const stepY = Math.max(1, Math.floor(h / 64));

  let sumWeight = 0;
  let sumX = 0;
  let sumY = 0;
  let minFgX = w;
  let maxFgX = 0;
  let minFgY = h;
  let maxFgY = 0;

  for (let y = Math.floor(h * 0.06); y < Math.floor(h * 0.96); y += stepY) {
    for (let x = Math.floor(w * 0.06); x < Math.floor(w * 0.94); x += stepX) {
      const idx = (y * w + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

      // Non-ice jersey/equipment pixels have lower luminance or stronger color saturation than rink ice
      const isNonIce = lum < 162 || sat > 0.22;
      if (isNonIce) {
        const centerBias = 1 - 0.45 * Math.hypot(x / w - 0.5, y / h - 0.5);
        const weight = Math.max(0.2, centerBias) * (sat * 1.4 + (255 - lum) / 255);
        sumWeight += weight;
        sumX += x * weight;
        sumY += y * weight;
        minFgX = Math.min(minFgX, x);
        maxFgX = Math.max(maxFgX, x);
        minFgY = Math.min(minFgY, y);
        maxFgY = Math.max(maxFgY, y);
      }
    }
  }

  if (sumWeight < 1.5 || maxFgX <= minFgX || maxFgY <= minFgY) {
    return evaluatePoseAndFraming([], w, h);
  }

  const cx = clamp(sumX / sumWeight / w, 0.2, 0.8);
  const cy = clamp(sumY / sumWeight / h, 0.25, 0.78);
  const estW = clamp(((maxFgX - minFgX) / w) * 0.72, 0.18, 0.56);
  const estH = clamp(((maxFgY - minFgY) / h) * 0.82, 0.28, 0.82);

  const x1 = clamp(cx - estW * 0.5, 0.02, 0.9);
  const x2 = clamp(cx + estW * 0.5, x1 + 0.08, 0.98);
  const y1 = clamp(cy - estH * 0.5, 0.03, 0.85);
  const y2 = clamp(cy + estH * 0.5, y1 + 0.12, 0.96);

  const bw = x2 - x1;
  const bh = y2 - y1;
  const syntheticDetection: PoseDetection = {
    box: { x1, y1, x2, y2 },
    score: 0.55,
    keypoints: [
      // Silhouette fallback cannot observe face/eyes; keep head scores at 0 so it never fabricates "Eyes ✓"
      { x: cx, y: y1 + bh * 0.12, score: 0 }, // 0 nose
      { x: cx - bw * 0.06, y: y1 + bh * 0.1, score: 0 }, // 1 left_eye
      { x: cx + bw * 0.06, y: y1 + bh * 0.1, score: 0 }, // 2 right_eye
      { x: cx - bw * 0.12, y: y1 + bh * 0.12, score: 0 }, // 3 left_ear
      { x: cx + bw * 0.12, y: y1 + bh * 0.12, score: 0 }, // 4 right_ear
      { x: cx - bw * 0.24, y: y1 + bh * 0.25, score: 0.55 }, // 5 left_shoulder
      { x: cx + bw * 0.24, y: y1 + bh * 0.26, score: 0.55 }, // 6 right_shoulder
      { x: cx - bw * 0.32, y: y1 + bh * 0.42, score: 0.45 }, // 7 left_elbow
      { x: cx + bw * 0.3, y: y1 + bh * 0.42, score: 0.45 }, // 8 right_elbow
      { x: cx - bw * 0.36, y: y1 + bh * 0.52, score: 0.42 }, // 9 left_wrist
      { x: cx + bw * 0.28, y: y1 + bh * 0.5, score: 0.42 }, // 10 right_wrist
      { x: cx - bw * 0.16, y: y1 + bh * 0.56, score: 0.5 }, // 11 left_hip
      { x: cx + bw * 0.16, y: y1 + bh * 0.56, score: 0.5 }, // 12 right_hip
      { x: cx - bw * 0.22, y: y1 + bh * 0.76, score: 0.46 }, // 13 left_knee
      { x: cx + bw * 0.22, y: y1 + bh * 0.75, score: 0.46 }, // 14 right_knee
      { x: cx - bw * 0.26, y: y1 + bh * 0.94, score: 0.42 }, // 15 left_ankle
      { x: cx + bw * 0.26, y: y1 + bh * 0.94, score: 0.42 }, // 16 right_ankle
    ],
  };

  const clampedData =
    data instanceof Uint8ClampedArray ? data : new Uint8ClampedArray(data);

  return evaluatePoseAndFraming([syntheticDetection], w, h, clampedData);
}

function computeDeterministicSiglipFallback(
  rawImage: RawImage | null,
): Omit<SiglipZeroShotScores, "siglipFallbackReason"> {
  if (!rawImage || rawImage.width < 8 || rawImage.height < 8) {
    return {
      siglipActionScore: 50,
      siglipPortraitScore: 50,
      siglipFramingScore: 50,
    };
  }

  const rgba = rawImage.clone().rgba();
  const w = rgba.width;
  const h = rgba.height;
  const d = rgba.data;

  let centerEdgeEnergy = 0;
  let outerEdgeEnergy = 0;
  let centerSamples = 0;
  let outerSamples = 0;

  const stepX = Math.max(1, Math.floor(w / 48));
  const stepY = Math.max(1, Math.floor(h / 48));

  for (let y = 1; y < h - 1; y += stepY) {
    for (let x = 1; x < w - 1; x += stepX) {
      const idx = (y * w + x) * 4;
      const idxR = (y * w + x + 1) * 4;
      const idxD = ((y + 1) * w + x) * 4;
      const lum = 0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2];
      const lumR = 0.299 * d[idxR] + 0.587 * d[idxR + 1] + 0.114 * d[idxR + 2];
      const lumD = 0.299 * d[idxD] + 0.587 * d[idxD + 1] + 0.114 * d[idxD + 2];
      const grad = Math.hypot(lumR - lum, lumD - lum);

      const inCenter = x >= w * 0.22 && x <= w * 0.78 && y >= h * 0.15 && y <= h * 0.85;
      if (inCenter) {
        centerEdgeEnergy += grad;
        centerSamples++;
      } else {
        outerEdgeEnergy += grad;
        outerSamples++;
      }
    }
  }

  const meanCenter = centerSamples > 0 ? centerEdgeEnergy / centerSamples : 12;
  const meanOuter = outerSamples > 0 ? outerEdgeEnergy / outerSamples : 12;
  const subjectSeparation = meanCenter / Math.max(4, meanOuter);

  return {
    siglipActionScore: roundScore(38 + clamp(meanCenter * 1.35, 0, 48)),
    siglipPortraitScore: roundScore(32 + clamp((subjectSeparation - 0.8) * 34, 0, 52)),
    siglipFramingScore: roundScore(42 + clamp((subjectSeparation - 0.75) * 28, 0, 46)),
  };
}

async function loadVisionSessionOnce(
  stage: VisionStage,
  modelId: string,
  onProgress?: ModelProgressCallback,
  allowCpuFallback = true,
): Promise<VisionModelSession> {
  const caps = await getCapabilities();
  const progress_callback = createProgressBridge(modelId, onProgress);

  const processor = await AutoProcessor.from_pretrained(modelId, {
    progress_callback,
  });
  const Model = stage === "encoder" ? SiglipVisionModel : AutoModel;

  if (caps.webgpuAvailable) {
    const preferredDtype = stage === "pose" && caps.fp16Supported ? "fp16" : "fp32";
    let webgpuErr: unknown;
    try {
      const model = await Model.from_pretrained(modelId, {
        device: "webgpu",
        dtype: preferredDtype,
        progress_callback,
      });
      return { modelId, device: "webgpu", model, processor };
    } catch (err) {
      webgpuErr = err;
      if (preferredDtype === "fp16") {
        try {
          const model = await Model.from_pretrained(modelId, {
            device: "webgpu",
            dtype: "fp32",
            progress_callback,
          });
          return { modelId, device: "webgpu", model, processor };
        } catch (fp32Err) {
          webgpuErr = fp32Err;
        }
      }
      // If another GPU model is still resident, let the caller evict it and retry WebGPU
      // before silently degrading to CPU/WASM.
      if (!allowCpuFallback) throw webgpuErr;
    }
  }

  // Keep the same frozen fp32 vision graph on both devices for comparable vectors.
  const cpuDevice = defaultCpuFallbackDevice();
  const loadCpu = (dtype: "fp32" | "q8") =>
    Model.from_pretrained(modelId, {
      device: cpuDevice,
      dtype,
      progress_callback,
    });
  const model = stage === "encoder"
    ? await loadCpu("fp32")
    : await loadCpu("q8").catch(() => loadCpu("fp32"));

  return { modelId, device: cpuDevice, model, processor };
}

async function ensureVisionSession(
  stage: VisionStage,
  modelId: string,
  onProgress?: ModelProgressCallback,
): Promise<VisionModelSession> {
  const current = visionSessions[stage];
  if (current?.modelId === modelId) return current;

  const failKey = modelFailureKey(stage, modelId);
  const priorError = failedModelLoads.get(failKey);
  if (priorError !== undefined) {
    throw new Error(priorError);
  }

  await unloadVisionSession(stage);

  try {
    const canEvictOthers = hasOtherResidentSessions(stage);
    let session: VisionModelSession;
    try {
      session = await loadVisionSessionOnce(stage, modelId, onProgress, !canEvictOthers);
    } catch (err) {
      if (!canEvictOthers || isLikelyNetworkOrNotFoundError(err)) throw err;
      await unloadOtherSessions(stage);
      session = await loadVisionSessionOnce(stage, modelId, onProgress, true);
    }
    visionSessions[stage] = session;
    return session;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    failedModelLoads.set(failKey, msg);
    onProgress?.(modelId, 100, stage === "pose" ? "Unavailable — using fallback" : "Encoder unavailable");
    throw err;
  }
}

const SIGLIP_DEFAULT_TEXT_LENGTH = 64;

/**
 * The zero-shot pipeline pads SigLIP text with `padding: "max_length"` but cannot pass a
 * length, so the tokenizer pads to `model_max_length`. SigLIP ONNX exports ship the HF
 * sentinel (1e30) there, which throws "Invalid array length". Cap it to the trained length.
 */
export function capSiglipTokenizerLength(
  classifier: Pick<ZeroShotImageClassificationPipeline, "tokenizer">,
): void {
  const config = (
    classifier.tokenizer as unknown as {
      _tokenizerConfig?: { model_max_length?: unknown; max_length?: unknown };
    }
  )._tokenizerConfig;
  if (!config) return;
  const current = Number(config.model_max_length);
  if (Number.isFinite(current) && current > 0 && current <= 4096) return;
  const trained = Number(config.max_length);
  config.model_max_length =
    Number.isInteger(trained) && trained > 0 && trained <= 4096
      ? trained
      : SIGLIP_DEFAULT_TEXT_LENGTH;
}

/**
 * Precomputes the normalized text embeddings and exact `logit_scale` / `logit_bias`
 * for `ALL_SIGLIP_LABELS` once per session so per-photo zero-shot scoring only runs a
 * `[1, 64]` text stub instead of re-encoding the full prompt set on every photo.
 */
export async function buildCachedSiglipTextBank(
  classifier: ZeroShotImageClassificationPipeline,
): Promise<CachedSiglipTextBank | null> {
  const modelFn = classifier?.model as unknown as
    | (((inputs: Record<string, unknown>) => Promise<Record<string, unknown>>) & {
        config?: { model_type?: string };
      })
    | undefined;
  const tokenizerFn = classifier?.tokenizer as unknown as
    | ((
        texts: string[],
        options: { padding: string; truncation: boolean },
      ) => Record<string, unknown>)
    | undefined;
  const processorFn = classifier?.processor as unknown as
    | ((image: RawImage) => Promise<Record<string, unknown>>)
    | undefined;

  if (
    typeof modelFn !== "function" ||
    typeof tokenizerFn !== "function" ||
    typeof processorFn !== "function" ||
    modelFn.config?.model_type !== "siglip"
  ) {
    return null;
  }

  const labelCount = ALL_SIGLIP_LABELS.length;
  const texts = ALL_SIGLIP_LABELS.map((label) => `This is a photo of ${label}`);
  let allTextInputs: Record<string, unknown> | null = null;
  let singleTextInputs: Record<string, unknown> | null = null;
  let calibImgInputs: Record<string, unknown> | null = null;
  let calibOut: Record<string, unknown> | null = null;

  try {
    allTextInputs = tokenizerFn(texts, { padding: "max_length", truncation: true });
    singleTextInputs = tokenizerFn([texts[0]!], { padding: "max_length", truncation: true });

    const calibPixels = new Uint8ClampedArray(224 * 224 * 3);
    for (let y = 0; y < 224; y += 1) {
      for (let x = 0; x < 224; x += 1) {
        const idx = (y * 224 + x) * 3;
        calibPixels[idx] = (x * 3 + y) & 255;
        calibPixels[idx + 1] = (x + y * 5) & 255;
        calibPixels[idx + 2] = (255 - x) & 255;
      }
    }
    const calibImage = new RawImage(calibPixels, 224, 224, 3);
    calibImgInputs = await processorFn(calibImage);
    calibOut = await modelFn({
      ...allTextInputs,
      pixel_values: calibImgInputs.pixel_values,
    });

    const textTensor = calibOut.text_embeds as
      | { dims?: number[]; data?: Float32Array }
      | undefined;
    const imgTensor = calibOut.image_embeds as
      | { dims?: number[]; data?: Float32Array }
      | undefined;
    const logitsTensor = calibOut.logits_per_image as
      | { dims?: number[]; data?: Float32Array }
      | undefined;

    const embedDim = textTensor?.dims?.[1] ?? 0;
    if (
      !textTensor ||
      !imgTensor ||
      !logitsTensor ||
      !(textTensor.data instanceof Float32Array) ||
      !(imgTensor.data instanceof Float32Array) ||
      !(logitsTensor.data instanceof Float32Array) ||
      textTensor.dims?.[0] !== labelCount ||
      embedDim <= 0 ||
      imgTensor.dims?.[0] !== 1 ||
      imgTensor.dims?.[1] !== embedDim ||
      logitsTensor.dims?.[0] !== 1 ||
      logitsTensor.dims?.[1] !== labelCount
    ) {
      disposeTensors(singleTextInputs);
      return null;
    }

    const textEmbeds = new Float32Array(textTensor.data);
    const imgEmb = imgTensor.data;
    const logits = logitsTensor.data;
    const dots = new Float64Array(labelCount);

    let sumX = 0;
    let sumY = 0;
    for (let j = 0; j < labelCount; j += 1) {
      const offset = j * embedDim;
      let dot = 0;
      for (let k = 0; k < embedDim; k += 1) {
        dot += imgEmb[k] * textEmbeds[offset + k];
      }
      dots[j] = dot;
      sumX += dot;
      sumY += logits[j];
    }

    const meanX = sumX / labelCount;
    const meanY = sumY / labelCount;
    let varX = 0;
    let covXY = 0;
    for (let j = 0; j < labelCount; j += 1) {
      const dx = dots[j] - meanX;
      const dy = logits[j] - meanY;
      varX += dx * dx;
      covXY += dx * dy;
    }

    if (!(varX > 1e-8)) {
      disposeTensors(singleTextInputs);
      return null;
    }

    const logitScale = covXY / varX;
    const logitBias = meanY - logitScale * meanX;
    if (!Number.isFinite(logitScale) || !Number.isFinite(logitBias) || logitScale <= 0) {
      disposeTensors(singleTextInputs);
      return null;
    }

    let maxAbsLogitErr = 0;
    for (let j = 0; j < labelCount; j += 1) {
      const predicted = logitScale * dots[j] + logitBias;
      const err = Math.abs(predicted - logits[j]);
      if (err > maxAbsLogitErr) maxAbsLogitErr = err;
    }
    if (maxAbsLogitErr > 1e-3) {
      disposeTensors(singleTextInputs);
      return null;
    }

    const retainedSingleInputs = singleTextInputs;
    singleTextInputs = null;
    return {
      embedDim,
      textEmbeds,
      logitScale,
      logitBias,
      singleTextInputs: retainedSingleInputs,
    };
  } catch {
    disposeTensors(singleTextInputs);
    return null;
  } finally {
    disposeTensors(allTextInputs);
    disposeTensors(calibImgInputs);
    disposeTensors(calibOut);
  }
}

async function loadWebGpuModel<T>(
  stage: ModelLoadDiagnostic["stage"],
  modelId: string,
  onProgress: ModelProgressCallback | undefined,
  load: (options: {
    device: "webgpu";
    progress_callback?: ProgressCallback;
    session_options: { executionProviders: ["webgpu"] };
  }, precision: "fp16" | "fp32") => Promise<T>,
): Promise<T> {
  const key = modelFailureKey(stage, modelId);
  const priorError = failedModelLoads.get(key);
  if (priorError !== undefined) throw new Error(priorError);

  const label = stage === "siglip" ? "Action" : "Jersey OCR";
  const caps = await getCapabilities();
  const precision: ModelLoadDiagnostic["precision"] = caps.fp16Supported ? "fp16" : "fp32";
  const context = { modelId, precision, ...caps, transformers: env.version, runtime: env.backends.onnx.versions };
  const started = performance.now();
  let attemptNumber = 0;
  const files = new Set<string>();
  const loaded = new Set<string>();
  const diagnostic = (state: ModelLoadDiagnostic["state"]): ModelLoadDiagnostic => ({
    stage, state, precision, attempt: attemptNumber,
    elapsedMs: Math.round(performance.now() - started),
    filesLoaded: loaded.size, filesStarted: files.size,
  });
  const attempt = async () => {
    attemptNumber++;
    files.clear();
    loaded.clear();
    onProgress?.(modelId, 0, `Starting ${label} WebGPU load`, diagnostic("loading"));
    if (!caps.webgpuAvailable) throw new Error(`${label} requires WebGPU; CPU fallback is disabled.`);
    const forward = createProgressBridge(modelId, (id, percent, text) =>
      onProgress?.(id, percent, text, diagnostic("loading")));
    console.info(`[hockey-pic] ${label} WebGPU load started`, context, diagnostic("loading"));
    const session = await load({
      device: "webgpu",
      progress_callback(info) {
        if (info.status === "initiate" || info.status === "done") {
          files.add(info.file);
          if (info.status === "done") loaded.add(info.file);
          console.debug(`[hockey-pic] ${label} ${info.status}: ${info.file}`, diagnostic("loading"));
        }
        forward?.(info);
      },
      // ORT assigns some shape operations to the host even in a WebGPU session.
      // Banning those nodes prevents Florence from initializing at all.
      session_options: { executionProviders: ["webgpu"] },
    }, precision);
    const ready = diagnostic("ready");
    console.info(`[hockey-pic] ${label} WebGPU session ready`, ready);
    onProgress?.(modelId, 100, `${label} WebGPU session ready`, ready);
    return session;
  };

  try {
    try {
      return await attempt();
    } catch (err) {
      if (!caps.webgpuAvailable || !hasOtherResidentSessions(stage) || isLikelyNetworkOrNotFoundError(err)) throw err;
      console.warn(`[hockey-pic] ${label} WebGPU load failed; freeing other models and retrying`, context, err);
      await unloadOtherSessions(stage);
      return await attempt();
    }
  } catch (err) {
    const failed = diagnostic("failed");
    console.error(`[hockey-pic] ${label} WebGPU load failed`, context, failed, err);
    const message = `${label} WebGPU load (${precision}): ${err instanceof Error ? err.message : String(err)}`;
    failedModelLoads.set(key, message);
    onProgress?.(modelId, 100, message, failed);
    throw new Error(message, { cause: err });
  }
}

async function ensureSiglipSession(
  modelId: string,
  onProgress?: ModelProgressCallback,
): Promise<SiglipModelSession> {
  if (siglipSession && siglipSession.modelId === modelId) {
    return siglipSession;
  }

  await unloadSiglipSession();
  siglipSession = await loadWebGpuModel<SiglipModelSession>("siglip", modelId, onProgress, async (options, dtype) => {
    const classifier = await pipeline("zero-shot-image-classification", modelId, { ...options, dtype });
    capSiglipTokenizerLength(classifier);
    const fastTextBank = await buildCachedSiglipTextBank(classifier);
    return { modelId, device: options.device, classifier, fastTextBank };
  });
  return siglipSession;
}

async function ensureJerseyOcrSession(
  modelId: string,
  onProgress?: ModelProgressCallback,
): Promise<JerseyOcrModelSession> {
  if (jerseyOcrSession && jerseyOcrSession.modelId === modelId) {
    return jerseyOcrSession;
  }
  await unloadJerseyOcrSession();
  jerseyOcrSession = await loadWebGpuModel<JerseyOcrModelSession>(
    "jersey_ocr", modelId, onProgress, async (options, dtype) => {
      if (!modelId.toLowerCase().includes("florence-2")) {
        const recognizer = await pipeline("image-to-text", modelId, { ...options, dtype });
        return { kind: "image_to_text", modelId, recognizer };
      }
      const { progress_callback } = options;
      const [processor, tokenizer] = await Promise.all([
        AutoProcessor.from_pretrained(modelId, { progress_callback }),
        AutoTokenizer.from_pretrained(modelId, { progress_callback }),
      ]);
      const model = await Florence2ForConditionalGeneration.from_pretrained(modelId, {
        ...options,
        dtype: {
          embed_tokens: dtype,
          vision_encoder: dtype,
          encoder_model: "q4",
          decoder_model_merged: "q4",
        },
      });
      return { kind: "florence2", modelId, model, processor, tokenizer };
    },
  );
  return jerseyOcrSession;
}

async function loadVlmSessionOnce(
  modelId: string,
  onProgress?: ModelProgressCallback,
): Promise<VlmModelSession> {
  const caps = await getCapabilities();
  const progress_callback = createProgressBridge(modelId, onProgress);

  const processor = await AutoProcessor.from_pretrained(modelId, {
    progress_callback,
  });

  // There is no CPU fallback: a 2B model would need minutes per photo there.
  if (!caps.webgpuAvailable) throw new Error("The jersey model needs WebGPU.");
  const model = await AutoModelForImageTextToText.from_pretrained(modelId, {
    device: "webgpu",
    dtype: caps.fp16Supported ? "q4f16" : "q4",
    progress_callback,
  });
  return { modelId, device: "webgpu", model, processor };
}

async function ensureVlmSession(
  modelId: string,
  onProgress?: ModelProgressCallback,
): Promise<VlmModelSession> {
  if (vlmSession && vlmSession.modelId === modelId) {
    return vlmSession;
  }

  const failKey = modelFailureKey("vlm", modelId);
  const priorError = failedModelLoads.get(failKey);
  if (priorError !== undefined) {
    throw new Error(priorError);
  }

  await unloadVlmSession();

  try {
    vlmSession = await loadVlmSessionOnce(modelId, onProgress);
    return vlmSession;
  } catch (err) {
    if (
      hasOtherResidentSessions("vlm") &&
      !isLikelyNetworkOrNotFoundError(err)
    ) {
      await unloadOtherSessions("vlm");
      try {
        vlmSession = await loadVlmSessionOnce(modelId, onProgress);
        return vlmSession;
      } catch (retryErr) {
        const msg = retryErr instanceof Error ? retryErr.message : String(retryErr);
        failedModelLoads.set(failKey, msg);
        onProgress?.(modelId, 100, "Unavailable — using fallback");
        throw retryErr;
      }
    }
    const msg = err instanceof Error ? err.message : String(err);
    failedModelLoads.set(failKey, msg);
    onProgress?.(modelId, 100, "Unavailable — using fallback");
    throw err;
  }
}

/**
 * Dispatches pose model ONNX outputs across supported COCO-17 pose families:
 * - OpenMMLab RTMO (`{ dets: [B, N, 5], keypoints: [B, N, 17, 3] }`)
 * - NMS-free end-to-end YOLO26 (`[B, 300, 57]` or `[300, 57]`)
 * - Standard YOLOv8 / YOLOv8-P6 (`[B, 56, 8400/34000]` or `[B, anchors, 56]`)
 */
export function decodePoseModelOutputs(
  outputs: Record<string, unknown>,
  scaledWidth: number,
  scaledHeight: number,
  origWidth: number,
  origHeight: number,
): PoseDetection[] {
  const detsTensor = outputs.dets as
    | { dims?: number[]; data?: Float32Array | number[] }
    | undefined;
  const keypointsTensor = outputs.keypoints as
    | { dims?: number[]; data?: Float32Array | number[] }
    | undefined;
  if (
    detsTensor &&
    keypointsTensor &&
    Array.isArray(detsTensor.dims) &&
    detsTensor.data &&
    Array.isArray(keypointsTensor.dims) &&
    keypointsTensor.data
  ) {
    const numDetections =
      detsTensor.dims.length === 3 ? detsTensor.dims[1] : detsTensor.dims[0];
    const numKeypoints =
      keypointsTensor.dims.length === 4
        ? keypointsTensor.dims[2]
        : keypointsTensor.dims.length === 3
          ? keypointsTensor.dims[1]
          : 17;
    return postProcessRtmoPoseOutput(
      detsTensor.data,
      keypointsTensor.data,
      numDetections ?? 0,
      scaledWidth,
      scaledHeight,
      origWidth,
      origHeight,
      0.25,
      numKeypoints ?? 17,
    );
  }

  const outputTensor = (outputs.output0 ??
    outputs.logits ??
    Object.values(outputs)[0]) as
    | {
        dims?: number[];
        data?: Float32Array | number[];
      }
    | undefined;

  if (!outputTensor || !Array.isArray(outputTensor.dims) || !outputTensor.data) {
    throw new Error("Unexpected pose model output tensor shape.");
  }

  const dims = outputTensor.dims;
  const isYolo26End2End =
    (dims.length === 3 && dims[2] === 57) ||
    (dims.length === 2 && dims[1] === 57);
  if (isYolo26End2End) {
    const numDetections = dims.length === 3 ? dims[1] : dims[0];
    const numChannels = dims.length === 3 ? dims[2] : dims[1];
    return postProcessYolo26End2EndPoseOutput(
      outputTensor.data,
      numDetections,
      numChannels,
      scaledWidth,
      scaledHeight,
      origWidth,
      origHeight,
    );
  }

  if (dims.length === 3 && dims[1] < dims[2]) {
    // Standard [1, 56, 8400] or P6 [1, 56, 34000] -> transpose to [anchors, 56]
    const numChannels = dims[1];
    const numAnchors = dims[2];
    const transposed = transposeYoloOutput(
      outputTensor.data,
      numChannels,
      numAnchors,
    );
    return postProcessYoloPoseOutput(
      transposed,
      numAnchors,
      numChannels,
      scaledWidth,
      scaledHeight,
      origWidth,
      origHeight,
    );
  }

  // Already [1, 8400, 56] or [8400, 56]
  const numAnchors = dims.length === 3 ? dims[1] : dims[0];
  const numChannels = dims.length === 3 ? dims[2] : dims[1];
  return postProcessYoloPoseOutput(
    outputTensor.data,
    numAnchors,
    numChannels,
    scaledWidth,
    scaledHeight,
    origWidth,
    origHeight,
  );
}

/**
 * Runs Stage 2 pose keypoint inference + geometric/kinematic + local eye-plane focus scoring.
 */
export async function runPoseInference(
  imageBlob: Blob,
  modelId: string,
  onProgress?: ModelProgressCallback,
  includePlayerSharpness = false,
  refinementModelId?: string | null,
): Promise<Layer2PoseAnalysis> {
  configureTransformersEnv();

  return serializeInference(async () => {
    const rawImage = await decodeImageSafely(imageBlob);
    if (!rawImage) {
      return {
        ...evaluatePoseAndFraming([], 1000, 1000),
        fallbackReason: describeFallback("Pose", "the preview image could not be decoded"),
      };
    }

    const rgbaData =
      rawImage.channels === 4
        ? rawImage.data instanceof Uint8ClampedArray
          ? rawImage.data.slice()
          : new Uint8ClampedArray(rawImage.data)
        : (() => {
            const converted = rawImage.clone().rgba();
            return converted.data instanceof Uint8ClampedArray
              ? converted.data
              : new Uint8ClampedArray(converted.data);
          })();

    try {
      const session = await ensureVisionSession("pose", modelId, onProgress);
      let inputs: Record<string, unknown> | null = null;
      let outputs: Record<string, unknown> | null = null;

      try {
        inputs = (await session.processor(rawImage)) as Record<string, unknown>;
        const pixelValues = inputs.pixel_values as {
          dims?: number[];
        };

        const reshapedSizes = inputs.reshaped_input_sizes as
          | [number, number][]
          | undefined;
        const originalSizes = inputs.original_sizes as
          | [number, number][]
          | undefined;

        const scaledHeight =
          reshapedSizes?.[0]?.[0] ?? pixelValues?.dims?.[2] ?? rawImage.height;
        const scaledWidth =
          reshapedSizes?.[0]?.[1] ?? pixelValues?.dims?.[3] ?? rawImage.width;
        const origHeight = originalSizes?.[0]?.[0] ?? rawImage.height;
        const origWidth = originalSizes?.[0]?.[1] ?? rawImage.width;

        // Ultralytics YOLOv8 ONNX expects `images` while HF vision models expect `pixel_values`
        const modelInputs: Record<string, unknown> = {
          ...inputs,
          images: inputs.pixel_values,
          pixel_values: inputs.pixel_values,
        };
        const sessionInputName = (
          session.model.sessions?.model as { inputNames?: string[] } | undefined
        )?.inputNames?.[0];
        if (sessionInputName && !(sessionInputName in modelInputs)) {
          modelInputs[sessionInputName] = inputs.pixel_values;
        }

        outputs = (await session.model(modelInputs)) as Record<string, unknown>;
        let detections = decodePoseModelOutputs(
          outputs,
          scaledWidth,
          scaledHeight,
          origWidth,
          origHeight,
        );

        // Stage-2 WebGPU top-down ViTPose refinement: top 2 by default (conditional 3rd
        // player when a group candidate qualifies), prioritizing panoramic shooter + goalie
        // anchors when a Stage-A pair exists.
        if (
          refinementModelId &&
          (session.device === "webgpu" || session.device === "cpu") &&
          detections.length > 0
        ) {
          const maxDetections = selectVitPoseMaxDetections(
            detections,
            rawImage.width,
            rawImage.height,
          );
          const priorityIndices = selectPanoramicVitPosePriorityIndices(
            detections,
            rawImage.width,
            rawImage.height,
          );
          const refined = await refineDetectionsWithVitPose(rawImage, detections, {
            modelId: refinementModelId,
            maxDetections,
            gpuOnly: session.device === "webgpu",
            priorityIndices,
            onProgress,
          });
          detections = refined.detections;
        }

        return evaluatePoseAndFraming(
          detections,
          rawImage.width,
          rawImage.height,
          rgbaData,
          { includePlayerSharpness },
        );
      } finally {
        disposeTensors(inputs);
        disposeTensors(outputs);
      }
    } catch (err) {
      return {
        ...computeDeterministicPoseFallback(rawImage),
        fallbackReason: describeFallback("Pose", err),
      };
    }
  });
}

/** The standalone SigLIP vision graph exports pooled features, not label scores. */
async function encodeSiglipImage(
  session: VisionModelSession,
  image: RawImage,
): Promise<Float32Array> {
  const inputs = await session.processor(image) as { pixel_values: Tensor };
  let outputs: Record<string, Tensor> | undefined;
  try {
    if (inputs.pixel_values?.dims.join(",") !== "1,3,256,256") {
      throw new Error("Expected SigLIP 2 RGB input [1,3,256,256].");
    }
    outputs = await session.model({ pixel_values: inputs.pixel_values }) as Record<string, Tensor>;
    const pooled = outputs.pooler_output;
    if (pooled?.dims.join(",") !== "1,768" ||
        !(pooled.data instanceof Float32Array) || pooled.data.length !== 768) {
      throw new Error("SigLIP 2 vision graph did not return pooler_output [1,768] float32.");
    }
    const norm = Math.hypot(...pooled.data);
    if (!(norm > 0) || !Number.isFinite(norm)) {
      throw new Error("SigLIP 2 returned an invalid image embedding.");
    }
    return Float32Array.from(pooled.data, value => value / norm);
  } finally {
    disposeTensors(inputs);
    disposeTensors(outputs);
  }
}

function paddedPlayerCrop(
  image: RawImage,
  box: BoundingBoxNormalized | null,
  padding: number,
): RawImage | null {
  if (!box || ![box.x1, box.y1, box.x2, box.y2].every(Number.isFinite)) return null;
  const width = box.x2 - box.x1;
  const height = box.y2 - box.y1;
  if (width <= 0 || height <= 0 || box.x1 < 0 || box.y1 < 0 || box.x2 > 1 || box.y2 > 1) {
    return null;
  }
  return cropRawImageNormalized(image, {
    x1: box.x1 - width * padding,
    x2: box.x2 + width * padding,
    y1: box.y1 - height * padding,
    y2: box.y2 + height * padding,
  });
}

export async function runSiglipEmbeddings(
  request: SiglipEmbeddingRequest,
  onProgress?: ModelProgressCallback,
): Promise<SiglipEmbeddingResult> {
  const { imageBlob, poseModelId, siglipModelId, padding } = request;
  // Pose inference has its own serialized operation. Never queue it inside another.
  const layer2 = poseModelId
    ? await runPoseInference(imageBlob, poseModelId, onProgress, true)
    : undefined;
  return serializeInference(async () => {
    const raw = await decodeImageSafely(imageBlob);
    if (!raw || raw.width < 4 || raw.height < 4) {
      throw new Error("Cannot embed an undecodable or empty preview.");
    }
    const layer1 = request.measureFrame
      ? computeLayer1MetricsFromRgba(
          new Uint8ClampedArray(raw.clone().rgba().data), raw.width, raw.height, defaultExifMetadata(),
        )
      : undefined;
    const box = layer2
      ? (layer2.fallbackReason ? null : layer2.primarySubjectBox)
      : request.playerBox;
    const image = raw.rgb();
    const crop = paddedPlayerCrop(image, box, padding);
    const session = await ensureVisionSession("encoder", siglipModelId, onProgress);
    const fullFrameEmbedding = await encodeSiglipImage(session, image);
    const playerEmbedding = crop ? await encodeSiglipImage(session, crop) : undefined;
    return { fullFrameEmbedding, playerEmbedding, layer1, layer2 };
  });
}

export function scoreSiglipContrastAxis(
  scoreByLabel: Map<string, number>,
  posLabels: readonly string[],
  negLabels: string | readonly string[],
): number {
  let maxPos = 0;
  for (const lbl of posLabels) {
    maxPos = Math.max(maxPos, scoreByLabel.get(lbl) ?? 0);
  }
  const negList = typeof negLabels === "string" ? [negLabels] : negLabels;
  let maxNeg = 0;
  for (const lbl of negList) {
    maxNeg = Math.max(maxNeg, scoreByLabel.get(lbl) ?? 0);
  }

  if (maxPos <= 0 && maxNeg <= 0) {
    return 50;
  }

  const relativeContrast = maxPos / Math.max(1e-6, maxPos + maxNeg);
  const absoluteStrength = clamp(Math.sqrt(maxPos), 0, 1);
  return roundScore((0.76 * relativeContrast + 0.24 * absoluteStrength) * 100);
}

export function scoreSkatingBalance(scores: Map<string, number>): SiglipMomentScores["offBalance"] {
  const labels = SIGLIP_BALANCE_LABELS;
  // Missing hazard labels must not be interpreted as evidence of a clean play.
  if (!Object.values(labels).every((label) => {
    const score = scores.get(label);
    return score !== undefined && score > 0 && score <= 1;
  })) return undefined;

  const slips = [labels.slip, labels.airborne, labels.stumble];
  const controlled = [labels.controlled, labels.deliberate, labels.celebration];
  const normalPlay = [...slips, ...controlled];
  return {
    lossOfControl: scoreSiglipContrastAxis(scores, slips, controlled),
    injury: scoreSiglipContrastAxis(scores, [labels.injury, labels.assistance], normalPlay),
    foul: scoreSiglipContrastAxis(scores, [labels.trip, labels.hit], normalPlay),
  };
}

export function scoreSiglipFromScoreMap(
  scoreMap: Map<string, number>,
): SiglipZeroShotScores {
  const siglipMoments: SiglipMomentScores = {
    offBalance: scoreSkatingBalance(scoreMap),
    effortScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.effortPos1, SIGLIP_MOMENT_LABELS.effortPos2],
      [SIGLIP_MOMENT_LABELS.effortNeg1, SIGLIP_MOMENT_LABELS.effortNeg2],
    ),
    goalieSaveScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.goaliePos1, SIGLIP_MOMENT_LABELS.goaliePos2],
      SIGLIP_MOMENT_LABELS.goalieNeg1,
    ),
    netActionScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.netPos1, SIGLIP_MOMENT_LABELS.netPos2],
      SIGLIP_MOMENT_LABELS.netNeg1,
    ),
    reactionScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.reactionPos1, SIGLIP_MOMENT_LABELS.reactionPos2],
      SIGLIP_MOMENT_LABELS.reactionNeg1,
    ),
    panoShotOnGoalScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.panoShotPos1, SIGLIP_MOMENT_LABELS.panoShotPos2],
      [SIGLIP_MOMENT_LABELS.panoShotNeg1, SIGLIP_MOMENT_LABELS.panoShotNeg2],
    ),
    panoActionStoryScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.panoStoryPos1, SIGLIP_MOMENT_LABELS.panoStoryPos2],
      SIGLIP_MOMENT_LABELS.panoStoryNeg1,
    ),
    scoreboardScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.scoreboardPos1, SIGLIP_MOMENT_LABELS.scoreboardPos2],
      [SIGLIP_MOMENT_LABELS.scoreboardNeg1, SIGLIP_MOMENT_LABELS.scoreboardNeg2],
    ),
    penaltyScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_MOMENT_LABELS.penaltyPos1, SIGLIP_MOMENT_LABELS.penaltyPos2],
      [SIGLIP_MOMENT_LABELS.penaltyNeg1, SIGLIP_MOMENT_LABELS.penaltyNeg2],
    ),
  };

  const siglipGroup: SiglipGroupScores = {
    celebrationGroupScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_GROUP_LABELS.celebrationPos1, SIGLIP_GROUP_LABELS.celebrationPos2],
      SIGLIP_GROUP_LABELS.celebrationNeg1,
    ),
    sharedPortraitScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_GROUP_LABELS.portraitPos1, SIGLIP_GROUP_LABELS.portraitPos2],
      SIGLIP_GROUP_LABELS.portraitNeg1,
    ),
    connectionGroupScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_GROUP_LABELS.connectionPos1, SIGLIP_GROUP_LABELS.connectionPos2],
      SIGLIP_GROUP_LABELS.connectionNeg1,
    ),
    duelGroupScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_GROUP_LABELS.duelPos1, SIGLIP_GROUP_LABELS.duelPos2],
      SIGLIP_GROUP_LABELS.duelNeg1,
    ),
  };

  return {
    siglipActionScore: scoreSiglipContrastAxis(
      scoreMap,
      [SIGLIP_CANDIDATE_LABELS.actionPos1, SIGLIP_CANDIDATE_LABELS.actionPos2],
      SIGLIP_CANDIDATE_LABELS.actionNeg,
    ),
    siglipPortraitScore: scoreSiglipContrastAxis(
      scoreMap,
      [
        SIGLIP_CANDIDATE_LABELS.portraitPos1,
        SIGLIP_CANDIDATE_LABELS.portraitPos2,
      ],
      SIGLIP_CANDIDATE_LABELS.portraitNeg,
    ),
    siglipFramingScore: scoreSiglipContrastAxis(
      scoreMap,
      [
        SIGLIP_CANDIDATE_LABELS.framingPos1,
        SIGLIP_CANDIDATE_LABELS.framingPos2,
      ],
      SIGLIP_CANDIDATE_LABELS.framingNeg,
    ),
    siglipMoments,
    siglipGroup,
    siglipPromptVersion: SIGLIP_PROMPT_VERSION,
    siglipFallbackReason: null,
  };
}

export function scoreSiglipEmbeddingRow(
  imageEmbedsData: Float32Array,
  rowIndex: number,
  bank: Pick<CachedSiglipTextBank, "embedDim" | "textEmbeds" | "logitScale" | "logitBias">,
): SiglipZeroShotScores {
  const { embedDim, textEmbeds, logitScale, logitBias } = bank;
  const imgOffset = rowIndex * embedDim;
  const scoreMap = new Map<string, number>();
  for (let j = 0; j < ALL_SIGLIP_LABELS.length; j += 1) {
    const textOffset = j * embedDim;
    let dot = 0;
    for (let k = 0; k < embedDim; k += 1) {
      dot += imageEmbedsData[imgOffset + k]! * textEmbeds[textOffset + k]!;
    }
    const logit = logitScale * dot + logitBias;
    const prob = 1 / (1 + Math.exp(-logit));
    scoreMap.set(ALL_SIGLIP_LABELS[j]!, clamp(prob, 0, 1));
  }
  return scoreSiglipFromScoreMap(scoreMap);
}

export interface SiglipBatchInferenceResult {
  scores: SiglipZeroShotScores[];
  modelExecutions: number;
  batchFallback: boolean;
}

/**
 * Runs Stage 3A SigLIP-2 zero-shot scoring over a batch of images in a single
 * GPU forward pass when dynamic batching and `fastTextBank` are supported.
 * Falls back cleanly to sequential scoring if the runtime rejects `N > 1`.
 */
export async function runSiglipZeroShotBatch(
  imageBlobs: readonly Blob[],
  modelId: string,
  onProgress?: ModelProgressCallback,
): Promise<SiglipBatchInferenceResult> {
  if (imageBlobs.length === 0) {
    return { scores: [], modelExecutions: 0, batchFallback: false };
  }
  if (imageBlobs.length === 1) {
    const single = await runSiglipZeroShot(imageBlobs[0]!, modelId, onProgress);
    return { scores: [single], modelExecutions: 1, batchFallback: false };
  }

  configureTransformersEnv();

  return serializeInference(async () => {
    const decoded: Array<RawImage | null> = [];
    for (const blob of imageBlobs) {
      decoded.push(await decodeImageSafely(blob));
    }

    const validIndices: number[] = [];
    const boundedImages: RawImage[] = [];
    const scores: Array<SiglipZeroShotScores | null> = new Array(imageBlobs.length).fill(null);

    for (let i = 0; i < decoded.length; i += 1) {
      const raw = decoded[i];
      if (!raw) {
        scores[i] = {
          ...computeDeterministicSiglipFallback(null),
          siglipFallbackReason: describeFallback(
            "SigLIP",
            "the preview image could not be decoded",
          ),
        };
      } else {
        const rgbSource = raw.channels === 3 ? raw : raw.clone().rgb();
        validIndices.push(i);
        boundedImages.push(boundRawImageDimensions(rgbSource, 224, 512));
      }
    }

    if (validIndices.length === 0) {
      return {
        scores: scores as SiglipZeroShotScores[],
        modelExecutions: 0,
        batchFallback: false,
      };
    }

    let session: SiglipModelSession;
    try {
      session = await ensureSiglipSession(modelId, onProgress);
    } catch (err) {
      const reason = describeFallback("SigLIP", err);
      for (let k = 0; k < validIndices.length; k += 1) {
        scores[validIndices[k]!] = {
          ...computeDeterministicSiglipFallback(decoded[validIndices[k]!]!),
          siglipFallbackReason: reason,
        };
      }
      return {
        scores: scores as SiglipZeroShotScores[],
        modelExecutions: 0,
        batchFallback: true,
      };
    }

    if (session.fastTextBank) {
      const processorFn = session.classifier.processor as unknown as (
        image: RawImage,
      ) => Promise<Record<string, unknown>>;
      const modelFn = session.classifier.model as unknown as (
        inputs: Record<string, unknown>,
      ) => Promise<Record<string, unknown>>;

      const perImageInputs: Array<Record<string, unknown>> = [];
      let stackedTensor: Tensor | null = null;
      let modelOutputs: Record<string, unknown> | null = null;

      try {
        for (const bounded of boundedImages) {
          perImageInputs.push(await processorFn(bounded));
        }
        const firstPv = perImageInputs[0]?.pixel_values as
          | { dims?: number[]; data?: Float32Array }
          | undefined;
        if (
          firstPv?.data instanceof Float32Array &&
          firstPv.dims &&
          firstPv.dims.length === 4 &&
          firstPv.dims[0] === 1
        ) {
          const batchSize = perImageInputs.length;
          const perImageLen = firstPv.data.length;
          const stackedData = new Float32Array(batchSize * perImageLen);
          let allSameShape = true;
          for (let i = 0; i < batchSize; i += 1) {
            const pv = perImageInputs[i]?.pixel_values as
              | { dims?: number[]; data?: Float32Array }
              | undefined;
            if (!(pv?.data instanceof Float32Array) || pv.data.length !== perImageLen) {
              allSameShape = false;
              break;
            }
            stackedData.set(pv.data, i * perImageLen);
          }

          if (allSameShape) {
            stackedTensor = new Tensor("float32", stackedData, [
              batchSize,
              firstPv.dims[1]!,
              firstPv.dims[2]!,
              firstPv.dims[3]!,
            ]);
            modelOutputs = await modelFn({
              ...session.fastTextBank.singleTextInputs,
              pixel_values: stackedTensor,
            });
            const imageEmbeds = modelOutputs.image_embeds as
              | { dims?: number[]; data?: Float32Array }
              | undefined;
            const { embedDim } = session.fastTextBank;
            if (
              imageEmbeds?.data instanceof Float32Array &&
              imageEmbeds.dims?.[0] === batchSize &&
              imageEmbeds.dims?.[1] === embedDim
            ) {
              for (let i = 0; i < batchSize; i += 1) {
                scores[validIndices[i]!] = scoreSiglipEmbeddingRow(
                  imageEmbeds.data,
                  i,
                  session.fastTextBank,
                );
              }
              return {
                scores: scores as SiglipZeroShotScores[],
                modelExecutions: 1,
                batchFallback: false,
              };
            }
          }
        }
      } catch {
        // Fall through to sequential per-image execution below.
      } finally {
        for (const inp of perImageInputs) disposeTensors(inp);
        disposeTensors(stackedTensor ? { pixel_values: stackedTensor } : null);
        disposeTensors(modelOutputs);
      }
    }

    // Sequential fallback if dynamic batching failed or fastTextBank was unavailable.
    let executions = 0;
    for (let i = 0; i < validIndices.length; i += 1) {
      const idx = validIndices[i]!;
      const bounded = boundedImages[i]!;
      try {
        const scoreMap = new Map<string, number>();
        if (session.fastTextBank) {
          let imageInputs: Record<string, unknown> | null = null;
          let modelOutputs: Record<string, unknown> | null = null;
          try {
            const processorFn = session.classifier.processor as unknown as (
              image: RawImage,
            ) => Promise<Record<string, unknown>>;
            const modelFn = session.classifier.model as unknown as (
              inputs: Record<string, unknown>,
            ) => Promise<Record<string, unknown>>;
            imageInputs = await processorFn(bounded);
            modelOutputs = await modelFn({
              ...session.fastTextBank.singleTextInputs,
              pixel_values: imageInputs.pixel_values,
            });
            executions += 1;
            const imageEmbeds = modelOutputs.image_embeds as
              | { dims?: number[]; data?: Float32Array }
              | undefined;
            if (
              imageEmbeds?.data instanceof Float32Array &&
              imageEmbeds.dims?.[0] === 1 &&
              imageEmbeds.dims?.[1] === session.fastTextBank.embedDim
            ) {
              scores[idx] = scoreSiglipEmbeddingRow(imageEmbeds.data, 0, session.fastTextBank);
              continue;
            }
          } finally {
            disposeTensors(imageInputs);
            disposeTensors(modelOutputs);
          }
        }
        const rawOutput = await session.classifier(bounded, ALL_SIGLIP_LABELS);
        executions += 1;
        type SiglipOutputItem = ZeroShotImageClassificationOutput[number];
        const items: SiglipOutputItem[] = Array.isArray(rawOutput)
          ? Array.isArray(rawOutput[0])
            ? (rawOutput[0] as SiglipOutputItem[])
            : (rawOutput as SiglipOutputItem[])
          : [];
        for (const item of items) {
          if (item && typeof item.label === "string" && Number.isFinite(item.score)) {
            scoreMap.set(item.label, clamp(item.score, 0, 1));
          }
        }
        scores[idx] = scoreSiglipFromScoreMap(scoreMap);
      } catch (err) {
        scores[idx] = {
          ...computeDeterministicSiglipFallback(decoded[idx]!),
          siglipFallbackReason: describeFallback("SigLIP", err),
        };
      }
    }

    return {
      scores: scores as SiglipZeroShotScores[],
      modelExecutions: executions,
      batchFallback: true,
    };
  });
}

/** Runs Stage 3A SigLIP2 zero-shot image aesthetic/action/cage-portrait scoring. */
export async function runSiglipZeroShot(
  imageBlob: Blob,
  modelId: string,
  onProgress?: ModelProgressCallback,
): Promise<SiglipZeroShotScores> {
  configureTransformersEnv();

  return serializeInference(async () => {
    const rawImage = await decodeImageSafely(imageBlob);
    if (!rawImage) {
      return {
        ...computeDeterministicSiglipFallback(null),
        siglipFallbackReason: describeFallback(
          "SigLIP",
          "the preview image could not be decoded",
        ),
      };
    }

    try {
      const session = await ensureSiglipSession(modelId, onProgress);
      const rgbSource = rawImage.channels === 3 ? rawImage : rawImage.clone().rgb();
      const bounded = boundRawImageDimensions(rgbSource, 224, 512);
      const scoreMap = new Map<string, number>();

      if (session.fastTextBank) {
        let imageInputs: Record<string, unknown> | null = null;
        let modelOutputs: Record<string, unknown> | null = null;
        try {
          const processorFn = session.classifier.processor as unknown as (
            image: RawImage,
          ) => Promise<Record<string, unknown>>;
          const modelFn = session.classifier.model as unknown as (
            inputs: Record<string, unknown>,
          ) => Promise<Record<string, unknown>>;
          imageInputs = await processorFn(bounded);
          modelOutputs = await modelFn({
            ...session.fastTextBank.singleTextInputs,
            pixel_values: imageInputs.pixel_values,
          });
          const imageEmbeds = modelOutputs.image_embeds as
            | { dims?: number[]; data?: Float32Array }
            | undefined;
          const { embedDim, textEmbeds, logitScale, logitBias } = session.fastTextBank;
          if (
            imageEmbeds?.data instanceof Float32Array &&
            imageEmbeds.dims?.[0] === 1 &&
            imageEmbeds.dims?.[1] === embedDim
          ) {
            const imgVec = imageEmbeds.data;
            for (let j = 0; j < ALL_SIGLIP_LABELS.length; j += 1) {
              const offset = j * embedDim;
              let dot = 0;
              for (let k = 0; k < embedDim; k += 1) {
                dot += imgVec[k] * textEmbeds[offset + k];
              }
              const logit = logitScale * dot + logitBias;
              const prob = 1 / (1 + Math.exp(-logit));
              scoreMap.set(ALL_SIGLIP_LABELS[j]!, clamp(prob, 0, 1));
            }
          }
        } finally {
          disposeTensors(imageInputs);
          disposeTensors(modelOutputs);
        }
      }

      if (scoreMap.size === 0) {
        const rawOutput = await session.classifier(bounded, ALL_SIGLIP_LABELS);
        type SiglipOutputItem = ZeroShotImageClassificationOutput[number];
        const items: SiglipOutputItem[] = Array.isArray(rawOutput)
          ? Array.isArray(rawOutput[0])
            ? (rawOutput[0] as SiglipOutputItem[])
            : (rawOutput as SiglipOutputItem[])
          : [];

        for (const item of items) {
          if (item && typeof item.label === "string" && Number.isFinite(item.score)) {
            scoreMap.set(item.label, clamp(item.score, 0, 1));
          }
        }
      }

      return scoreSiglipFromScoreMap(scoreMap);
    } catch (err) {
      return {
        ...computeDeterministicSiglipFallback(rawImage),
        siglipFallbackReason: describeFallback("SigLIP", err),
      };
    }
  });
}

/**
 * Places the jersey crop below the full frame on one canvas. One image keeps the prompt
 * short, and some exported vision models accept only one image per prompt.
 */
export function stackRgbImages(top: RawImage, bottom: RawImage, gap = 12): RawImage {
  const width = Math.max(top.width, bottom.width);
  const height = top.height + gap + bottom.height;
  const data = new Uint8ClampedArray(width * height * 3);
  let row = 0;
  for (const image of [top, bottom]) {
    const stride = image.width * 3;
    for (let y = 0; y < image.height; y += 1) {
      data.set(image.data.subarray(y * stride, (y + 1) * stride), (row + y) * width * 3);
    }
    row += image.height + gap;
  }
  return new RawImage(data, width, height, 3);
}

function rgbaToRawImageRgb(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): RawImage {
  const rgb = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i]!;
    rgb[j + 1] = rgba[i + 1]!;
    rgb[j + 2] = rgba[i + 2]!;
  }
  return new RawImage(rgb, width, height, 3);
}

function extractImageToTextString(output: unknown): string {
  if (Array.isArray(output)) {
    const first = output[0] as { generated_text?: unknown } | undefined;
    return typeof first?.generated_text === "string" ? first.generated_text : "";
  }
  if (output && typeof output === "object" && "generated_text" in output) {
    const text = (output as { generated_text?: unknown }).generated_text;
    return typeof text === "string" ? text : "";
  }
  return "";
}

/**
 * Runs the lightweight Stage 3B-1 jersey OCR front-end (e.g. `onnx-community/Florence-2-base-ft`)
 * on primary-player crops so `Qwen3-VL-2B` only handles ambiguous frames.
 */
export async function runJerseyOcrInference(
  imageBlob: Blob,
  jerseyCropBox: BoundingBoxNormalized | null,
  gameJersey: GameJersey | null,
  config: PipelineConfig,
  rosterHint: RosterPlayer[],
  onProgress?: ModelProgressCallback,
  primaryKeypoints?: Keypoint2D[] | null,
  primarySubjectBox?: BoundingBoxNormalized | null,
): Promise<JerseyOcrInferenceResult> {
  configureTransformersEnv();

  const modelId = config.jerseyOcrModelId?.trim() || DEFAULT_JERSEY_OCR_MODEL_ID;

  return serializeInference(async () => {
    const rawImage = await decodeImageSafely(imageBlob);
    if (!rawImage) {
      return interpretJerseyOcrReads({
        reads: [],
        roster: rosterHint,
        targetTeamName: config.targetTeamName,
        gameJersey,
        modelId,
        primarySubjectBox,
      });
    }

    const rgbFull = rawImage.rgb();
    const rawCrop = jerseyCropBox
      ? cropRawImageNormalized(rgbFull, jerseyCropBox)
      : null;

    const isOpponentTorso = Boolean(
      rawCrop &&
        isSnoKingTargetTeam(config.targetTeamName) &&
        detectOpponentTorsoFromRgb(
          new Uint8ClampedArray(rawCrop.data),
          rawCrop.width,
          rawCrop.height,
        ),
    );
    if (isOpponentTorso || (gameJersey?.mainPlayer && gameJersey.mainPlayer !== gameJersey.team)) {
      return interpretJerseyOcrReads({
        reads: [],
        roster: rosterHint,
        targetTeamName: config.targetTeamName,
        gameJersey,
        isOpponentTorso,
        modelId,
        primarySubjectBox,
      });
    }

    const session = await ensureJerseyOcrSession(modelId, onProgress);

    if (session.kind === "florence2") {
      const playerCropBox = computePrimaryPlayerOcrCropBox(
        primarySubjectBox,
        jerseyCropBox,
      );
      if (!playerCropBox) {
        return interpretJerseyOcrReads({
          reads: [],
          roster: rosterHint,
          targetTeamName: config.targetTeamName,
          gameJersey,
          isOpponentTorso,
          modelId,
          primarySubjectBox,
        });
      }

      const cropImg = cropRawImageNormalized(rgbFull, playerCropBox);
      if (!cropImg) {
        return interpretJerseyOcrReads({
          reads: [],
          roster: rosterHint,
          targetTeamName: config.targetTeamName,
          gameJersey,
          isOpponentTorso,
          modelId,
          primarySubjectBox,
        });
      }
      const task = "<OCR_WITH_REGION>";
      const flProc = session.processor as Processor & {
        construct_prompts: (t: string) => string[];
        post_process_generation: (
          text: string,
          t: string,
          size: [number, number],
        ) => Record<string, { labels?: string[]; quad_boxes?: number[][] }>;
      };
      const prompts = flProc.construct_prompts(task);
      let textInputs: Record<string, unknown> | null = null;
      let visionInputs: Record<string, unknown> | null = null;
      let generatedIds: unknown = null;
      let generatedText: string;
      try {
        textInputs = session.tokenizer(prompts) as unknown as Record<string, unknown>;
        visionInputs = (await session.processor(cropImg)) as Record<string, unknown>;
        generatedIds = await session.model.generate({
          ...textInputs,
          ...visionInputs,
          max_new_tokens: 64,
        });
        generatedText =
          session.tokenizer.batch_decode(generatedIds as Tensor, {
            skip_special_tokens: false,
          })[0] ?? "";
      } finally {
        disposeTensors(textInputs);
        disposeTensors(visionInputs);
        disposeTensors(generatedIds);
      }
      const parsed = flProc.post_process_generation(
        generatedText,
        task,
        cropImg.size as [number, number],
      );
      const ocrRegion = parsed[task] ?? {};
      const reads = mapFlorenceOcrRegionsToReads(
        ocrRegion.labels ?? [],
        ocrRegion.quad_boxes ?? [],
        cropImg.width,
        cropImg.height,
      );

      const decision = interpretJerseyOcrReads({
        reads,
        roster: rosterHint,
        targetTeamName: config.targetTeamName,
        gameJersey,
        isOpponentTorso,
        modelId,
        primarySubjectBox,
      });
      if (decision.resolved) {
        recordConfirmedActiveGoalie(decision.semantic, config, rosterHint);
      }
      return { ...decision, inferenceRan: true };
    }

    const plans = planJerseyOcrRois(
      primaryKeypoints,
      primarySubjectBox,
      jerseyCropBox,
      rawImage.width,
      rawImage.height,
    );
    if (plans.length === 0) {
      return interpretJerseyOcrReads({
        reads: [],
        roster: rosterHint,
        targetTeamName: config.targetTeamName,
        gameJersey,
        modelId,
        primarySubjectBox,
      });
    }

    const rgbaFull =
      rawImage.channels === 4
        ? rawImage.data instanceof Uint8ClampedArray
          ? rawImage.data
          : new Uint8ClampedArray(rawImage.data)
        : new Uint8ClampedArray(rawImage.clone().rgba().data);

    const reads: JerseyOcrRawRead[] = [];

    for (const plan of plans) {
      const warpedRgba = warpRectifiedCropRgba(
        rgbaFull,
        rawImage.width,
        rawImage.height,
        plan.roi,
        plan.outWidth,
        plan.outHeight,
      );
      const cropImage = rgbaToRawImageRgb(warpedRgba, plan.outWidth, plan.outHeight);
      const rawOut = await session.recognizer(cropImage, {
        max_new_tokens: plan.kind === "nameplate" ? 16 : 8,
      });
      const text = extractImageToTextString(rawOut).trim();
      reads.push({
        kind: plan.kind,
        text,
        roiConfidence: plan.roi.confidence,
        box: plan.roi.box,
      });

      // Early exit after `back_number` when it alone yields an unambiguous roster match.
      if (plan.kind === "back_number" && text.length > 0) {
        const earlyDecision = interpretJerseyOcrReads({
          reads,
          roster: rosterHint,
          targetTeamName: config.targetTeamName,
          gameJersey,
          isOpponentTorso,
          modelId,
          primarySubjectBox,
        });
        if (earlyDecision.resolved) {
          recordConfirmedActiveGoalie(earlyDecision.semantic, config, rosterHint);
          return { ...earlyDecision, inferenceRan: true };
        }
      }
    }

    const decision = interpretJerseyOcrReads({
      reads,
      roster: rosterHint,
      targetTeamName: config.targetTeamName,
      gameJersey,
      isOpponentTorso,
      modelId,
      primarySubjectBox,
    });
    if (decision.resolved) {
      recordConfirmedActiveGoalie(decision.semantic, config, rosterHint);
    }
    return { ...decision, inferenceRan: true };
  });
}

/**
 * Runs Stage 3B in-browser WebGPU Generative VLM (`Qwen3-VL-2B-Instruct-ONNX`)
 * for jersey/helmet/sleeve number reading & hockey action semantics.
 */
export async function runVlmInference(
  imageBlob: Blob,
  jerseyCropBox: BoundingBoxNormalized | null,
  gameJersey: GameJersey | null,
  config: PipelineConfig,
  rosterHint: RosterPlayer[],
  onProgress?: ModelProgressCallback,
  primaryKeypoints?: Keypoint2D[] | null,
  primarySubjectBox?: BoundingBoxNormalized | null,
): Promise<
  Omit<
    Layer3SemanticAnalysis,
    "siglipActionScore" | "siglipPortraitScore" | "siglipFramingScore"
  >
> {
  configureTransformersEnv();

  // Qwen3-VL-2B-Instruct with high-res helmet/sleeve/chest crop
  return serializeInference(async () => {
    const rawImage = await decodeImageSafely(imageBlob);
    if (!rawImage) {
      return {
        vlmAnalyzed: false,
        detectedPlayers: [],
        actions: ["unknown"],
        caption: "",
        vlmCoolnessScore: null,
        vlmFaceEyesVisible: null,
        needsJerseyReview: true,
        modelUsed: null,
      };
    }

    const rgbFull = rawImage.rgb();
    const rawCrop = jerseyCropBox
      ? cropRawImageNormalized(rgbFull, jerseyCropBox)
      : null;

    // Bound full image for fast prefill, while keeping jersey/helmet/sleeve crop sharp
    const fullForVlm = boundRawImageDimensions(rgbFull, 280, 616);
    let cropForVlm = rawCrop
      ? boundRawImageDimensions(rawCrop, 336, 560)
      : null;

    // When COCO-17 keypoints show a leaning/tilted skater, append upright-rectified
    // jersey/nameplate/sleeve tiles below the player crop so rotated digits & nameplates read cleanly.
    if (cropForVlm && primaryKeypoints && primaryKeypoints.length > 0) {
      const rgbaFull =
        rawImage.channels === 4
          ? rawImage.data instanceof Uint8ClampedArray
            ? rawImage.data
            : new Uint8ClampedArray(rawImage.data)
          : new Uint8ClampedArray(rawImage.clone().rgba().data);
      const strip = buildRectifiedJerseyDetailStripRgba(
        rgbaFull,
        rawImage.width,
        rawImage.height,
        primaryKeypoints,
        primarySubjectBox ?? jerseyCropBox,
        cropForVlm.width,
      );
      if (strip) {
        const stripRgbData = new Uint8ClampedArray(strip.width * strip.height * 3);
        for (let i = 0, j = 0; i < strip.rgba.length; i += 4, j += 3) {
          stripRgbData[j] = strip.rgba[i]!;
          stripRgbData[j + 1] = strip.rgba[i + 1]!;
          stripRgbData[j + 2] = strip.rgba[i + 2]!;
        }
        const stripImage = new RawImage(stripRgbData, strip.width, strip.height, 3);
        cropForVlm = stackRgbImages(cropForVlm, stripImage, 8);
      }
    }

    const modelId = config.vlmModelId || "onnx-community/Qwen3-VL-2B-Instruct-ONNX";

    const session = await ensureVlmSession(modelId, onProgress);
    const prompt = buildHockeyVlmPrompt(
      config,
      rosterHint,
      cropForVlm !== null,
      true,
      gameJersey?.team,
    );

    const vlmImage = cropForVlm ? stackRgbImages(fullForVlm, cropForVlm) : fullForVlm;
    const userContent = [{ type: "image" }, { type: "text", text: prompt }];

    const chatPrompt = session.processor.apply_chat_template(
      [
        {
          role: "user",
          // Cast satisfies tokenizer Message content union while the Qwen template reads {type: 'image'|'text'}
          content: userContent as unknown as string,
        },
      ],
      {
        tokenize: false,
        add_generation_prompt: true,
      },
    ) as string;

    let inputs: Record<string, unknown> | null = null;
    let generatedIds: unknown = null;

    try {
      inputs = await (
        session.processor as unknown as (
          text: string,
          image: RawImage,
        ) => Promise<Record<string, unknown>>
      )(chatPrompt, vlmImage);

      generatedIds = await (
        session.model as unknown as {
          generate: (args: Record<string, unknown>) => Promise<{
            slice: (
              batchSlice: number[] | null,
              seqSlice: number[],
            ) => unknown;
            dims: number[];
          }>;
        }
      ).generate({
        ...inputs,
        max_new_tokens: 256,
        do_sample: false,
      });

      const inputIdsTensor = inputs.input_ids as { dims: number[] };
      const promptLen = inputIdsTensor?.dims?.[1] ?? 0;
      const genTensor = generatedIds as {
        dims: number[];
        slice: (
          b: number[] | null,
          s: [number, number],
        ) => Parameters<Processor["batch_decode"]>[0];
      };
      const totalSeqLen = genTensor.dims?.[1] ?? promptLen;
      const newTokens =
        totalSeqLen > promptLen
          ? genTensor.slice(null, [promptLen, totalSeqLen])
          : (generatedIds as Parameters<Processor["batch_decode"]>[0]);

      const decoded = session.processor.batch_decode(newTokens, {
        skip_special_tokens: true,
        clean_up_tokenization_spaces: false,
      });

      const responseText = Array.isArray(decoded) ? decoded[0] ?? "" : String(decoded);
      const parsedWithMeta = parseVlmJsonWithMeta(
        responseText,
        modelId,
        config.targetTeamName,
      );
      let payload = parsedWithMeta.payload;

      // Deterministic pixel check on the primary player's torso crop prevents the 2B VLM
      // from mislabeling contrasting opponent jerseys (red/orange/gold/purple/teal) as Sno-King.
      // Run BEFORE goalie/skater identity heuristics so opponent goalies are never attributed to Sno-King.
      if (
        rawCrop &&
        isSnoKingTargetTeam(config.targetTeamName) &&
        detectOpponentTorsoFromRgb(
          new Uint8ClampedArray(rawCrop.data),
          rawCrop.width,
          rawCrop.height,
        )
      ) {
        let reclassified = false;
        const correctedPlayers = payload.detectedPlayers.map((player) => {
          if (player.isPrimary && isSnoKingTargetTeam(player.team)) {
            reclassified = true;
            return { ...player, team: "Opponent" };
          }
          return player;
        });
        if (reclassified) {
          payload = {
            ...payload,
            detectedPlayers: correctedPlayers,
            needsJerseyReview: true,
          };
        }
      }

      // The operator knows what the team wears, so the measured jersey overrules the model.
      // Other players are corrected when the result is read, so the setting can still change.
      if (gameJersey?.mainPlayer) {
        payload = {
          ...payload,
          detectedPlayers: payload.detectedPlayers.flatMap((player) =>
            player.isPrimary
              ? applyTeamJersey(
                  [player],
                  gameJersey.team,
                  gameJersey.mainPlayer,
                  config.targetTeamName,
                )
              : [player],
          ),
        };
      }

      const enriched = applyHockeyIdentityHeuristics(
        payload,
        config,
        rosterHint,
        {
          primaryIsGoalie: parsedWithMeta.primaryIsGoalie,
          knownActiveGoalieNumber: getKnownActiveGoalie(config),
        },
      );
      recordConfirmedActiveGoalie(enriched, config, rosterHint);
      return enriched;
    } finally {
      disposeTensors(inputs);
      disposeTensors(generatedIds);
    }
  });
}
