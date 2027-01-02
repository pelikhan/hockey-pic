import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  evaluatePlatformEnvironment,
  probeWebGpuCapabilities,
  runPlatformPreflight,
  type PlatformCheckId,
  type PlatformGateReport,
  type PlatformScope,
} from "../src/lib/platformGate";
import { PlatformGateModal } from "../src/components/PlatformGateModal";
import { issueDiagnostics } from "../src/components/ReportIssue";
import { PipelineActions, PipelineHeader, type PipelineHeaderProps } from "../src/components/PipelineHeader";
import { FunnelTelemetry, type FunnelTelemetryProps } from "../src/components/FunnelTelemetry";
import { DROPPED_EXPLANATIONS, FUNNEL_EXPLANATIONS, FUNNEL_STEPS } from "../src/components/filterFunnel";
import { PhotoGrid } from "../src/components/PhotoGrid";
import { SaveStatus } from "../src/components/SaveStatus";
import { WeightControls } from "../src/components/WeightControls";
import { filterAndSortPhotos, DEFAULT_GALLERY_VIEW } from "../src/components/photoPresentation";
import {
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  SNOKING_ORGANIZATION,
  type PhotoRecord,
  type PipelineProgress,
} from "../src/types";
import { createInitialProgress } from "../src/pipeline/pipelineController";

const MAC_UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)";

function adapter(overrides: Record<string, unknown> = {}): GPUAdapterLike {
  return {
    features: new Set(["shader-f16"]),
    limits: { maxBufferSize: 4 * 1024 ** 3 },
    info: { vendor: "apple", architecture: "metal-3" },
    ...overrides,
  } as GPUAdapterLike;
}

function gpuReturning(value: GPUAdapterLike | null): GPULike {
  return { requestAdapter: vi.fn(async () => value) };
}

function chromeScope(overrides: Partial<PlatformScope> = {}): PlatformScope {
  class FileHandle {
    createWritable() {}
  }
  return {
    navigator: {
      userAgent: `${MAC_UA} Chrome/140.0.0.0 Safari/537.36`,
      userAgentData: {
        brands: [
          { brand: "Not=A?Brand", version: "24" },
          { brand: "Chromium", version: "140" },
          { brand: "Google Chrome", version: "140" },
        ],
      },
      gpu: gpuReturning(adapter()),
    },
    isSecureContext: true,
    showDirectoryPicker: () => {},
    FileSystemDirectoryHandle: class {},
    FileSystemFileHandle: FileHandle,
    Worker: class {},
    OffscreenCanvas: class {},
    indexedDB: {},
    ...overrides,
  };
}

function withNavigator(patch: NonNullable<PlatformScope["navigator"]>): PlatformScope {
  const base = chromeScope();
  return { ...base, navigator: { ...base.navigator, ...patch } };
}

const check = (report: PlatformGateReport, id: PlatformCheckId) =>
  report.checks.find((c) => c.id === id)!;

describe("platform gate", () => {
  it("passes on Chrome with file access and a hardware adapter", async () => {
    const scope = chromeScope();
    const report = await runPlatformPreflight(scope);

    expect(report).toMatchObject({
      allRequiredPassed: true,
      canReadWriteFilesystem: true,
      canRunWebGpu: true,
      isChrome: true,
      webgpu: {
        fp16Supported: true,
        adapterDescription: "apple metal-3",
        maxBufferSizeMb: 4096,
      },
    });
    expect(report.checks.every((c) => c.status === "pass" && c.remediation === null)).toBe(true);
    expect(scope.navigator!.gpu!.requestAdapter).toHaveBeenCalledWith({
      powerPreference: "high-performance",
    });
  });

  it("fails closed until the GPU has been probed", () => {
    expect(evaluatePlatformEnvironment(chromeScope()).allRequiredPassed).toBe(false);
  });

  it("blocks Safari and says to open Chrome", async () => {
    const report = await runPlatformPreflight(
      chromeScope({
        navigator: {
          userAgent: `${MAC_UA.replace("537.36", "605.1.15")} Version/18.0 Safari/605.1.15`,
        },
        showDirectoryPicker: undefined,
      }),
    );
    expect(report).toMatchObject({
      isChrome: false,
      canReadWriteFilesystem: false,
      allRequiredPassed: false,
    });
    expect(check(report, "chrome").remediation).toContain("Google Chrome or Microsoft Edge 124+");
    expect(check(report, "filesystem").detail).toContain("showDirectoryPicker");
  });

  it("does not require macOS", async () => {
    const report = await runPlatformPreflight(
      withNavigator({ userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/140.0.0.0 Safari/537.36", userAgentData: undefined }),
    );
    expect(report.allRequiredPassed).toBe(true);
  });

  const chromiumBrowser = (brand: string, gpu?: GPULike) =>
    withNavigator({
      userAgentData: {
        brands: [
          { brand, version: "140" },
          { brand: "Chromium", version: "140" },
        ],
      },
      ...(gpu ? { gpu } : {}),
    });

  it("fully supports Microsoft Edge", async () => {
    const report = await runPlatformPreflight(chromiumBrowser("Microsoft Edge"));
    expect(report).toMatchObject({ isEdge: true, isChrome: false, allRequiredPassed: true });
    expect(check(report, "chrome")).toMatchObject({ status: "pass", remediation: null });

    const noGpu = await runPlatformPreflight(chromiumBrowser("Microsoft Edge", gpuReturning(null)));
    expect(check(noGpu, "webgpu").copyValue).toBe("edge://settings/system");
  });

  it("allows other Chromium browsers with a warning", async () => {
    const report = await runPlatformPreflight(chromiumBrowser("Opera"));
    expect(check(report, "chrome").status).toBe("warn");
    expect(check(report, "chrome").detail).toContain("Opera");
    expect(report.allRequiredPassed).toBe(true);
  });

  it("requires a WebGPU API and an adapter", async () => {
    for (const gpu of [undefined, gpuReturning(null)]) {
      const report = await runPlatformPreflight(withNavigator({ gpu }));
      expect(report.canRunWebGpu).toBe(false);
      expect(report.allRequiredPassed).toBe(false);
      expect(check(report, "webgpu").copyValue).toContain("chrome://");
    }
  });

  it("rejects software adapters and adapter errors", async () => {
    const probe = (gpu: GPULike) => probeWebGpuCapabilities(withNavigator({ gpu }));
    const software = await probe(
      gpuReturning(adapter({ info: { vendor: "google", architecture: "swiftshader" } })),
    );
    expect(software.webgpuAvailable).toBe(false);

    const crashed = await probe({
      requestAdapter: () => Promise.reject(new Error("GPU process crashed")),
    });
    expect(crashed.webgpuAvailable).toBe(false);
    expect(crashed.adapterDescription).toContain("GPU process crashed");
  });

  it("warns, but does not block, when fp16 is missing", async () => {
    const report = await runPlatformPreflight(
      withNavigator({ gpu: gpuReturning(adapter({ features: new Set() })) }),
    );
    expect(check(report, "webgpu-fp16").status).toBe("warn");
    expect(report.allRequiredPassed).toBe(true);
  });

  it("blocks insecure contexts even when the file APIs are present", async () => {
    const report = await runPlatformPreflight(chromeScope({ isSecureContext: false }));
    expect(report.canReadWriteFilesystem).toBe(false);
    expect(report.allRequiredPassed).toBe(false);
    expect(check(report, "secure-context").remediation).toContain("https://");
  });

  it("blocks browsers that can read but not write files", async () => {
    const report = await runPlatformPreflight(
      chromeScope({ FileSystemFileHandle: class {} }),
    );
    expect(report.canReadWriteFilesystem).toBe(false);
    expect(report.allRequiredPassed).toBe(false);
  });
});

describe("Funnel telemetry", () => {
  const render = (
    progress: Partial<PipelineProgress>,
    state: Partial<Pick<FunnelTelemetryProps, "actions" | "captureResumeQueued" | "captureResumeBlocked" | "forecast" | "gameCount" | "photos">> = {},
  ) => renderToStaticMarkup(createElement(FunnelTelemetry, {
    progress: { ...createInitialProgress(48), layer1Completed: 12, ...progress },
    platformReport: null,
    onPauseCapture: vi.fn(), onResumeCapture: vi.fn(),
    captureResumeQueued: false, captureResumeBlocked: null,
    targetCount: 8, forecast: null, photos: [], recentPhotos: [],
    loadImage: vi.fn(), onOpenRecent: vi.fn(),
    filter: "all", onFilterChange: vi.fn(), timeRange: null, onTimeRangeChange: vi.fn(),
    ...state,
  }));

  it("keeps actions in the phase summary when details are collapsed", () => {
    const markup = render({ phase: "complete" }, {
      actions: createElement("button", null, "Run"),
      photos: [{ layer1: {} } as PhotoRecord],
    });
    const summary = markup.split('<ol id=')[0];
    expect(summary).toMatch(/class="funnel__summary"[\s\S]*?Complete<\/p>[\s\S]*?<button>Run<\/button>/);
    expect(markup).toMatch(/class="funnel__stages" role="list" hidden=""/);
  });

  it("shows one visible model download percentage and exposes it on the progress bar", () => {
    const markup = render({ activeModelLabel: "Loading sample-model", modelDownloadPercent: 90 });
    expect(markup).toContain('id="funnel-model">Loading sample-model</span>');
    expect(markup).toContain('aria-labelledby="funnel-model"');
    expect(markup).toContain('aria-valuetext="90%"');
    expect(markup.match(/>90%<\/span>/g)).toHaveLength(1);
  });

  it("shows independent accessible progress for concurrent model files", () => {
    const markup = render({
      modelDownloadPercent: 70,
      activeModelLabel: "Loading model",
      modelDownloads: [
        { modelId: "model/a", file: "onnx/model.onnx", percent: 42 },
        { modelId: "model/a", file: "tokenizer.json", percent: null },
        { modelId: "model/b", file: "onnx/model.onnx", percent: 81 },
      ],
    });

    expect(markup).toContain('aria-label="model/a: onnx/model.onnx" aria-valuemin="0" aria-valuemax="100" aria-valuenow="42"');
    expect(markup).toContain('aria-label="model/b: onnx/model.onnx" aria-valuemin="0" aria-valuemax="100" aria-valuenow="81"');
    expect(markup).toContain('aria-label="model/a: tokenizer.json" aria-valuemin="0" aria-valuemax="100"');
    expect(markup).toContain(">Starting</span>");
    expect(markup).not.toContain('aria-valuenow="70"');
  });

  it("shows jersey reading as a separate phase without marking Action active", () => {
    const markup = render({
      phase: "burst_identity",
      jerseyReader: { status: "running", done: 2, total: 5 },
      layer3Total: 10,
      layer3Completed: 3,
    });
    expect(markup.indexOf("Player Sharp")).toBeLessThan(markup.indexOf("Jersey reader"));
    expect(markup.indexOf("Jersey reader")).toBeLessThan(markup.indexOf(">Action</span>"));
    expect(markup).toContain('aria-labelledby="funnel-jersey-reader" aria-valuemin="0" aria-valuemax="100" aria-valuenow="40" aria-valuetext="2 of 5 photos checked"');
    expect(markup).toMatch(/data-state="current" aria-current="step"[\s\S]*?Jersey reader/);
    expect(markup).toMatch(/data-state="upcoming"[\s\S]*?id="funnel-action"/);

    const paused = render({ phase: "paused", jerseyReader: { status: "running", done: 2, total: 5 } });
    expect(paused).toContain("Paused: </span>Jersey reader");
    const skipped = render({ phase: "layer3_siglip", jerseyReader: { status: "skipped", done: 0, total: null } });
    expect(skipped).toContain(">Skipped</span>");
    const failed = render({ phase: "layer3_siglip", jerseyReader: { status: "failed", done: 2, total: 5 } });
    expect(failed).toContain("2 of 5 photos checked · Stopped early");
    const jerseyStage = failed.split("</li>").find((stage) => stage.includes('id="funnel-jersey-reader"'));
    expect(jerseyStage).toContain('data-state="failed"');
    expect(jerseyStage).toContain('aria-haspopup="dialog">View error details</button>');
    expect(failed.split('<ol id=')[0]).not.toContain("View error details");
    expect(skipped).not.toContain("View error details");
    expect(markup).not.toContain("View error details");
  });

  it("shows a reporting action on the actual failed phase, including when details would normally collapse", () => {
    const phases = [
      ["scanning", "captured"],
      ["layer2_pose", "pose"],
      ["layer2_player_sharp", "player_sharp"],
      ["burst_identity", "jersey-reader"],
      ["layer3_siglip", "action"],
      ["grouping_bursts", "distinct"],
      ["layer4_ranking", "selected"],
    ] as const;
    for (const [failedPhase, id] of phases) {
      const markup = render({ phase: "error", failedPhase }, { photos: [{ layer1: {} } as PhotoRecord] });
      const stage = markup.split("</li>").find((item) => item.includes(`id="funnel-${id}"`));
      expect(stage, failedPhase).toContain('data-state="failed"');
      expect(stage, failedPhase).toContain(">View error details</button>");
      expect(markup.match(/>View error details<\/button>/g), failedPhase).toHaveLength(1);
      expect(markup).not.toMatch(/class="funnel__stages" role="list" hidden=""/);
    }
    const panoramic = render({ phase: "error", failedPhase: "layer3_siglip", semanticPass: "panoramic_verify" });
    expect(panoramic.split("</li>").find((item) => item.includes('id="funnel-distinct"')))
      .toContain(">View error details</button>");
    expect(render({ phase: "error" })).not.toContain(">View error details</button>");
  });

  it("offers a separate Resume capture button only when capture was paused with unread photos", () => {
    for (const phase of ["layer2_pose", "complete", "idle"] as const) {
      const paused = render({ phase, capturePaused: true });
      expect(paused).toContain("Paused · 36 left");
      expect(paused).toMatch(/<button type="button" class="text-button" title="[^"]+">Resume capture<\/button>/);
    }
    expect(render({ phase: "scanning" })).not.toContain(">Resume capture<");
    expect(render({ phase: "complete", capturePaused: true, layer1Completed: 48 }))
      .not.toContain(">Resume capture<");
  });

  it("prevents duplicate requests while resume is queued and blocks resume while saving", () => {
    const paused = { phase: "complete", capturePaused: true } as const;
    expect(render(paused, { captureResumeQueued: true }))
      .toMatch(/<button[^>]*disabled=""[^>]*>Capture resume queued<\/button>/);
    expect(render(paused, { captureResumeBlocked: "Wait for saving to finish." }))
      .toMatch(/<button[^>]*disabled="" title="Wait for saving to finish\.">Resume capture<\/button>/);
  });

  it("does not show a manual capture limit", () => {
    const markup = render({ phase: "idle" });
    expect(markup).not.toContain("Process up to");
    expect(markup).not.toContain('type="number"');
    expect(markup).toContain('class="funnel__stages" role="list">');
  });

  it("shows the hockey detector phase after Player Sharp only when detectors are configured", () => {
    const hockeyDetect = { modelCount: 2, modelIndex: 0, modelId: null, completed: 0, total: 0, finished: false };
    expect(render({ phase: "layer2_pose" })).not.toContain("funnel-hockey-detect");

    const waiting = render({ phase: "layer2_pose", hockeyDetect });
    expect(waiting).toMatch(/id="funnel-player_sharp"[\s\S]*data-testid="funnel-hockey-detect"[\s\S]*id="funnel-action"/);
    expect(waiting).toMatch(/data-state="upcoming" data-testid="funnel-hockey-detect"/);

    const running = render({
      phase: "hockey_detect",
      layer2Total: 10,
      layer2Completed: 10,
      playerSharpTotal: 10,
      playerSharpCompleted: 10,
      playerSharpSurvivors: 8,
      hockeyDetect: { ...hockeyDetect, modelIndex: 2, modelId: "hockey-vision-player", completed: 3, total: 8 },
    });
    expect(running).toMatch(/data-state="current" data-testid="funnel-hockey-detect" aria-current="step"/);
    expect(running).toContain("Detector 2 of 2 · 3 of 8 checked");
    expect(running).toContain('aria-valuetext="3 of 8 photos checked"');
    expect(running).toMatch(/<li class="funnel__stage" data-state="upcoming"[^>]*>[\s\S]*?id="funnel-action"/);

    const photo = {
      layer2: { primarySubjectBox: { x1: 0.4, y1: 0.2, x2: 0.6, y2: 0.9 } },
      hockeyDetections: {
        version: 1,
        models: [{
          detectorId: "hockey-vision-puck",
          detections: [{ label: "puck", score: 0.9, box: { x1: 0.5, y1: 0.8, x2: 0.51, y2: 0.81 } }],
        }],
      },
    } as unknown as PhotoRecord;
    const done = render({ phase: "complete", hockeyDetect: { ...hockeyDetect, finished: true } }, { photos: [photo] });
    expect(done).toMatch(/data-state="done" data-testid="funnel-hockey-detect"/);
    expect(done).toContain("puck near player in 1 · goalie in 0");
  });

  it("shows capture scope and estimate in one note without repeating the single-game scope", () => {
    const seconds = { previews: 120, pose: 0, playerSharp: 0, action: 0 };
    const forecast = { totalSeconds: 120, seconds, stageLeftSeconds: seconds, isRough: false };
    expect(render({ phase: "idle" }, { gameCount: 4, forecast })).toContain(">4 games · 2 min</span>");
    const singleGame = render({ phase: "idle" }, { forecast });
    expect(singleGame).toContain(">2 min</span>");
    expect(singleGame).not.toContain("in this game");
    const short = { ...seconds, previews: 30 };
    expect(render({ phase: "idle" }, { gameCount: 4, forecast: { ...forecast, seconds: short, stageLeftSeconds: short } }))
      .toContain(">4 games · &lt;1 min</span>");
    expect(render({ phase: "scanning" }, { gameCount: 4, forecast })).toContain("2 min left");
  });

  it("collapses the pipeline cards and photo details together after a completed run", () => {
    const photos = [{ layer1: { exposureScore: 80 }, exif: {} } as PhotoRecord];
    const complete = render({ phase: "complete" }, { photos });
    expect(complete).toMatch(/aria-expanded="false" aria-controls="(\S+)-stages \1-details"/);
    expect(complete).toContain('class="icon-button" aria-label="Show details"');
    expect(complete).toContain('class="funnel__stages" role="list" hidden="" inert=""');
    expect(complete).toContain('class="funnel__details" hidden="" inert=""');

    const running = render({ phase: "layer2_pose" }, { photos });
    expect(running).toContain('aria-expanded="true"');
    expect(running).toContain('class="icon-button" aria-label="Hide details"');
    expect(running).toContain('class="funnel__stages" role="list">');
    expect(running).toContain('class="funnel__details">');
  });

  it("renders a detailed tooltip for every pipeline phase and explains why photos are not finalists", () => {
    const markup = render({
      phase: "complete",
      totalDiscovered: 100,
      layer1Completed: 100,
      layer2Total: 100,
      layer2Completed: 100,
      poseSurvivors: 90,
      playerSharpTotal: 90,
      playerSharpCompleted: 90,
      playerSharpSurvivors: 80,
      layer3Total: 30,
      layer3Completed: 30,
      layer3Survivors: 30,
      layer3Dropped: 50,
      distinctTotal: 30,
      distinctCompleted: 30,
      distinctSurvivors: 20,
      distinctDuplicates: 10,
      selectedCount: 8,
    });
    for (const stepId of FUNNEL_STEPS) {
      expect(markup).toContain(`aria-describedby="funnel-${stepId}-tip"`);
      expect(markup).toContain(`id="funnel-${stepId}-tip" role="tooltip"`);
      expect(markup).toContain(FUNNEL_EXPLANATIONS[stepId].replaceAll("&", "&amp;"));
    }
    expect(markup).toContain("50 not finalists");
    expect(markup).toContain(DROPPED_EXPLANATIONS.action);
    expect(markup).toContain(DROPPED_EXPLANATIONS.distinct);
    expect(markup).toContain(DROPPED_EXPLANATIONS.player_sharp);

    // Also verifies dropped explanation tooltip renders while the stage is still running.
    const inFlight = render({
      phase: "layer3_siglip",
      totalDiscovered: 100,
      layer1Completed: 100,
      layer2Total: 100,
      layer2Completed: 100,
      poseSurvivors: 90,
      playerSharpTotal: 90,
      playerSharpCompleted: 90,
      playerSharpSurvivors: 80,
      layer3Total: 30,
      layer3Completed: 10,
      layer3Survivors: 10,
      layer3Dropped: 50,
    });
    expect(inFlight).toContain("50 not finalists");
    expect(inFlight).toContain(DROPPED_EXPLANATIONS.action);
  });

  it("explains gallery filter tabs, dropped-filter pills, and portfolio quotas", () => {
    const gridMarkup = renderToStaticMarkup(
      createElement(PhotoGrid, {
        photos: [],
        view: { ...DEFAULT_GALLERY_VIEW, filter: "dropped:action" },
        onViewChange: vi.fn(),
        targetCount: 100,
        loadImage: vi.fn(),
        onOpenPhoto: vi.fn(),
        onEdit: vi.fn(),
        history: { undoLabel: null, redoLabel: null, onUndo: vi.fn(), onRedo: vi.fn() },
        hasRanking: true,
      }),
    );
    expect(gridMarkup).toContain("Dropped: not finalists");
    expect(gridMarkup).toContain(DROPPED_EXPLANATIONS.action);
    expect(gridMarkup).toContain("Wide-angle action sequences");
    expect(gridMarkup).toContain("Photos matched to a player jersey number");

    const controlsMarkup = renderToStaticMarkup(
      createElement(WeightControls, {
        weights: DEFAULT_SCORING_WEIGHTS,
        portfolio: DEFAULT_PORTFOLIO_CONFIG,
        onWeightsChange: vi.fn(),
        onPortfolioChange: vi.fn(),
      }),
    );
    expect(controlsMarkup).toContain("Target number of Best photos selected per game");
    expect(controlsMarkup).toContain("Limit how many frames from one rapid-fire burst can enter Best");
  });
});

describe("Save and import actions", () => {
  it("labels the progress bar with the local finish time once export speed is known", () => {
    const render = (completed: number, estimate?: { secondsLeft: number; finishAtMs: number }) =>
      renderToStaticMarkup(createElement(SaveStatus, {
        progress: { completed, total: 200, enhancedFolder: "Prints", estimate },
        onStop: vi.fn(),
      }));
    expect(render(0)).toContain("Estimating finish time...");
    const finishAtMs = new Date(2026, 0, 2, 15, 45, 33).getTime();
    const midway = render(100, { secondsLeft: 120, finishAtMs });
    expect(midway).toContain("Exporting 100 of 200");
    expect(midway).toMatch(/role="progressbar"[^>]*aria-valuenow="50"/);
    expect(midway).toContain("About 2 min left · Finish around 3:45 PM");
    const last = render(199, { secondsLeft: 3, finishAtMs });
    expect(last).toContain("3 sec left · Finish around 3:45:33 PM");
    expect(last).toContain('aria-valuenow="99"');
  });

  const actions = (platformReport: PlatformGateReport, phase: PipelineHeaderProps["phase"], exportCount = 2, isSaving = false, enhancedFolder: string | null = null, exportGameCount = 1) => {
    const noop = vi.fn();
    return renderToStaticMarkup(createElement(PipelineActions, {
      platformReport, phase, exportCount, exportGameCount, isSaving, photoCount: 10,
      canReset: true, onRun: noop,
      onPause: noop, onResume: noop, onCancel: noop, onOpenReset: noop,
      enhancedFolder, onChooseEnhancedFolder: noop,
      onEnhanceNow: noop, onBackgroundBlur: noop,
    }));
  };

  const studioHeader = (platformReport: PlatformGateReport, hasSelectedFolder = false, photoCount = 10) => {
    const noop = vi.fn();
    return renderToStaticMarkup(createElement(PipelineHeader, {
      platformReport, phase: "idle", isSaving: false, photoCount, hasSelectedFolder,
      organization: SNOKING_ORGANIZATION, teamJersey: null,
      onSelectTeamJersey: noop, onOpenFolder: noop, onOpenDiagnostics: noop,
    }));
  };

  it("keeps the folder action without a subtitle under the Studio title", async () => {
    const markup = studioHeader(await runPlatformPreflight(chromeScope()));
    expect(markup).toContain("<span>Open SD Card / Folder</span>");
    expect(markup).not.toContain("Insert a Canon card");
  });

  it("shows only the folder icon after selection even when no photos have loaded", async () => {
    const markup = studioHeader(await runPlatformPreflight(chromeScope()), true, 0);
    const folderButton = markup.match(/<button\b[^>]*aria-label="Open SD Card \/ Folder"[^>]*>.*?<\/button>/)?.[0];
    expect(folderButton).toContain("<svg");
    expect(folderButton).toContain("aria-keyshortcuts=");
    expect(folderButton).not.toContain("<span>");
    expect(folderButton).not.toContain("<kbd");
  });

  it("shows one organization and keeps the jersey color selector without a roster action", async () => {
    const markup = studioHeader(await runPlatformPreflight(chromeScope()));
    expect(markup).toContain('<span class="sr-only">Organization</span>');
    expect(markup).toContain(">SnoKing Jr Thunderbirds</a>");
    expect(markup).toMatch(/<label class="sr-only" for="[^"]+">Our jerseys<\/label>/);
    expect(markup).not.toMatch(/14UAA|18C Szabo|Roster|Meta\+R/);
  });

  it("lets the operator specify jersey color for each game separately in All games view", async () => {
    const report = await runPlatformPreflight(chromeScope());
    const noop = vi.fn();
    const detectedGames = [
      { id: "__all_games__", label: "All games (970 photos)" },
      { id: "game_1", label: "Game 1 · Jan 17, 6:30 PM (450 photos)" },
      { id: "game_2", label: "Game 2 · Jan 18, 9:00 AM (520 photos)" },
    ];
    const gameJerseys = [
      { id: "game_1", label: "Game 1 · Jan 17, 6:30 PM (450 photos)", photoCount: 450, teamJersey: "white" as const },
      { id: "game_2", label: "Game 2 · Jan 18, 9:00 AM (520 photos)", photoCount: 520, teamJersey: "color" as const },
    ];
    const baseProps: PipelineHeaderProps = {
      platformReport: report, phase: "idle", isSaving: false, photoCount: 970, hasSelectedFolder: true,
      organization: SNOKING_ORGANIZATION,
      detectedGames, selectedGameId: "__all_games__", onSelectGame: noop,
      gameJerseys, onSelectGameTeamJersey: noop,
      teamJersey: "mixed",
      onSelectTeamJersey: noop, onOpenFolder: noop,
      onOpenDiagnostics: noop,
    };

    const allGamesMarkup = renderToStaticMarkup(createElement(PipelineHeader, baseProps));
    expect(allGamesMarkup).toContain("Our jerseys: 1 white, 1 color");
    expect(allGamesMarkup).toContain('aria-label="Our jerseys by game"');
    expect(allGamesMarkup).toMatch(/<label class="sr-only" for="[^"]+">Game<\/label>/);
    expect(allGamesMarkup).toContain("Game 1 · Jan 17, 6:30 PM (450 photos)</label>");
    expect(allGamesMarkup).toContain("Game 2 · Jan 18, 9:00 AM (520 photos)</label>");
    expect(allGamesMarkup).toContain("Set all games:");

    const singleGameMarkup = renderToStaticMarkup(createElement(PipelineHeader, {
      ...baseProps,
      selectedGameId: "game_1",
      photoCount: 450,
      teamJersey: "white",
    }));
    expect(singleGameMarkup).toMatch(/<label class="sr-only" for="[^"]+">Our jerseys<\/label>/);
    expect(singleGameMarkup).not.toContain('aria-label="Our jerseys by game"');
  });

  it("links to the GitHub repository and the privacy page", async () => {
    vi.stubEnv("VITE_PUBLISHED_COMMIT_SHA", undefined);
    try {
      const markup = studioHeader(await runPlatformPreflight(chromeScope()));
      expect(markup).toContain('href="https://github.com/pelikhan/hockey-pic"');
      expect(markup).toContain('href="./privacy.html"');
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("shows a short published SHA and links to the full commit on GitHub", async () => {
    const sha = "0123456789abcdef0123456789abcdef01234567";
    vi.stubEnv("VITE_PUBLISHED_COMMIT_SHA", sha);
    try {
      const markup = studioHeader(await runPlatformPreflight(chromeScope()));
      expect(markup).toContain(`href="https://github.com/pelikhan/hockey-pic/commit/${sha}"`);
      expect(markup).toContain('title="View published commit 0123456 on GitHub"');
      expect(markup).toContain("<code>0123456</code>");
      expect(issueDiagnostics({ report: null, phase: "idle" })).toContain(`Commit SHA: ${sha}`);
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("requires a destination to export and has no Update EXIF or automatic export", async () => {
    const report = await runPlatformPreflight(chromeScope());
    const markup = actions(report, "complete");
    expect(markup).not.toContain('type="checkbox"');
    expect(markup).not.toMatch(/Update EXIF|Meta\+E|automatically/);
    const configured = actions(report, "complete", 2, false, "Prints");
    expect(configured).toContain("Prints");
    expect(configured).toContain('value="off" selected="">Off</option>');
    expect(configured).toContain('value="auto">Auto (portrait face closeups on rink)');
    const exportButton = (html: string) => html.match(/<button[^>]*><span>Export now /)?.[0];
    expect(exportButton(markup)).toContain('aria-disabled="true"');
    expect(exportButton(configured)).not.toContain('aria-disabled="true"');
    expect(exportButton(actions(report, "complete", 0, false, "Prints"))).toContain('aria-disabled="true"');
    expect(configured).not.toContain("own subfolder");
    const multiGame = actions(report, "complete", 600, false, "Prints", 3);
    expect(multiGame).toMatch(/600 photos shown in the gallery\s*from 3 games/);
    expect(multiGame).toContain("Each game&#x27;s picks go into their own subfolder");
    expect(multiGame).toMatch(/Export now \(600 photos, 3 games\)/);
  });

  it("offers only Export Photos without Finder Tags or Apple Photos on any platform", async () => {
    const report = await runPlatformPreflight(chromeScope());
    try {
      for (const platform of ["Win32", "MacIntel"]) {
        vi.stubGlobal("navigator", { platform });
        const markup = actions(report, "complete", 3);
        expect(markup).toContain("Export Photos");
        expect(markup).not.toContain("Enhance picks");
        expect(markup).not.toContain("Finder Tags");
        expect(markup).not.toContain("Apple Photos");
      }
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("PlatformGateModal", () => {
  it("reports GPU checks and failure categories without raw errors or adapter details", async () => {
    const report = await runPlatformPreflight(chromeScope());
    const diagnostics = issueDiagnostics({
      report,
      phase: "complete",
      modelLoads: {
        siglip: {
          stage: "siglip", state: "failed", precision: "fp16",
          attempt: 2, elapsedMs: 3120, filesStarted: 9, filesLoaded: 6,
        },
      },
      modelFailures: {
        siglip: "WebGPU buffer allocation failed for /private/photo.jpg",
      },
    });
    expect(diagnostics).toContain("Action load: failed, fp16, attempt 2, 6/9 files, 3120 ms");
    expect(diagnostics).toContain("Action: Memory allocation failed");
    expect(diagnostics).toContain("shader-f16: true");
    expect(diagnostics).not.toMatch(/private|metal-3|photo\.jpg|secret/);
  });

  it("reports safe jersey failure details without exposing arbitrary error text", () => {
    const context = {
      report: null,
      phase: "complete" as const,
      jerseyReader: { status: "failed" as const, done: 2, total: 5 },
      burstIdentity: { stoppedReason: "The jersey reader timed out." } as NonNullable<PipelineProgress["burstIdentity"]>,
    };
    expect(issueDiagnostics(context)).toContain("Jersey reader: The jersey reader timed out. Checked 2/5 photos.");
    expect(issueDiagnostics({
      ...context,
      burstIdentity: { ...context.burstIdentity, stoppedReason: "/private/photo.jpg" },
    })).toContain("Jersey reader: Jersey reading could not finish. Checked 2/5 photos.");
    expect(issueDiagnostics({
      ...context,
      burstIdentity: { ...context.burstIdentity, stoppedReason: "/private/photo.jpg" },
    })).not.toContain("/private/photo.jpg");
  });

  it("includes the failed phase and a categorized pipeline error without leaking its details", () => {
    const diagnostics = issueDiagnostics({
      report: null,
      phase: "error",
      failedPhase: "layer2_pose",
      diagnosticStage: "pose",
      errorDetail: "GPU device lost while processing /private/photo.jpg",
    });
    expect(diagnostics).toContain("Failed phase: layer2_pose");
    expect(diagnostics).toContain("Reported stage: Pose & Eyes");
    expect(diagnostics).toContain("Pipeline error: GPU device lost");
    expect(diagnostics).not.toContain("/private/photo.jpg");
  });

  const render = (report: PlatformGateReport) =>
    renderToStaticMarkup(
      createElement(PlatformGateModal, { report, onRecheck: () => {} }),
    );

  it("offers database clearing in diagnostics but prevents it during active work", async () => {
    const report = await runPlatformPreflight(chromeScope());
    const diagnostics = (storageBusy: boolean) => renderToStaticMarkup(
      createElement(PlatformGateModal, { report, diagnosticsOpen: true, storageBusy, onRecheck: vi.fn() }),
    );
    expect(diagnostics(false)).toContain("Clear all databases");
    expect(diagnostics(true)).toMatch(/<button[^>]*aria-disabled="true"[^>]*>[^]*?Clear all databases/);
  });

  it("blocks without a close button, and states each result in text", async () => {
    const html = render(await runPlatformPreflight(withNavigator({ gpu: undefined })));
    expect(html).toContain('aria-modal="true"');
    expect(html).toContain(">Failed<");
    expect(html).toContain("Report an issue");
    expect(html).toContain(">Passed<");
    expect(html).not.toContain('aria-label="Close"');
  });

  it("stays closed when checks pass", async () => {
    expect(render(await runPlatformPreflight(chromeScope()))).toBe("");
  });
});

describe("studio input rules", () => {
  it("lets a manual assignment be found by jersey or name", () => {
    const photo = {
      id: "a",
      fileName: "0Q2A0001.JPG",
      relativePath: "DCIM/100EOS7D/0Q2A0001.JPG",
      globalRank: 1,
      matchedPlayers: [
        { team: "Stars", jerseyNumber: "7", playerName: "Ava", isTargetTeam: true, isPrimary: true },
      ],
      manualJerseyNumber: "14",
      manualPlayerName: "Claire",
    } as unknown as PhotoRecord;
    const find = (query: string) =>
      filterAndSortPhotos([photo], { ...DEFAULT_GALLERY_VIEW, filter: "assigned", query });
    expect(find("#14 Claire")).toHaveLength(1);
    expect(find("#29")).toHaveLength(0);
  });
});
