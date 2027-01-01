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
import { PipelineHeader, type PipelineHeaderProps } from "../src/components/PipelineHeader";
import { FunnelTelemetry, type FunnelTelemetryProps } from "../src/components/FunnelTelemetry";
import { RosterCoverageBar } from "../src/components/RosterCoverageBar";
import { SaveStatus } from "../src/components/SaveStatus";
import { filterAndSortPhotos, DEFAULT_GALLERY_VIEW } from "../src/components/photoPresentation";
import { normalizeJerseyNumber, parseRosterCsv } from "../src/components/rosterCsv";
import { updatePortfolio } from "../src/components/WeightControls";
import { DEFAULT_PORTFOLIO_CONFIG, type PhotoRecord, type PipelineProgress } from "../src/types";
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
    state: Partial<Pick<FunnelTelemetryProps, "captureResumeQueued" | "captureResumeBlocked">> = {},
  ) => renderToStaticMarkup(createElement(FunnelTelemetry, {
    progress: { ...createInitialProgress(48), layer1Completed: 12, ...progress },
    onPauseCapture: vi.fn(), onResumeCapture: vi.fn(),
    captureResumeQueued: false, captureResumeBlocked: null, ...state,
    captureLimit: "48", captureLimitMin: 1, captureLimitMax: 48, captureLimitError: null,
    captureLimitDisabled: false, onCaptureLimitChange: vi.fn(),
    targetCount: 8, forecast: null, photos: [], recentPhotos: [],
    loadImage: vi.fn(), onOpenRecent: vi.fn(),
    filter: "all", onFilterChange: vi.fn(), timeRange: null, onTimeRangeChange: vi.fn(),
  }));

  it("shows one visible model download percentage and exposes it on the progress bar", () => {
    const markup = render({ activeModelLabel: "Loading sample-model", modelDownloadPercent: 90 });
    expect(markup).toContain('id="funnel-model">Loading sample-model</span>');
    expect(markup).toContain('aria-labelledby="funnel-model"');
    expect(markup).toContain('aria-valuetext="90%"');
    expect(markup.match(/>90%<\/span>/g)).toHaveLength(1);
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

  it("shows a labeled capture limit outside the gallery filter button", () => {
    const markup = render({ phase: "idle" });
    expect(markup).toMatch(/<label for="[^"]+">Process up to<\/label>/);
    expect(markup).toMatch(/type="number" min="1" max="48" step="1"[^>]*value="48"/);
    expect(markup.indexOf("Process up to")).toBeGreaterThan(markup.indexOf("</button>"));
  });
});

describe("Roster coverage bar", () => {
  it("shows a player's jersey number and photo count without their name", () => {
    const markup = renderToStaticMarkup(createElement(RosterCoverageBar, {
      coverage: [{
        player: { team: "Sample team", jerseyNumber: "21", playerName: "Sample player" },
        selectedCount: 2, candidateCount: 2, missingPortraits: 0, missingBody: 0,
        bestScore: null, bestPhotoId: null, status: "met",
      }],
      totalCount: 2, unassignedCount: 0, preferredMinPerPlayer: 2,
      activeFilter: "all", hasRoster: true, onFilterChange: vi.fn(),
    }));

    expect(markup).toContain('<span class="num">#21</span>');
    expect(markup).toContain('<span class="pill__count num" aria-hidden="true">2</span>');
    expect(markup).toContain('<span class="sr-only">, 2 photos');
    expect(markup).not.toContain("Sample player");
  });
});

describe("Save and import actions", () => {
  it("labels the progress bar with the local finish time once export speed is known", () => {
    const render = (completed: number, estimate?: { secondsLeft: number; finishAtMs: number }) =>
      renderToStaticMarkup(createElement(SaveStatus, {
        progress: { completed, total: 200, enhancedFolder: "Prints", estimate },
        summary: null, error: null, onStop: vi.fn(), onDismiss: vi.fn(),
      }));
    expect(render(0)).toContain("Estimating finish time...");
    const finishAtMs = new Date(2026, 0, 2, 15, 45, 33).getTime();
    const midway = render(100, { secondsLeft: 120, finishAtMs });
    expect(midway).toContain("Enhancing 100 of 200");
    expect(midway).toMatch(/role="progressbar"[^>]*aria-valuenow="50"/);
    expect(midway).toContain("About 2 min left · Finish around 3:45 PM");
    const last = render(199, { secondsLeft: 3, finishAtMs });
    expect(last).toContain("3 sec left · Finish around 3:45:33 PM");
    expect(last).toContain('aria-valuenow="99"');
  });

  const header = (platformReport: PlatformGateReport, phase: PipelineHeaderProps["phase"], selectedCount = 2, isSaving = false, enhancedFolder: string | null = null) => {
    const noop = vi.fn();
    return renderToStaticMarkup(createElement(PipelineHeader, {
      platformReport, phase, selectedCount, isSaving, photoCount: 10, rosterCount: 0,
      teams: [], selectedTeamId: "", teamJersey: null, canReset: true,
      onSelectTeam: noop, onSelectTeamJersey: noop, onOpenFolder: noop, onRun: noop,
      onPause: noop, onResume: noop, onCancel: noop, onOpenReset: noop,
      onOpenRoster: noop, onSave: noop, onOpenDiagnostics: noop,
      enhancedFolder, enhanceAfterRun: false, onChooseEnhancedFolder: noop,
      onEnhanceAfterRun: noop, onEnhanceNow: noop, onBackgroundBlur: noop,
    }));
  };

  it("links to the GitHub repository and the privacy page", async () => {
    vi.stubEnv("VITE_PUBLISHED_COMMIT_SHA", undefined);
    try {
      const markup = header(await runPlatformPreflight(chromeScope()), "idle");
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
      const markup = header(await runPlatformPreflight(chromeScope()), "idle");
      expect(markup).toContain(`href="https://github.com/pelikhan/hockey-pic/commit/${sha}"`);
      expect(markup).toContain('title="View published commit 0123456 on GitHub"');
      expect(markup).toContain("<code>0123456</code>");
      expect(issueDiagnostics({ report: null, phase: "idle" })).toContain(`Commit SHA: ${sha}`);
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("requires a destination and an explicit opt-in to enhance picks", async () => {
    const report = await runPlatformPreflight(chromeScope());
    const markup = header(report, "complete");
    expect(markup).toMatch(/<input type="checkbox" disabled=""/);
    const configured = header(report, "complete", 2, false, "Prints");
    expect(configured).toContain("Prints");
    expect(configured).toContain('value="off" selected="">Off</option>');
    expect(configured).toContain('value="auto">Auto (portrait face closeups on rink)');
    expect(configured).not.toContain('checked=""');
    const exportButton = (html: string) => html.match(/<button[^>]*><span>Export now /)?.[0];
    expect(exportButton(markup)).toContain('aria-disabled="true"');
    expect(exportButton(configured)).not.toContain('aria-disabled="true"');
    expect(exportButton(header(report, "complete", 0, false, "Prints"))).toContain('aria-disabled="true"');
  });

  it("allows saving a selection during analysis or pause, but not during a folder switch or another save", async () => {
    const platformReport = await runPlatformPreflight(chromeScope());
    const saveButton = (phase: PipelineHeaderProps["phase"], selectedCount = 2, isSaving = false) =>
      header(platformReport, phase, selectedCount, isSaving).match(/<button[^>]*aria-keyshortcuts="Meta\+E"[^>]*>/)?.[0];
    expect(saveButton("layer2_pose")).not.toContain('aria-disabled="true"');
    expect(saveButton("paused")).not.toContain('aria-disabled="true"');
    expect(saveButton("grouping_bursts", 0)).toContain('aria-disabled="true"');
    expect(saveButton("layer3_vlm", 2, true)).toContain('aria-disabled="true"');
    expect(saveButton("scanning")).toContain('aria-disabled="true"');
  });

  it("offers only Export Photos without Finder Tags or Apple Photos on any platform", async () => {
    const report = await runPlatformPreflight(chromeScope());
    try {
      for (const platform of ["Win32", "MacIntel"]) {
        vi.stubGlobal("navigator", { platform });
        const markup = header(report, "complete", 3);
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
        jersey_ocr: {
          stage: "jersey_ocr", state: "failed", precision: "fp16",
          attempt: 2, elapsedMs: 3120, filesStarted: 9, filesLoaded: 6,
        },
      },
      modelFailures: {
        jersey_ocr: "Failed to fetch huggingface.co/config.json?secret=private",
        siglip: "WebGPU buffer allocation failed for /private/photo.jpg",
      },
    });
    expect(diagnostics).toContain("Jersey OCR: Hugging Face download failed");
    expect(diagnostics).toContain("Jersey OCR load: failed, fp16, attempt 2, 6/9 files, 3120 ms");
    expect(diagnostics).toContain("Action: Memory allocation failed");
    expect(diagnostics).toContain("shader-f16: true");
    expect(diagnostics).not.toMatch(/private|metal-3|photo\.jpg|secret/);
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
  it("parses quoted roster CSV and reports bad rows by line", () => {
    const result = parseRosterCsv(
      '\uFEFFteam,jersey_number,player_name\r\nStars,07,"Chen, Maya"\r\nStars,7,Ava\r\nStars,x,Zoe\r\n',
    );
    expect(result.players).toEqual([
      { team: "Stars", jerseyNumber: "7", playerName: "Chen, Maya" },
    ]);
    expect(result.errors).toHaveLength(2);
    expect(result.errors[0]).toMatch(/^Line 3:/);
    expect(result.errors[1]).toMatch(/^Line 4:/);
    expect(normalizeJerseyNumber("#00")).toBe("00");
  });

  it("keeps per-player quotas in order", () => {
    expect(updatePortfolio(DEFAULT_PORTFOLIO_CONFIG, "minBodyPerPlayer", 5)).toMatchObject({
      minPortraitsPerPlayer: 1,
      minBodyPerPlayer: 5,
      preferredMinPerPlayer: 6,
    });
    expect(updatePortfolio(DEFAULT_PORTFOLIO_CONFIG, "softMaxPerPlayer", 1)).toMatchObject({
      softMaxPerPlayer: 1,
      preferredMinPerPlayer: 1,
      minPortraitsPerPlayer: 1,
      minBodyPerPlayer: 0,
    });
  });

  it("lets a manual assignment override the detected player", () => {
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
    const find = (player: string) =>
      filterAndSortPhotos([photo], { ...DEFAULT_GALLERY_VIEW, filter: "all", player });
    expect(find("stars::14")).toHaveLength(1);
    expect(find("stars::7")).toHaveLength(0);
    expect(find("unassigned")).toHaveLength(0);
  });
});
