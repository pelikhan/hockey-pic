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
import { filterAndSortPhotos, DEFAULT_GALLERY_VIEW } from "../src/components/photoPresentation";
import { validateLoopbackUrl } from "../src/components/loopbackUrl";
import { normalizeJerseyNumber, parseRosterCsv } from "../src/components/rosterCsv";
import { updatePortfolio } from "../src/components/WeightControls";
import { DEFAULT_PORTFOLIO_CONFIG, type PhotoRecord } from "../src/types";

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

function macChrome(overrides: Partial<PlatformScope> = {}): PlatformScope {
  class FileHandle {
    createWritable() {}
  }
  return {
    navigator: {
      userAgent: `${MAC_UA} Chrome/140.0.0.0 Safari/537.36`,
      maxTouchPoints: 0,
      userAgentData: {
        platform: "macOS",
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
  const base = macChrome();
  return { ...base, navigator: { ...base.navigator, ...patch } };
}

const check = (report: PlatformGateReport, id: PlatformCheckId) =>
  report.checks.find((c) => c.id === id)!;

describe("platform gate", () => {
  it("passes on macOS Chrome with file access and a hardware adapter", async () => {
    const scope = macChrome();
    const report = await runPlatformPreflight(scope);

    expect(report).toMatchObject({
      allRequiredPassed: true,
      canReadWriteFilesystem: true,
      canRunWebGpu: true,
      isMacOs: true,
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
    expect(evaluatePlatformEnvironment(macChrome()).allRequiredPassed).toBe(false);
  });

  it("blocks Safari and says to open Chrome", async () => {
    const report = await runPlatformPreflight(
      macChrome({
        navigator: {
          userAgent: `${MAC_UA.replace("537.36", "605.1.15")} Version/18.0 Safari/605.1.15`,
          maxTouchPoints: 0,
        },
        showDirectoryPicker: undefined,
      }),
    );
    expect(report).toMatchObject({
      isMacOs: true,
      isChrome: false,
      canReadWriteFilesystem: false,
      allRequiredPassed: false,
    });
    expect(check(report, "chrome").remediation).toContain("Google Chrome or Microsoft Edge 124+ on macOS");
    expect(check(report, "filesystem").detail).toContain("showDirectoryPicker");
  });

  it.each(["Windows", "Linux"])("blocks Chrome on %s", async (platform) => {
    const base = macChrome().navigator!;
    const report = await runPlatformPreflight(
      withNavigator({ userAgentData: { ...base.userAgentData, platform } }),
    );
    expect(report.isMacOs).toBe(false);
    expect(check(report, "macos").status).toBe("fail");
    expect(report.allRequiredPassed).toBe(false);
  });

  it("does not mistake an iPad or iPhone for a Mac", () => {
    const isMac = (userAgent: string, maxTouchPoints: number) =>
      evaluatePlatformEnvironment(
        macChrome({ navigator: { userAgent, maxTouchPoints } }),
      ).isMacOs;
    expect(isMac(`${MAC_UA} Version/18.0 Safari/605.1.15`, 5)).toBe(false);
    expect(isMac("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)", 5)).toBe(false);
  });

  const chromiumBrowser = (brand: string, gpu?: GPULike) =>
    withNavigator({
      userAgentData: {
        platform: "macOS",
        brands: [
          { brand, version: "140" },
          { brand: "Chromium", version: "140" },
        ],
      },
      ...(gpu ? { gpu } : {}),
    });

  it("fully supports Microsoft Edge on macOS", async () => {
    const report = await runPlatformPreflight(chromiumBrowser("Microsoft Edge"));
    expect(report).toMatchObject({ isEdge: true, isChrome: false, allRequiredPassed: true });
    expect(check(report, "chrome")).toMatchObject({ status: "pass", remediation: null });

    const noGpu = await runPlatformPreflight(chromiumBrowser("Microsoft Edge", gpuReturning(null)));
    expect(check(noGpu, "webgpu").copyValue).toBe("edge://settings/system");
  });

  it("allows other Chromium browsers on macOS with a warning", async () => {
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
    const report = await runPlatformPreflight(macChrome({ isSecureContext: false }));
    expect(report.canReadWriteFilesystem).toBe(false);
    expect(report.allRequiredPassed).toBe(false);
    expect(check(report, "secure-context").remediation).toContain("https://");
  });

  it("blocks browsers that can read but not write files", async () => {
    const report = await runPlatformPreflight(
      macChrome({ FileSystemFileHandle: class {} }),
    );
    expect(report.canReadWriteFilesystem).toBe(false);
    expect(report.allRequiredPassed).toBe(false);
  });
});

describe("PlatformGateModal", () => {
  const render = (report: PlatformGateReport) =>
    renderToStaticMarkup(
      createElement(PlatformGateModal, { report, onRecheck: () => {} }),
    );

  it("blocks without a close button, and states each result in text", async () => {
    const html = render(await runPlatformPreflight(withNavigator({ gpu: undefined })));
    expect(html).toContain('aria-modal="true"');
    expect(html).toContain(">Failed<");
    expect(html).toContain(">Passed<");
    expect(html).not.toContain('aria-label="Close"');
  });

  it("stays closed when checks pass", async () => {
    expect(render(await runPlatformPreflight(macChrome()))).toBe("");
  });
});

describe("studio input rules", () => {
  it("accepts only loopback VLM URLs", () => {
    expect(validateLoopbackUrl("http://127.0.0.1:8000/v1")).toBeNull();
    expect(validateLoopbackUrl("http://localhost:11434/v1")).toBeNull();
    for (const url of [
      "https://example.com/v1",
      "http://localhost.example.com/v1",
      "http://127.0.0.1@example.com/v1",
      "file:///127.0.0.1",
      "localhost:8000",
    ]) {
      expect(validateLoopbackUrl(url), url).not.toBeNull();
    }
  });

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
    expect(updatePortfolio(DEFAULT_PORTFOLIO_CONFIG, "hardMinPerPlayer", 5)).toMatchObject({
      hardMinPerPlayer: 5,
      preferredMinPerPlayer: 5,
    });
    expect(updatePortfolio(DEFAULT_PORTFOLIO_CONFIG, "softMaxPerPlayer", 1)).toMatchObject({
      softMaxPerPlayer: 1,
      preferredMinPerPlayer: 1,
      hardMinPerPlayer: 1,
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
