import type { WebGpuCapabilityReport } from "../types";

export const MINIMUM_CHROME_MAJOR = 124;
const ADAPTER_TIMEOUT_MS = 10_000;

export type PlatformCheckId =
  | "macos"
  | "chrome"
  | "secure-context"
  | "filesystem"
  | "webgpu"
  | "webgpu-fp16"
  | "workers";

export type PlatformCheckStatus = "pass" | "fail" | "warn";

export interface PlatformCheckItem {
  id: PlatformCheckId;
  label: string;
  required: boolean;
  status: PlatformCheckStatus;
  detail: string;
  /** How to fix the problem, or null when the check passed. */
  remediation: string | null;
  /** Address to paste in Chrome; web pages cannot link to chrome:// URLs. */
  copyValue?: string;
}

export interface PlatformGateReport {
  /** True when no required check failed. A required check may still be `warn`. */
  allRequiredPassed: boolean;
  canReadWriteFilesystem: boolean;
  canRunWebGpu: boolean;
  isMacOs: boolean;
  /** True for Google Chrome itself. */
  isChrome: boolean;
  /** True for Microsoft Edge itself. */
  isEdge: boolean;
  checks: PlatformCheckItem[];
  webgpu: WebGpuCapabilityReport;
}

interface NavigatorLike {
  userAgent?: string;
  maxTouchPoints?: number;
  userAgentData?: {
    platform?: string;
    brands?: ReadonlyArray<{ brand: string; version: string }>;
  };
  gpu?: GPULike;
}

/** The subset of `window` that is inspected, so tests can pass a plain object. */
export interface PlatformScope {
  navigator?: NavigatorLike;
  isSecureContext?: boolean;
  showDirectoryPicker?: unknown;
  FileSystemDirectoryHandle?: unknown;
  FileSystemFileHandle?: unknown;
  Worker?: unknown;
  OffscreenCanvas?: unknown;
  indexedDB?: unknown;
}

const browserScope = (): PlatformScope => globalThis as unknown as PlatformScope;

function unavailable(reason: string): WebGpuCapabilityReport {
  return {
    webgpuAvailable: false,
    fp16Supported: false,
    adapterDescription: reason,
    maxBufferSizeMb: null,
  };
}

const NOT_PROBED = unavailable("The GPU adapter has not been verified yet.");

function detectMacOs(nav: NavigatorLike): boolean {
  const platform = nav.userAgentData?.platform;
  if (platform) return platform === "macOS";
  const ua = nav.userAgent ?? "";
  // iPadOS reports a Macintosh user agent; no Mac exposes a multi-touch screen.
  return (
    /Macintosh|Mac OS X/i.test(ua) &&
    !/iPhone|iPad|iPod/i.test(ua) &&
    (nav.maxTouchPoints ?? 0) <= 1
  );
}

interface BrowserIdentity {
  isChrome: boolean;
  isEdge: boolean;
  isChromium: boolean;
  name: string;
  major: number | null;
}

function detectBrowser(nav: NavigatorLike): BrowserIdentity {
  const brands = nav.userAgentData?.brands ?? [];
  const chromium = brands.find((b) => b.brand === "Chromium");
  const chrome = brands.find((b) => b.brand === "Google Chrome");
  const edge = brands.find((b) => b.brand === "Microsoft Edge");
  if (chrome || chromium) {
    const other = brands.find((b) => b !== chromium && !/not.?a.?brand/i.test(b.brand));
    return {
      isChrome: Boolean(chrome),
      isEdge: Boolean(edge),
      isChromium: true,
      name: chrome ? "Google Chrome" : (other?.brand ?? "Chromium"),
      major: Number.parseInt((chrome ?? chromium)!.version, 10) || null,
    };
  }

  const ua = nav.userAgent ?? "";
  const version = /Chrome\/(\d+)/.exec(ua);
  if (version) {
    const derivative = /Edg\//.test(ua)
      ? "Microsoft Edge"
      : /OPR\//.test(ua)
        ? "Opera"
        : null;
    return {
      isChrome: derivative === null,
      isEdge: derivative === "Microsoft Edge",
      isChromium: true,
      name: derivative ?? "Google Chrome",
      major: Number(version[1]),
    };
  }
  const name = /Firefox\/|FxiOS\//.test(ua)
    ? "Firefox"
    : /CriOS\//.test(ua)
      ? "Chrome for iOS"
      : /Safari\//.test(ua)
        ? "Safari"
        : "an unrecognized browser";
  return { isChrome: false, isEdge: false, isChromium: false, name, major: null };
}

/**
 * Requests a real GPU adapter. Never rejects: failures are reported as
 * `webgpuAvailable: false` with the reason in `adapterDescription`.
 */
export async function probeWebGpuCapabilities(
  scope: PlatformScope = browserScope(),
): Promise<WebGpuCapabilityReport> {
  const gpu = scope.navigator?.gpu;
  if (!gpu) return unavailable("navigator.gpu is not available in this browser.");

  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const adapter = await Promise.race([
      gpu.requestAdapter({ powerPreference: "high-performance" }),
      new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject(new Error("the GPU process did not respond")),
          ADAPTER_TIMEOUT_MS,
        );
      }),
    ]);
    if (!adapter) return unavailable("The browser found no usable GPU adapter.");

    const info = (adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {}) as
      GPUAdapterInfoLike & { isFallbackAdapter?: boolean };
    const description =
      [info.vendor, info.architecture, info.description || info.device]
        .filter(Boolean)
        .join(" ") || "Hardware adapter (details hidden by the browser)";

    const isSoftware =
      info.isFallbackAdapter === true ||
      (adapter as { isFallbackAdapter?: boolean }).isFallbackAdapter === true ||
      /swiftshader|llvmpipe|basic render/i.test(description);
    if (isSoftware) {
      return unavailable(`Only a software adapter is available (${description}).`);
    }

    const maxBufferSize = adapter.limits.maxBufferSize;
    return {
      webgpuAvailable: true,
      fp16Supported: adapter.features.has("shader-f16"),
      adapterDescription: description,
      maxBufferSizeMb:
        maxBufferSize === undefined ? null : Math.round(maxBufferSize / 1_048_576),
    };
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return unavailable(`GPU adapter request failed: ${reason}`);
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Evaluates every platform requirement synchronously. WebGPU can only be verified
 * asynchronously, so without a `webgpu` probe result this fails closed; use
 * `runPlatformPreflight` for a complete report.
 */
export function evaluatePlatformEnvironment(
  scope: PlatformScope = browserScope(),
  webgpu: WebGpuCapabilityReport = NOT_PROBED,
): PlatformGateReport {
  const nav = scope.navigator ?? {};
  const isMacOs = detectMacOs(nav);
  const browser = detectBrowser(nav);
  const isSecure = scope.isSecureContext === true;

  const missingFs = [
    typeof scope.showDirectoryPicker !== "function" && "showDirectoryPicker()",
    scope.FileSystemDirectoryHandle === undefined && "FileSystemDirectoryHandle",
    !supportsCreateWritable(scope.FileSystemFileHandle) &&
      "FileSystemFileHandle.createWritable()",
  ].filter((item): item is string => Boolean(item));
  const canReadWriteFilesystem = isSecure && missingFs.length === 0;

  const missingRuntime = [
    scope.Worker === undefined && "Web Workers",
    scope.OffscreenCanvas === undefined && "OffscreenCanvas",
    scope.indexedDB === undefined && "IndexedDB",
  ].filter((item): item is string => Boolean(item));

  const isOutdated = browser.major !== null && browser.major < MINIMUM_CHROME_MAJOR;
  const browserLabel = browser.major ? `${browser.name} ${browser.major}` : browser.name;
  const isSupported = browser.isChrome || browser.isEdge;
  const openInChrome = `Open in Google Chrome or Microsoft Edge ${MINIMUM_CHROME_MAJOR}+ on macOS.`;
  const settingsScheme = browser.isEdge ? "edge" : "chrome";

  const checks: PlatformCheckItem[] = [
    {
      id: "macos",
      label: "macOS",
      required: true,
      status: isMacOs ? "pass" : "fail",
      detail: isMacOs ? "Running on a Mac." : "This device is not running macOS.",
      remediation: isMacOs
        ? null
        : "Open this page on a Mac. An Apple silicon Mac is recommended.",
    },
    {
      id: "chrome",
      label: "Google Chrome or Microsoft Edge",
      required: true,
      status: !browser.isChromium
        ? "fail"
        : isSupported && !isOutdated
          ? "pass"
          : "warn",
      detail: !browser.isChromium
        ? `Detected ${browserLabel}, which is not supported.`
        : isSupported
          ? `Detected ${browserLabel}.`
          : `Detected ${browserLabel}. It is based on Chromium but is not tested.`,
      remediation: !isSupported
        ? openInChrome
        : isOutdated
          ? `Update ${browser.name} to version ${MINIMUM_CHROME_MAJOR} or later.`
          : null,
      ...(isSupported && isOutdated
        ? { copyValue: `${settingsScheme}://settings/help` }
        : {}),
    },
    {
      id: "secure-context",
      label: "Secure context",
      required: true,
      status: isSecure ? "pass" : "fail",
      detail: isSecure
        ? "The page is served from a trusted origin."
        : "The page is not served over HTTPS or from localhost.",
      remediation: isSecure
        ? null
        : "Use the https:// address, or http://localhost for local development.",
    },
    {
      id: "filesystem",
      label: "File System Access, read and write",
      required: true,
      status: canReadWriteFilesystem ? "pass" : "fail",
      detail: canReadWriteFilesystem
        ? "Folders can be opened and photos written back to Finder."
        : missingFs.length > 0
          ? `Missing: ${missingFs.join(", ")}.`
          : "Blocked because the page is not in a secure context.",
      remediation: canReadWriteFilesystem
        ? null
        : missingFs.length === 0
          ? "Fix the secure context check first."
          : isSecure
            ? openInChrome
            : `Fix the secure context check first. If this check still fails: ${openInChrome}`,
    },
    {
      id: "webgpu",
      label: "WebGPU hardware acceleration",
      required: true,
      status: webgpu.webgpuAvailable ? "pass" : "fail",
      detail: webgpu.webgpuAvailable
        ? webgpu.maxBufferSizeMb === null
          ? webgpu.adapterDescription
          : `${webgpu.adapterDescription}, ${webgpu.maxBufferSizeMb.toLocaleString("en-US")} MB maximum buffer.`
        : webgpu.adapterDescription,
      ...webGpuRemediation(webgpu, Boolean(nav.gpu), browser.isChromium, isSecure, openInChrome, settingsScheme),
    },
    {
      id: "webgpu-fp16",
      label: "WebGPU 16-bit shaders (fp16)",
      required: false,
      status: webgpu.fp16Supported ? "pass" : "warn",
      detail: webgpu.fp16Supported
        ? "shader-f16 is available for the quantized vision models."
        : webgpu.webgpuAvailable
          ? "shader-f16 is not available, so the in-browser jersey model may not run."
          : "Needs the WebGPU check above to pass first.",
      remediation: webgpu.fp16Supported
        ? null
        : webgpu.webgpuAvailable
          ? "Use the fast WebGPU mode or a local vision model."
          : null,
    },
    {
      id: "workers",
      label: "Workers, OffscreenCanvas, and IndexedDB",
      required: true,
      status: missingRuntime.length === 0 ? "pass" : "fail",
      detail:
        missingRuntime.length === 0
          ? "Background analysis and resumable sessions are available."
          : `Missing: ${missingRuntime.join(", ")}.`,
      remediation: missingRuntime.length === 0 ? null : openInChrome,
    },
  ];

  return {
    allRequiredPassed: checks.every((c) => !c.required || c.status !== "fail"),
    canReadWriteFilesystem,
    canRunWebGpu: webgpu.webgpuAvailable,
    isMacOs,
    isChrome: browser.isChrome,
    isEdge: browser.isEdge,
    checks,
    webgpu,
  };
}

function supportsCreateWritable(ctor: unknown): boolean {
  const prototype = (ctor as { prototype?: unknown } | undefined)?.prototype;
  return typeof prototype === "object" && prototype !== null && "createWritable" in prototype;
}

function webGpuRemediation(
  webgpu: WebGpuCapabilityReport,
  hasApi: boolean,
  isChromium: boolean,
  isSecure: boolean,
  openInChrome: string,
  scheme: "chrome" | "edge",
): Pick<PlatformCheckItem, "remediation" | "copyValue"> {
  if (webgpu.webgpuAvailable) return { remediation: null };
  if (!isChromium) return { remediation: openInChrome };
  if (!hasApi && !isSecure) return { remediation: "Fix the secure context check first." };
  if (!hasApi) {
    return {
      remediation: "Update the browser. If WebGPU is still missing, enable this flag and relaunch.",
      copyValue: `${scheme}://flags/#enable-unsafe-webgpu`,
    };
  }
  return {
    remediation:
      `Turn on “Use graphics acceleration when available” in the browser settings and relaunch. If it is already on, enable ${scheme}://flags/#enable-unsafe-webgpu.`,
    copyValue: `${scheme}://settings/system`,
  };
}

/** Probes the GPU and evaluates every requirement in one call. */
export async function runPlatformPreflight(
  scope: PlatformScope = browserScope(),
): Promise<PlatformGateReport> {
  return evaluatePlatformEnvironment(scope, await probeWebGpuCapabilities(scope));
}
