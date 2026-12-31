import type {
  DiscoveredAsset,
  ExportScope,
  PhotoRecord,
} from "../types";
import {
  formatFinderFileName,
  generateResultsCsv,
  generateXmpPacket,
  injectXmpIntoJpeg,
  resolveSourceJpegBytesAndMeta,
  selectPhotosForExportScope,
} from "./exporter";

export interface ParsedOneDriveShare {
  originalUrl: string;
  origin: string;
  host: string;
  provider: "sharepoint" | "onedrive_consumer";
  shareToken: string;
  sitePath: string | null;
}

export interface OneDriveUploadOptions {
  shareUrl: string;
  password: string;
  folderName: string;
  proxyUrl?: string;
  exportScope: ExportScope;
  embedXmpInJpeg: boolean;
  renameWithRankAndPlayer: boolean;
  writeCsvManifest: boolean;
}

export interface OneDriveUploadProgress {
  phase: "authenticating" | "creating_folder" | "uploading" | "manifest";
  completed: number;
  total: number;
  currentFile?: string;
}

export interface OneDriveUploadSummary {
  folderName: string;
  folderServerRelativeUrl: string;
  folderWebUrl: string;
  uploadedPhotos: number;
  skippedPhotos: number;
  failedPhotos: number;
  totalBytes: number;
  manifestUploaded: boolean;
  errors: string[];
}

export interface OneDriveSessionContext {
  parsedShare: ParsedOneDriveShare;
  webAbsoluteUrl: string;
  parentFolderServerRelativeUrl: string;
  formDigestValue: string;
  canAddItems: boolean;
  useV2SharesApi: boolean;
}

export type OneDriveUploadErrorCode =
  | "invalid_url"
  | "invalid_folder_name"
  | "invalid_password"
  | "read_only_link"
  | "cors_blocked"
  | "auth_failed"
  | "folder_create_failed"
  | "upload_failed"
  | "aborted";

export class OneDriveUploadError extends Error {
  readonly code: OneDriveUploadErrorCode;
  readonly httpStatus?: number;

  constructor(
    message: string,
    code: OneDriveUploadErrorCode,
    httpStatus?: number,
  ) {
    super(message);
    this.name = "OneDriveUploadError";
    this.code = code;
    this.httpStatus = httpStatus;
  }
}

export interface UploadPhotosToOneDriveParams {
  photos: PhotoRecord[];
  assetMap: Map<string, DiscoveredAsset>;
  sourceDirHandle?: FileSystemDirectoryHandle | null;
  getFallbackPreviewBlob?: (photoId: string) => Promise<Blob | null>;
  options: OneDriveUploadOptions;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  onProgress?: (progress: OneDriveUploadProgress) => void;
}

/**
 * Encodes a OneDrive / SharePoint sharing URL into the canonical `u!<base64url>`
 * sharing token used by OneDrive v2.0 / Microsoft Graph `/shares/{shareId}`.
 */
export function encodeOneDriveShareToken(shareUrl: string): string {
  const bytes = new TextEncoder().encode(shareUrl.trim());
  let binary = "";
  for (let i = 0; i < bytes.byteLength; i += 1) {
    binary += String.fromCharCode(bytes[i]!);
  }
  const base64Url = btoa(binary)
    .replace(/=+$/g, "")
    .replace(/\//g, "_")
    .replace(/\+/g, "-");
  return `u!${base64Url}`;
}

/**
 * Validates and parses a OneDrive or SharePoint folder sharing URL.
 */
export function parseOneDriveShareUrl(rawUrl: string): ParsedOneDriveShare {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    throw new OneDriveUploadError(
      "Enter a OneDrive or SharePoint folder share URL.",
      "invalid_url",
    );
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new OneDriveUploadError(
      "The OneDrive location must be a valid https:// share URL.",
      "invalid_url",
    );
  }

  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new OneDriveUploadError(
      "The OneDrive location must use https://.",
      "invalid_url",
    );
  }

  const host = parsed.hostname.toLowerCase();
  const isSharePoint =
    host.endsWith(".sharepoint.com") ||
    host.endsWith(".sharepoint.us") ||
    host.endsWith(".sharepoint.de") ||
    host.endsWith(".sharepoint.cn");
  const isConsumer =
    host === "1drv.ms" ||
    host === "onedrive.live.com" ||
    host.endsWith(".onedrive.live.com");

  if (!isSharePoint && !isConsumer) {
    throw new OneDriveUploadError(
      "URL must be a SharePoint (*.sharepoint.com) or OneDrive (onedrive.live.com / 1drv.ms) share link.",
      "invalid_url",
    );
  }

  // Extract personal/site path for SharePoint sharing URLs such as:
  // https://tenant-my.sharepoint.com/:f:/g/personal/user_domain/TOKEN
  // https://tenant.sharepoint.com/:f:/s/SiteName/TOKEN
  let sitePath: string | null = null;
  if (isSharePoint) {
    const personalMatch = /\/(personal\/[^/]+)/i.exec(parsed.pathname);
    const siteMatch = /\/(sites\/[^/]+|teams\/[^/]+)/i.exec(parsed.pathname);
    const shortSiteMatch = /\/:[a-z]:\/[a-z]\/s\/([^/]+)/i.exec(parsed.pathname);
    if (personalMatch) {
      sitePath = `/${personalMatch[1]}`;
    } else if (siteMatch) {
      sitePath = `/${siteMatch[1]}`;
    } else if (shortSiteMatch) {
      sitePath = `/sites/${shortSiteMatch[1]}`;
    }
  }

  return {
    originalUrl: trimmed,
    origin: parsed.origin,
    host,
    provider: isSharePoint ? "sharepoint" : "onedrive_consumer",
    shareToken: encodeOneDriveShareToken(trimmed),
    sitePath,
  };
}

/**
 * Sanitizes a user-provided subfolder name so it obeys OneDrive / SharePoint naming rules.
 * Strips forbidden characters (`" * : < > ? / \ |`), control characters, and leading/trailing dots.
 */
export function sanitizeOneDriveFolderName(rawName: string): string {
  const withoutControlChars = Array.from(rawName.normalize("NFKC"), (ch) =>
    ch.charCodeAt(0) < 0x20 ? "-" : ch,
  ).join("");
  const cleaned = withoutControlChars
    .replace(/["*:<>?/\\|]/g, "-")
    .replace(/\s+/g, " ")
    .replace(/^[.\s]+|[.\s]+$/g, "")
    .slice(0, 120);
  return cleaned;
}

/**
 * Builds a default subfolder name from the opened source or current date.
 */
export function buildDefaultOneDriveFolderName(
  gameOrSourceLabel?: string | null,
  now: Date = new Date(),
): string {
  const yyyy = now.getFullYear();
  const mm = String(now.getMonth() + 1).padStart(2, "0");
  const dd = String(now.getDate()).padStart(2, "0");
  const datePart = `${yyyy}-${mm}-${dd}`;
  const cleanLabel = gameOrSourceLabel
    ? sanitizeOneDriveFolderName(gameOrSourceLabel)
    : "";
  if (cleanLabel && cleanLabel !== "EOS_DIGITAL") {
    return sanitizeOneDriveFolderName(`${datePart} ${cleanLabel}`);
  }
  return `${datePart} Hockey Picks`;
}

/**
 * Optionally wraps a target URL through a user-configured CORS relay/proxy endpoint.
 * Supports `{url}` template placeholder, query-string prefixes (`?url=`), or path prefixes.
 */
export function buildProxiedUrl(targetUrl: string, proxyUrl?: string): string {
  const trimmed = proxyUrl?.trim();
  if (!trimmed) {
    return targetUrl;
  }
  if (trimmed.includes("{url}")) {
    return trimmed.replace("{url}", encodeURIComponent(targetUrl));
  }
  if (trimmed.endsWith("=") || trimmed.endsWith("?")) {
    return `${trimmed}${encodeURIComponent(targetUrl)}`;
  }
  const sep = trimmed.includes("?") ? "&" : "?";
  return `${trimmed}${sep}url=${encodeURIComponent(targetUrl)}`;
}

function decodeHtmlAttribute(raw: string): string {
  return raw
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">");
}

function extractHiddenFormInputs(html: string): Record<string, string> {
  const fields: Record<string, string> = {};
  const inputRe = /<input\b[^>]*>/gi;
  let match: RegExpExecArray | null;
  while ((match = inputRe.exec(html)) !== null) {
    const tag = match[0];
    const nameMatch = /\bname\s*=\s*(?:"([^"]*)"|'([^']*)')/i.exec(tag);
    if (!nameMatch) {
      continue;
    }
    const name = decodeHtmlAttribute(nameMatch[1] ?? nameMatch[2] ?? "");
    if (!name) {
      continue;
    }
    const typeMatch = /\btype\s*=\s*(?:"([^"]*)"|'([^']*)')/i.exec(tag);
    const inputType = (typeMatch?.[1] ?? typeMatch?.[2] ?? "text").toLowerCase();
    if (inputType === "hidden" || name.startsWith("__")) {
      const valMatch = /\bvalue\s*=\s*(?:"([^"]*)"|'([^']*)')/i.exec(tag);
      fields[name] = decodeHtmlAttribute(valMatch?.[1] ?? valMatch?.[2] ?? "");
    }
  }
  return fields;
}

function extractFormActionUrl(html: string, currentUrl: string): string {
  const formMatch = /<form\b[^>]*\baction\s*=\s*(?:"([^"]*)"|'([^']*)')/i.exec(html);
  const rawAction = decodeHtmlAttribute(formMatch?.[1] ?? formMatch?.[2] ?? "");
  if (!rawAction) {
    return currentUrl;
  }
  try {
    return new URL(rawAction, currentUrl).toString();
  } catch {
    return currentUrl;
  }
}

function unescapeSharePointJsonString(raw: string): string {
  return raw
    .replace(/\\u002f/gi, "/")
    .replace(/\\u0026/gi, "&")
    .replace(/\\u0027/gi, "'")
    .replace(/\\\//g, "/")
    .replace(/\\"/g, '"');
}

function parseSharePointPageContext(
  html: string,
  parsedShare: ParsedOneDriveShare,
): {
  formDigestValue: string;
  webAbsoluteUrl: string;
  parentFolderServerRelativeUrl: string | null;
  canAddItems: boolean;
} {
  const digestMatch = /"formDigestValue"\s*:\s*"([^"]+)"/i.exec(html);
  const webUrlMatch = /"webAbsoluteUrl"\s*:\s*"([^"]+)"/i.exec(html);
  const listUrlMatch =
    /"ListUrl"\s*:\s*"([^"]+)"/i.exec(html) ??
    /"FolderUrl"\s*:\s*"([^"]+)"/i.exec(html) ??
    /"rootFolder"\s*:\s*"([^"]+)"/i.exec(html) ??
    /"RootFolder"\s*:\s*"([^"]+)"/i.exec(html);
  const permsMatch =
    /"listPermsMask"\s*:\s*\{\s*"High"\s*:\s*(\d+)\s*,\s*"Low"\s*:\s*(\d+)\s*\}/i.exec(
      html,
    );

  // SharePoint SPBasePermissions.AddListItems = 0x2 (bit 1 of Low mask)
  let canAddItems = true;
  if (permsMatch) {
    const lowMask = Number(permsMatch[2]);
    if (Number.isFinite(lowMask)) {
      canAddItems = (lowMask & 0x2) !== 0;
    }
  }

  const formDigestValue = digestMatch
    ? unescapeSharePointJsonString(digestMatch[1]!)
    : "";
  const webAbsoluteUrl = webUrlMatch
    ? unescapeSharePointJsonString(webUrlMatch[1]!).replace(/\/+$/, "")
    : parsedShare.sitePath
      ? `${parsedShare.origin}${parsedShare.sitePath}`
      : parsedShare.origin;
  const parentFolderServerRelativeUrl = listUrlMatch
    ? unescapeSharePointJsonString(listUrlMatch[1]!)
    : null;

  return {
    formDigestValue,
    webAbsoluteUrl,
    parentFolderServerRelativeUrl,
    canAddItems,
  };
}

function isAbortError(error: unknown): boolean {
  return (
    (error instanceof DOMException && error.name === "AbortError") ||
    (error instanceof Error && error.name === "AbortError")
  );
}

function isLikelyCorsNetworkError(error: unknown): boolean {
  if (!(error instanceof Error)) {
    return false;
  }
  const msg = error.message.toLowerCase();
  return (
    error.name === "TypeError" &&
    (msg.includes("fetch") ||
      msg.includes("network") ||
      msg.includes("cors") ||
      msg.includes("load failed"))
  );
}

async function performFetch(
  fetchImpl: typeof fetch,
  targetUrl: string,
  proxyUrl: string | undefined,
  init: RequestInit,
): Promise<Response> {
  const effectiveUrl = buildProxiedUrl(targetUrl, proxyUrl);
  try {
    return await fetchImpl(effectiveUrl, {
      ...init,
      credentials: proxyUrl ? "same-origin" : "include",
    });
  } catch (error) {
    if (isAbortError(error)) {
      throw new OneDriveUploadError("Upload cancelled.", "aborted");
    }
    if (isLikelyCorsNetworkError(error)) {
      throw new OneDriveUploadError(
        proxyUrl
          ? "Could not reach the configured CORS relay URL. Verify the relay server is running and allows this browser origin."
          : "SharePoint/OneDrive blocked direct browser cross-origin authentication (CORS). Configure a CORS Relay URL in Advanced settings or open the OneDrive folder directly to drop exported files.",
        "cors_blocked",
      );
    }
    throw error;
  }
}

/**
 * Authenticates to a password-protected SharePoint/OneDrive folder share and resolves
 * the request digest + parent folder server-relative path.
 */
export async function authenticateOneDriveShare(
  shareUrl: string,
  password: string,
  options?: {
    proxyUrl?: string;
    signal?: AbortSignal;
    fetchImpl?: typeof fetch;
  },
): Promise<OneDriveSessionContext> {
  const fetchImpl = options?.fetchImpl ?? globalThis.fetch.bind(globalThis);
  const parsedShare = parseOneDriveShareUrl(shareUrl);

  // Step 1: Load share URL (SharePoint redirects to guestaccess.aspx when password-gated)
  const landingRes = await performFetch(
    fetchImpl,
    parsedShare.originalUrl,
    options?.proxyUrl,
    {
      method: "GET",
      redirect: "follow",
      signal: options?.signal,
    },
  );

  if (landingRes.status === 404) {
    throw new OneDriveUploadError(
      "OneDrive share link not found (404). Verify the folder URL.",
      "invalid_url",
      404,
    );
  }
  if (!landingRes.ok && landingRes.status !== 401 && landingRes.status !== 403) {
    throw new OneDriveUploadError(
      `OneDrive returned HTTP ${landingRes.status} when opening the share link.`,
      "auth_failed",
      landingRes.status,
    );
  }

  let pageHtml = await landingRes.text();
  const landingFinalUrl = landingRes.url || parsedShare.originalUrl;

  // Step 2: Detect ASP.NET WebForms password prompt (`txtPassword` / `btnSubmitPassword`)
  const needsPasswordForm =
    /txtPassword/i.test(pageHtml) || /btnSubmitPassword/i.test(pageHtml);

  if (needsPasswordForm) {
    if (!password) {
      throw new OneDriveUploadError(
        "This OneDrive folder requires a password.",
        "invalid_password",
      );
    }

    const hiddenFields = extractHiddenFormInputs(pageHtml);
    const formParams = new URLSearchParams();
    for (const [k, v] of Object.entries(hiddenFields)) {
      formParams.set(k, v);
    }
    formParams.set("__EVENTTARGET", "btnSubmitPassword");
    formParams.set("__EVENTARGUMENT", "");
    formParams.set("txtPassword", password);

    const postUrl = extractFormActionUrl(pageHtml, landingFinalUrl);
    const authRes = await performFetch(fetchImpl, postUrl, options?.proxyUrl, {
      method: "POST",
      redirect: "follow",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
      },
      body: formParams.toString(),
      signal: options?.signal,
    });

    pageHtml = await authRes.text();
    if (
      /txtPassword/i.test(pageHtml) &&
      (/incorrect|invalid|wrong|try again/i.test(pageHtml) ||
        !/"formDigestValue"/i.test(pageHtml))
    ) {
      throw new OneDriveUploadError(
        "OneDrive rejected the folder password. Check the password and try again.",
        "invalid_password",
        authRes.status,
      );
    }
  }

  const ctx = parseSharePointPageContext(pageHtml, parsedShare);
  if (!ctx.canAddItems) {
    throw new OneDriveUploadError(
      "This OneDrive share link is read-only. Ask the folder owner for an edit-enabled ('Can edit') link to create folders and upload photos.",
      "read_only_link",
      403,
    );
  }

  let formDigestValue = ctx.formDigestValue;
  let parentFolderServerRelativeUrl = ctx.parentFolderServerRelativeUrl;
  let useV2SharesApi = parsedShare.provider === "onedrive_consumer";

  // Fallback: query SharePoint contextinfo for digest if not embedded in HTML
  if (!formDigestValue && parsedShare.provider === "sharepoint") {
    const contextInfoRes = await performFetch(
      fetchImpl,
      `${ctx.webAbsoluteUrl}/_api/contextinfo`,
      options?.proxyUrl,
      {
        method: "POST",
        headers: {
          Accept: "application/json;odata=nometadata",
        },
        signal: options?.signal,
      },
    );
    if (contextInfoRes.ok) {
      const json = (await contextInfoRes.json()) as {
        FormDigestValue?: string;
        d?: { GetContextWebInformation?: { FormDigestValue?: string } };
      };
      formDigestValue =
        json.FormDigestValue ??
        json.d?.GetContextWebInformation?.FormDigestValue ??
        "";
    }
  }

  // Fallback: resolve shared driveItem metadata via v2.0 shares API when parent path wasn't in HTML
  if (!parentFolderServerRelativeUrl) {
    const apiBase =
      parsedShare.provider === "sharepoint"
        ? `${ctx.webAbsoluteUrl}/_api/v2.0/shares/${parsedShare.shareToken}/driveItem`
        : `https://api.onedrive.com/v1.0/shares/${parsedShare.shareToken}/driveItem`;
    const metaRes = await performFetch(fetchImpl, apiBase, options?.proxyUrl, {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      signal: options?.signal,
    });
    if (metaRes.ok) {
      const item = (await metaRes.json()) as {
        webUrl?: string;
        name?: string;
      };
      if (item.webUrl) {
        try {
          parentFolderServerRelativeUrl = decodeURIComponent(
            new URL(item.webUrl).pathname,
          );
        } catch {
          parentFolderServerRelativeUrl = item.name ? `/${item.name}` : "";
        }
      }
      useV2SharesApi = true;
    }
  }

  if (!formDigestValue && !useV2SharesApi) {
    throw new OneDriveUploadError(
      "Unable to establish an upload session with OneDrive. Verify the link has edit permissions.",
      "auth_failed",
    );
  }

  return {
    parsedShare,
    webAbsoluteUrl: ctx.webAbsoluteUrl,
    parentFolderServerRelativeUrl: (parentFolderServerRelativeUrl ?? "").replace(
      /\/+$/,
      "",
    ),
    formDigestValue,
    canAddItems: ctx.canAddItems,
    useV2SharesApi,
  };
}

function escapeODataLiteral(value: string): string {
  return value.replace(/'/g, "''");
}

/**
 * Creates a new subfolder inside the authenticated OneDrive / SharePoint parent folder.
 */
export async function createOneDriveSubfolder(
  session: OneDriveSessionContext,
  rawFolderName: string,
  options?: {
    proxyUrl?: string;
    signal?: AbortSignal;
    fetchImpl?: typeof fetch;
  },
): Promise<{
  folderName: string;
  folderServerRelativeUrl: string;
  folderWebUrl: string;
}> {
  const fetchImpl = options?.fetchImpl ?? globalThis.fetch.bind(globalThis);
  const folderName = sanitizeOneDriveFolderName(rawFolderName);
  if (!folderName) {
    throw new OneDriveUploadError(
      "Enter a valid folder name for the new OneDrive folder.",
      "invalid_folder_name",
    );
  }

  if (session.useV2SharesApi) {
    const endpoint =
      session.parsedShare.provider === "sharepoint"
        ? `${session.webAbsoluteUrl}/_api/v2.0/shares/${session.parsedShare.shareToken}/driveItem/children`
        : `https://api.onedrive.com/v1.0/shares/${session.parsedShare.shareToken}/driveItem/children`;

    const res = await performFetch(fetchImpl, endpoint, options?.proxyUrl, {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
        ...(session.formDigestValue
          ? { "X-RequestDigest": session.formDigestValue }
          : {}),
      },
      body: JSON.stringify({
        name: folderName,
        folder: {},
        "@microsoft.graph.conflictBehavior": "rename",
      }),
      signal: options?.signal,
    });

    if (res.status === 401 || res.status === 403) {
      throw new OneDriveUploadError(
        "Permission denied when creating the OneDrive folder. Verify this share link allows editing.",
        "read_only_link",
        res.status,
      );
    }
    if (!res.ok) {
      throw new OneDriveUploadError(
        `OneDrive could not create folder "${folderName}" (HTTP ${res.status}).`,
        "folder_create_failed",
        res.status,
      );
    }

    const created = (await res.json()) as {
      name?: string;
      webUrl?: string;
    };
    const finalName = created.name || folderName;
    const folderServerRelativeUrl = session.parentFolderServerRelativeUrl
      ? `${session.parentFolderServerRelativeUrl}/${finalName}`
      : `/${finalName}`;
    return {
      folderName: finalName,
      folderServerRelativeUrl,
      folderWebUrl:
        created.webUrl ||
        `${session.parsedShare.origin}${encodeURI(folderServerRelativeUrl)}`,
    };
  }

  const folderServerRelativeUrl = `${session.parentFolderServerRelativeUrl}/${folderName}`;
  const endpoint = `${session.webAbsoluteUrl}/_api/web/folders`;
  const res = await performFetch(fetchImpl, endpoint, options?.proxyUrl, {
    method: "POST",
    headers: {
      Accept: "application/json;odata=nometadata",
      "Content-Type": "application/json;odata=verbose",
      "X-RequestDigest": session.formDigestValue,
    },
    body: JSON.stringify({
      __metadata: { type: "SP.Folder" },
      ServerRelativeUrl: folderServerRelativeUrl,
    }),
    signal: options?.signal,
  });

  if (res.status === 401 || res.status === 403) {
    throw new OneDriveUploadError(
      "Permission denied when creating the OneDrive folder. Verify this share link allows editing.",
      "read_only_link",
      res.status,
    );
  }
  if (!res.ok) {
    throw new OneDriveUploadError(
      `OneDrive could not create folder "${folderName}" (HTTP ${res.status}).`,
      "folder_create_failed",
      res.status,
    );
  }

  return {
    folderName,
    folderServerRelativeUrl,
    folderWebUrl: `${session.parsedShare.origin}${encodeURI(folderServerRelativeUrl)}`,
  };
}

async function uploadSingleFileToOneDriveFolder(
  session: OneDriveSessionContext,
  folderName: string,
  folderServerRelativeUrl: string,
  fileName: string,
  bytes: Uint8Array,
  contentType: string,
  options?: {
    proxyUrl?: string;
    signal?: AbortSignal;
    fetchImpl?: typeof fetch;
  },
): Promise<void> {
  const fetchImpl = options?.fetchImpl ?? globalThis.fetch.bind(globalThis);
  const body =
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength &&
    bytes.buffer instanceof ArrayBuffer
      ? bytes
      : bytes.slice();

  if (session.useV2SharesApi) {
    const encodedPath = `${encodeURIComponent(folderName)}/${encodeURIComponent(fileName)}`;
    const endpoint =
      session.parsedShare.provider === "sharepoint"
        ? `${session.webAbsoluteUrl}/_api/v2.0/shares/${session.parsedShare.shareToken}/driveItem:/${encodedPath}:/content`
        : `https://api.onedrive.com/v1.0/shares/${session.parsedShare.shareToken}/driveItem:/${encodedPath}:/content`;

    const res = await performFetch(fetchImpl, endpoint, options?.proxyUrl, {
      method: "PUT",
      headers: {
        "Content-Type": contentType,
        ...(session.formDigestValue
          ? { "X-RequestDigest": session.formDigestValue }
          : {}),
      },
      body: body as unknown as BodyInit,
      signal: options?.signal,
    });
    if (!res.ok) {
      throw new OneDriveUploadError(
        `Failed to upload ${fileName} (HTTP ${res.status}).`,
        "upload_failed",
        res.status,
      );
    }
    return;
  }

  const escapedFolder = encodeURIComponent(
    escapeODataLiteral(folderServerRelativeUrl),
  );
  const escapedFile = encodeURIComponent(escapeODataLiteral(fileName));
  const endpoint = `${session.webAbsoluteUrl}/_api/web/GetFolderByServerRelativeUrl('${escapedFolder}')/Files/add(url='${escapedFile}',overwrite=true)`;

  const res = await performFetch(fetchImpl, endpoint, options?.proxyUrl, {
    method: "POST",
    headers: {
      Accept: "application/json;odata=nometadata",
      "Content-Type": contentType,
      "X-RequestDigest": session.formDigestValue,
    },
    body: body as unknown as BodyInit,
    signal: options?.signal,
  });

  if (res.status === 401 || res.status === 403) {
    throw new OneDriveUploadError(
      "Permission denied while uploading photos. Verify the OneDrive link has edit permissions.",
      "read_only_link",
      res.status,
    );
  }
  if (!res.ok) {
    throw new OneDriveUploadError(
      `Failed to upload ${fileName} (HTTP ${res.status}).`,
      "upload_failed",
      res.status,
    );
  }
}

/**
 * Authenticates to a password-protected OneDrive/SharePoint folder, creates a new subfolder,
 * and uploads the selected game photos (optionally with embedded XMP tags & CSV manifest).
 */
export async function uploadPhotosToOneDrive(
  params: UploadPhotosToOneDriveParams,
): Promise<OneDriveUploadSummary> {
  const {
    photos,
    assetMap,
    sourceDirHandle = null,
    getFallbackPreviewBlob,
    options,
    signal,
    fetchImpl,
    onProgress,
  } = params;

  const targetPhotos = selectPhotosForExportScope(photos, options.exportScope);
  const total = targetPhotos.length;

  onProgress?.({
    phase: "authenticating",
    completed: 0,
    total,
    currentFile: "Connecting to OneDrive…",
  });

  const session = await authenticateOneDriveShare(
    options.shareUrl,
    options.password,
    {
      proxyUrl: options.proxyUrl,
      signal,
      fetchImpl,
    },
  );

  onProgress?.({
    phase: "creating_folder",
    completed: 0,
    total,
    currentFile: `Creating folder "${sanitizeOneDriveFolderName(options.folderName)}"…`,
  });

  const createdFolder = await createOneDriveSubfolder(
    session,
    options.folderName,
    {
      proxyUrl: options.proxyUrl,
      signal,
      fetchImpl,
    },
  );

  let uploadedPhotos = 0;
  let skippedPhotos = 0;
  let failedPhotos = 0;
  let totalBytes = 0;
  const errors: string[] = [];

  for (let i = 0; i < targetPhotos.length; i += 1) {
    if (signal?.aborted) {
      throw new OneDriveUploadError("Upload cancelled.", "aborted");
    }

    const photo = targetPhotos[i]!;
    const asset = assetMap.get(photo.id);
    const uploadName = options.renameWithRankAndPlayer
      ? formatFinderFileName(photo, ".jpg", "rank_first")
      : photo.fileName.toLowerCase().endsWith(".jpg") ||
          photo.fileName.toLowerCase().endsWith(".jpeg")
        ? photo.fileName
        : `${photo.stemKey}.jpg`;

    onProgress?.({
      phase: "uploading",
      completed: i,
      total,
      currentFile: uploadName,
    });

    try {
      const { bytes } = await resolveSourceJpegBytesAndMeta(
        photo,
        asset,
        sourceDirHandle,
        getFallbackPreviewBlob,
      );
      if (!bytes || bytes.byteLength === 0) {
        skippedPhotos += 1;
        errors.push(`Skipped ${photo.fileName}: source JPEG unavailable.`);
        continue;
      }

      const payload = options.embedXmpInJpeg
        ? injectXmpIntoJpeg(bytes, generateXmpPacket(photo))
        : bytes;

      await uploadSingleFileToOneDriveFolder(
        session,
        createdFolder.folderName,
        createdFolder.folderServerRelativeUrl,
        uploadName,
        payload,
        "image/jpeg",
        {
          proxyUrl: options.proxyUrl,
          signal,
          fetchImpl,
        },
      );

      uploadedPhotos += 1;
      totalBytes += payload.byteLength;
    } catch (error) {
      if (error instanceof OneDriveUploadError && error.code === "aborted") {
        throw error;
      }
      if (
        error instanceof OneDriveUploadError &&
        error.code === "read_only_link"
      ) {
        throw error;
      }
      failedPhotos += 1;
      const msg = error instanceof Error ? error.message : String(error);
      errors.push(`${uploadName}: ${msg}`);
    }
  }

  let manifestUploaded = false;
  if (options.writeCsvManifest && !signal?.aborted) {
    onProgress?.({
      phase: "manifest",
      completed: total,
      total,
      currentFile: "hockey-pic-results.csv",
    });
    try {
      const csvBytes = new TextEncoder().encode(generateResultsCsv(photos));
      await uploadSingleFileToOneDriveFolder(
        session,
        createdFolder.folderName,
        createdFolder.folderServerRelativeUrl,
        "hockey-pic-results.csv",
        csvBytes,
        "text/csv; charset=utf-8",
        {
          proxyUrl: options.proxyUrl,
          signal,
          fetchImpl,
        },
      );
      manifestUploaded = true;
      totalBytes += csvBytes.byteLength;
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      errors.push(`hockey-pic-results.csv: ${msg}`);
    }
  }

  onProgress?.({
    phase: "uploading",
    completed: total,
    total,
    currentFile: createdFolder.folderName,
  });

  return {
    folderName: createdFolder.folderName,
    folderServerRelativeUrl: createdFolder.folderServerRelativeUrl,
    folderWebUrl: createdFolder.folderWebUrl,
    uploadedPhotos,
    skippedPhotos,
    failedPhotos,
    totalBytes,
    manifestUploaded,
    errors,
  };
}
