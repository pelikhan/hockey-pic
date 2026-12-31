import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearOneDriveVault,
  decryptOneDriveCredentials,
  encryptOneDriveCredentials,
  isValidNumericPin,
  loadEncryptedOneDriveVaultRecord,
  ONEDRIVE_VAULT_STORAGE_KEY,
  PinVaultError,
  saveEncryptedOneDriveVault,
  unlockOneDriveVault,
} from "../src/lib/pinVault";
import {
  authenticateOneDriveShare,
  buildDefaultOneDriveFolderName,
  buildProxiedUrl,
  encodeOneDriveShareToken,
  OneDriveUploadError,
  parseOneDriveShareUrl,
  sanitizeOneDriveFolderName,
  uploadPhotosToOneDrive,
} from "../src/lib/onedriveUpload";
import { scopedStorageKey } from "../src/lib/storage";
import type { DiscoveredAsset, PhotoRecord } from "../src/types";

function makeMinimalJpegBytes(): Uint8Array {
  return new Uint8Array([
    0xff, 0xd8,
    0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
    0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0x55, 0xaa,
    0xff, 0xd9,
  ]);
}

function makeSelectedPhoto(id: string, fileName: string, rank: number): PhotoRecord {
  return {
    id,
    sessionId: "sess-1",
    stemKey: fileName.replace(/\.[^.]+$/, ""),
    fileName,
    rawFileName: null,
    relativePath: fileName,
    fingerprint: `fp-${id}`,
    fileSize: 2048,
    lastModified: 1_750_000_000_000,
    stageStatus: "layer3_scored",
    burstId: `burst-${id}`,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs: 1_750_000_000_000,
      exposureTimeSec: 1 / 1000,
      shutterLabel: "1/1000",
      fNumber: 2.8,
      iso: 2500,
      focalLengthMm: 135,
      orientation: 1,
      cameraModel: "Canon EOS 7D Mark II",
      width: 5472,
      height: 3648,
    },
    layer1: {
      width: 768,
      height: 512,
      sharpnessScore: 84,
      globalSharpnessScore: 60,
      backgroundBlurRatio: 3.8,
      opticalMotionScore: 62,
      exposureScore: 95,
      technicalQuality: 85,
      dHashHex: "abcdef0123456789",
      dominantSwatchHex: "#1b2d59",
      isBlurry: false,
    },
    layer2: {
      playerCount: 2,
      primarySubjectBox: { x1: 0.25, y1: 0.14, x2: 0.7, y2: 0.88 },
      jerseyCropBox: { x1: 0.3, y1: 0.25, x2: 0.65, y2: 0.58 },
      eyeFocusBox: { x1: 0.4, y1: 0.16, x2: 0.55, y2: 0.24 },
      primaryKeypoints: null,
      faceEyeScore: 86,
      eyesVisible: true,
      faceOrientation: "frontal",
      poseMovementScore: 64,
      framingType: "whole_body",
      framingScore: 94,
    },
    layer3: null,
    matchedPlayers: [
      {
        team: "Sno-King Jr. Thunderbirds 14UAA",
        jerseyNumber: "14",
        playerName: "Maya Chen",
        confidence: 0.95,
        isTargetTeam: true,
        isPrimary: true,
      },
    ],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    starRating: 5,
    sharpnessSubScore: 88,
    faceEyeSubScore: 90,
    movementSubScore: 63,
    framingSubScore: 97,
    editorialSubScore: 81,
    finalScore: 86,
    globalRank: rank,
    selectedForGame: true,
    selectionRank: rank,
    selectionReason: "top_ranked",
  };
}

describe("pinVault — Numeric-PIN AES-GCM localStorage encryption", () => {
  const store = new Map<string, string>();
  const mockLocalStorage = {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, value);
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
    clear: () => store.clear(),
  };

  beforeEach(() => {
    store.clear();
    vi.stubGlobal("localStorage", mockLocalStorage);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("validates 4–8 digit numeric PINs only", () => {
    expect(isValidNumericPin("1234")).toBe(true);
    expect(isValidNumericPin("00421988")).toBe(true);
    expect(isValidNumericPin("123")).toBe(false);
    expect(isValidNumericPin("123456789")).toBe(false);
    expect(isValidNumericPin("12ab")).toBe(false);
    expect(isValidNumericPin("")).toBe(false);
  });

  it("encrypts and decrypts OneDrive URL + password with PBKDF2-SHA256 + AES-GCM without leaking plaintext", async () => {
    const creds = {
      url: "https://example-my.sharepoint.com/:f:/g/personal/coach_example_org/EgFAKE_SHARE_TOKEN_99?e=abc",
      password: "FakeSharePassword42!",
      proxyUrl: "https://relay.example.workers.dev/?url=",
    };

    const rec1 = await encryptOneDriveCredentials(creds, "2627");
    const rec2 = await encryptOneDriveCredentials(creds, "2627");

    // Distinct random salt + IV on every encryption
    expect(rec1.saltB64).not.toBe(rec2.saltB64);
    expect(rec1.ivB64).not.toBe(rec2.ivB64);
    expect(rec1.hintHost).toBe("example-my.sharepoint.com");

    // Plaintext token & password must never appear in the stored envelope
    const serialized = JSON.stringify(rec1);
    expect(serialized).not.toContain("EgFAKE_SHARE_TOKEN_99");
    expect(serialized).not.toContain("FakeSharePassword42!");
    expect(serialized).not.toContain("relay.example.workers.dev");

    const decrypted = await decryptOneDriveCredentials(rec1, "2627");
    expect(decrypted).toEqual(creds);

    await expect(decryptOneDriveCredentials(rec1, "9999")).rejects.toThrow(
      PinVaultError,
    );
    await expect(decryptOneDriveCredentials(rec1, "9999")).rejects.toMatchObject({
      code: "wrong_pin",
    });
  });

  it("saves, loads, unlocks, and clears encrypted credentials in repo-scoped localStorage", async () => {
    const creds = {
      url: "https://example-my.sharepoint.com/:f:/g/personal/coach_example_org/EgTEST123",
      password: "TestFolderPass99",
    };

    expect(loadEncryptedOneDriveVaultRecord()).toBeNull();
    await saveEncryptedOneDriveVault(creds, "4815");

    const rawStored = store.get(scopedStorageKey(ONEDRIVE_VAULT_STORAGE_KEY));
    expect(rawStored).toBeDefined();
    expect(rawStored).not.toContain("TestFolderPass99");
    expect(rawStored).not.toContain("EgTEST123");

    const record = loadEncryptedOneDriveVaultRecord();
    expect(record?.hintHost).toBe("example-my.sharepoint.com");

    const unlocked = await unlockOneDriveVault("4815");
    expect(unlocked).toEqual(creds);

    clearOneDriveVault();
    expect(loadEncryptedOneDriveVaultRecord()).toBeNull();
  });
});

describe("onedriveUpload — URL parsing, SharePoint password auth, folder creation & photo upload", () => {
  const sampleShareUrl =
    "https://example-my.sharepoint.com/:f:/g/personal/coach_example_org/EgFAKE_EDIT_TOKEN?e=xyz";

  it("parses SharePoint & OneDrive share URLs, encodes tokens, sanitizes folder names, and builds proxy URLs", () => {
    const sp = parseOneDriveShareUrl(sampleShareUrl);
    expect(sp.provider).toBe("sharepoint");
    expect(sp.origin).toBe("https://example-my.sharepoint.com");
    expect(sp.sitePath).toBe("/personal/coach_example_org");
    expect(sp.shareToken).toBe(encodeOneDriveShareToken(sampleShareUrl));
    expect(sp.shareToken.startsWith("u!")).toBe(true);

    const consumer = parseOneDriveShareUrl("https://1drv.ms/f/s!FakeConsumerToken");
    expect(consumer.provider).toBe("onedrive_consumer");

    expect(() => parseOneDriveShareUrl("https://not-onedrive.example.com/folder")).toThrow(
      OneDriveUploadError,
    );

    expect(sanitizeOneDriveFolderName('  Game 1: "Thunderbirds" / Oct?  ')).toBe(
      "Game 1- -Thunderbirds- - Oct-",
    );
    expect(
      buildDefaultOneDriveFolderName("Game 3 vs Kraken", new Date(2026, 9, 18)),
    ).toBe("2026-10-18 Game 3 vs Kraken");
    expect(
      buildProxiedUrl("https://a.sharepoint.com/x?a=1", "https://relay.dev/?url="),
    ).toBe("https://relay.dev/?url=https%3A%2F%2Fa.sharepoint.com%2Fx%3Fa%3D1");
    expect(
      buildProxiedUrl("https://a.sharepoint.com/x", "https://relay.dev/fwd/{url}"),
    ).toBe("https://relay.dev/fwd/https%3A%2F%2Fa.sharepoint.com%2Fx");
  });

  it("authenticates password-protected SharePoint link, creates a new subfolder, uploads XMP-tagged JPEGs + CSV manifest", async () => {
    const requests: Array<{ url: string; method: string; body?: BodyInit | null; headers?: HeadersInit }> = [];

    const mockFetch: typeof fetch = vi.fn(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const method = init?.method ?? "GET";
      requests.push({ url, method, body: init?.body, headers: init?.headers });

      // 1. Initial GET redirects to password prompt
      if (method === "GET" && url === sampleShareUrl) {
        return new Response(
          `<form action="/personal/coach_example_org/_layouts/15/guestaccess.aspx?share=EgFAKE">
             <input type="hidden" name="__VIEWSTATE" value="VS_TOKEN" />
             <input type="hidden" name="__EVENTVALIDATION" value="EV_TOKEN" />
             <input type="password" name="txtPassword" />
             <button id="btnSubmitPassword">Verify</button>
           </form>`,
          { status: 200, headers: { "Content-Type": "text/html" } },
        );
      }

      // 2. Password POST returns authenticated OneDrive page with edit permissions (Low & 0x2 !== 0)
      if (method === "POST" && url.includes("guestaccess.aspx")) {
        const bodyText = String(init?.body ?? "");
        expect(bodyText).toContain("__EVENTTARGET=btnSubmitPassword");
        expect(bodyText).toContain("txtPassword=TestPass26");
        expect(bodyText).toContain("__VIEWSTATE=VS_TOKEN");
        return new Response(
          `<script>
            var ctx = {
              "formDigestValue":"0xDIGEST_TOKEN,17 Apr 2026",
              "webAbsoluteUrl":"https://example-my.sharepoint.com/personal/coach_example_org",
              "ListUrl":"/personal/coach_example_org/Documents/Team Photos",
              "listPermsMask":{"High":48,"Low":69635}
            };
          </script>`,
          { status: 200, headers: { "Content-Type": "text/html" } },
        );
      }

      // 3. Create subfolder via _api/web/folders
      if (method === "POST" && url.endsWith("/_api/web/folders")) {
        const payload = JSON.parse(String(init?.body ?? "{}")) as {
          ServerRelativeUrl: string;
        };
        expect(payload.ServerRelativeUrl).toBe(
          "/personal/coach_example_org/Documents/Team Photos/Game 4 Picks",
        );
        return new Response(JSON.stringify({ Name: "Game 4 Picks" }), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        });
      }

      // 4. File uploads via Files/add
      if (method === "POST" && url.includes("/Files/add(")) {
        return new Response(JSON.stringify({ Name: "uploaded" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }

      return new Response("Not Found", { status: 404 });
    });

    const photo = makeSelectedPhoto("p1", "0Q2A1001.JPG", 1);
    const jpegBytes = makeMinimalJpegBytes();
    const asset: DiscoveredAsset = {
      id: "p1",
      stemKey: "0Q2A1001",
      fileName: "0Q2A1001.JPG",
      relativePath: "0Q2A1001.JPG",
      primaryFile: new File([jpegBytes.slice().buffer], "0Q2A1001.JPG", {
        type: "image/jpeg",
      }),
      fileSize: jpegBytes.byteLength,
      lastModified: 1_750_000_000_000,
    };

    const progressEvents: string[] = [];
    const summary = await uploadPhotosToOneDrive({
      photos: [photo],
      assetMap: new Map([["p1", asset]]),
      options: {
        shareUrl: sampleShareUrl,
        password: "TestPass26",
        folderName: "Game 4 Picks",
        exportScope: "selected_only",
        embedXmpInJpeg: true,
        renameWithRankAndPlayer: true,
        writeCsvManifest: true,
      },
      fetchImpl: mockFetch,
      onProgress: (p) => progressEvents.push(`${p.phase}:${p.completed}/${p.total}`),
    });

    expect(summary.folderName).toBe("Game 4 Picks");
    expect(summary.uploadedPhotos).toBe(1);
    expect(summary.skippedPhotos).toBe(0);
    expect(summary.failedPhotos).toBe(0);
    expect(summary.manifestUploaded).toBe(true);
    expect(summary.errors).toEqual([]);
    expect(progressEvents.some((e) => e.startsWith("authenticating:"))).toBe(true);
    expect(progressEvents.some((e) => e.startsWith("creating_folder:"))).toBe(true);

    // Verify uploaded JPEG received embedded XMP metadata
    const jpegUploadReq = requests.find(
      (r) => r.url.includes("/Files/add(") && r.url.includes(".jpg"),
    );
    expect(jpegUploadReq).toBeDefined();
    expect(jpegUploadReq!.url).toContain("R0001_S86");
    const uploadedBytes = jpegUploadReq!.body as Uint8Array;
    const uploadedText = new TextDecoder("latin1").decode(uploadedBytes);
    expect(uploadedText).toContain("http://ns.adobe.com/xap/1.0/");
    expect(uploadedText).toContain("Maya Chen");
  });

  it("rejects read-only share links, wrong passwords, and surfaces clear CORS diagnostics", async () => {
    // 1. Read-only link (Low: 69632 -> AddListItems bit 0x2 is 0)
    const readOnlyFetch: typeof fetch = vi.fn(async () =>
      new Response(
        `<script>var x={"formDigestValue":"0xD","webAbsoluteUrl":"https://example-my.sharepoint.com/personal/coach_example_org","ListUrl":"/personal/coach_example_org/Documents/Team","listPermsMask":{"High":48,"Low":69632}};</script>`,
        { status: 200 },
      ),
    );
    await expect(
      authenticateOneDriveShare(sampleShareUrl, "pw", { fetchImpl: readOnlyFetch }),
    ).rejects.toMatchObject({ code: "read_only_link" });

    // 2. Wrong password returns password page with error message
    let callIdx = 0;
    const wrongPwFetch: typeof fetch = vi.fn(async () => {
      callIdx += 1;
      if (callIdx === 1) {
        return new Response(`<input name="txtPassword" /><input name="__VIEWSTATE" value="1" />`, { status: 200 });
      }
      return new Response(`<input name="txtPassword" /><div>The password you entered is incorrect.</div>`, { status: 200 });
    });
    await expect(
      authenticateOneDriveShare(sampleShareUrl, "WrongPass", { fetchImpl: wrongPwFetch }),
    ).rejects.toMatchObject({ code: "invalid_password" });

    // 3. Browser CORS TypeError maps to actionable cors_blocked code
    const corsFetch: typeof fetch = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    await expect(
      authenticateOneDriveShare(sampleShareUrl, "TestPass26", { fetchImpl: corsFetch }),
    ).rejects.toMatchObject({ code: "cors_blocked" });
  });
});
