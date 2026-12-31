import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  assignBurstGroupIds,
  buildDirectoryScopedPhotoId,
  detectGameSessions,
  dHashHammingDistance,
  isValidCanonPhotoCandidate,
  pickDefaultGameSession,
  type ScannedPhotoEntry,
} from "../src/pipeline/gameSessions";

describe("Canon EOS_DIGITAL game session & burst clustering", () => {
  it("rejects macOS AppleDouble ._ files, hidden files, and .CTG catalogs", () => {
    expect(isValidCanonPhotoCandidate("._0Q2A7934.JPG", 4096)).toBe(false);
    expect(isValidCanonPhotoCandidate("DCIM/100EOS7D/._0Q2A7934.JPG", 4096)).toBe(
      false,
    );
    expect(isValidCanonPhotoCandidate(".DS_Store", 8192)).toBe(false);
    expect(isValidCanonPhotoCandidate("M2100.CTG", 65536)).toBe(false);
    expect(isValidCanonPhotoCandidate("0Q2A7930.JPG", 5_400_000)).toBe(true);
    expect(isValidCanonPhotoCandidate("IMG_1024.CR3", 24_000_000)).toBe(true);
  });

  it("prevents ID collisions across Canon 9999 -> 0001 folder rollovers", () => {
    const idA = buildDirectoryScopedPhotoId("DCIM/101EOS7D/0Q2A0001.JPG");
    const idB = buildDirectoryScopedPhotoId("DCIM/102EOS7D/0Q2A0001.JPG");
    expect(idA).toBe("DCIM/101EOS7D/0Q2A0001");
    expect(idB).toBe("DCIM/102EOS7D/0Q2A0001");
    expect(idA).not.toBe(idB);
  });

  it("clusters multi-folder Canon rollovers into distinct games by time gap", () => {
    const game1Start = Date.parse("2026-11-15T05:38:45Z");
    const game2Start = Date.parse("2026-11-15T22:12:55Z");
    const entries: ScannedPhotoEntry[] = [
      {
        id: "DCIM/100EOS7D/0Q2A9999",
        fileName: "0Q2A9999.JPG",
        relativePath: "DCIM/100EOS7D/0Q2A9999.JPG",
        lastModified: game1Start,
        sizeBytes: 5_400_000,
      },
      {
        id: "DCIM/101EOS7D/0Q2A0001",
        fileName: "0Q2A0001.JPG",
        relativePath: "DCIM/101EOS7D/0Q2A0001.JPG",
        lastModified: game1Start + 1000,
        sizeBytes: 5_500_000,
      },
      // AppleDouble noise with later timestamp should be ignored
      {
        id: "DCIM/100EOS7D/._0Q2A9999",
        fileName: "._0Q2A9999.JPG",
        relativePath: "DCIM/100EOS7D/._0Q2A9999.JPG",
        lastModified: game2Start + 86_400_000,
        sizeBytes: 4096,
      },
      {
        id: "DCIM/101EOS7D/0Q2A7038",
        fileName: "0Q2A7038.JPG",
        relativePath: "DCIM/101EOS7D/0Q2A7038.JPG",
        lastModified: game2Start,
        sizeBytes: 5_800_000,
      },
      {
        id: "DCIM/102EOS7D/0Q2A0001",
        fileName: "0Q2A0001.JPG",
        relativePath: "DCIM/102EOS7D/0Q2A0001.JPG",
        lastModified: game2Start + 120_000,
        sizeBytes: 5_900_000,
      },
    ];

    const sessions = detectGameSessions(entries);
    expect(sessions).toHaveLength(2);
    expect(sessions[0].photoCount).toBe(2);
    expect(sessions[0].firstRelativePath).toBe("DCIM/100EOS7D/0Q2A9999.JPG");
    expect(sessions[0].lastRelativePath).toBe("DCIM/101EOS7D/0Q2A0001.JPG");
    expect(sessions[1].photoCount).toBe(2);
    expect(sessions[1].firstRelativePath).toBe("DCIM/101EOS7D/0Q2A7038.JPG");
    expect(sessions[1].lastRelativePath).toBe("DCIM/102EOS7D/0Q2A0001.JPG");
  });

  it("splits bursts when dHash diverges even within the same second", () => {
    expect(dHashHammingDistance("0000000000000000", "000000000000000f")).toBe(4);
    const map = assignBurstGroupIds([
      {
        id: "1",
        captureTimeMs: 1000,
        relativePath: "100EOS7D/0Q2A0001.JPG",
        dHashHex: "0f0f0f0f0f0f0f0f",
      },
      {
        id: "2",
        captureTimeMs: 1100,
        relativePath: "100EOS7D/0Q2A0002.JPG",
        dHashHex: "0f0f0f0f0f0f0f0e",
      },
      {
        id: "3",
        captureTimeMs: 1200,
        relativePath: "100EOS7D/0Q2A0003.JPG",
        dHashHex: "f0f0f0f0f0f0f0f0", // camera panned to totally different scene
      },
    ]);
    expect(map.get("1")?.burstGroupId).toBe(map.get("2")?.burstGroupId);
    expect(map.get("2")?.burstSize).toBe(2);
    expect(map.get("3")?.burstGroupId).not.toBe(map.get("1")?.burstGroupId);
  });

  it("cleanly detects the real games on /Volumes/EOS_DIGITAL/DCIM when mounted", () => {
    const dcimRoot = "/Volumes/EOS_DIGITAL/DCIM";
    if (!fs.existsSync(dcimRoot)) {
      return; // Skip gracefully in CI / unmounted environments
    }
    const entries: ScannedPhotoEntry[] = [];
    for (const sub of fs.readdirSync(dcimRoot)) {
      if (sub.startsWith(".")) continue;
      const subDir = path.join(dcimRoot, sub);
      if (!fs.statSync(subDir).isDirectory()) continue;
      for (const name of fs.readdirSync(subDir)) {
        const full = path.join(subDir, name);
        const st = fs.statSync(full);
        if (!st.isFile()) continue;
        const rel = `DCIM/${sub}/${name}`;
        entries.push({
          id: buildDirectoryScopedPhotoId(rel),
          fileName: name,
          relativePath: rel,
          lastModified: st.mtimeMs,
          sizeBytes: st.size,
        });
      }
    }
    const expectedCleanCount = entries.filter((e) =>
      isValidCanonPhotoCandidate(e.fileName, e.sizeBytes),
    ).length;
    const sessions = detectGameSessions(entries);
    expect(sessions.length).toBeGreaterThanOrEqual(1);
    // Zero AppleDouble stubs or .CTG catalog files leaked into detected sessions
    const totalClean = sessions.reduce((acc, s) => acc + s.photoCount, 0);
    expect(totalClean).toBe(expectedCleanCount);
    expect(totalClean).toBeGreaterThan(0);
    for (const s of sessions) {
      expect(s.photoCount).toBeGreaterThan(0);
      expect(s.startTimeMs).toBeLessThanOrEqual(s.endTimeMs);
      expect(s.firstRelativePath.includes("/._")).toBe(false);
      expect(s.lastRelativePath.includes("/._")).toBe(false);
    }
    const chosen = pickDefaultGameSession(sessions);
    expect(chosen).not.toBeNull();
    expect(chosen!.photoCount).toBeGreaterThan(0);
  });
});
