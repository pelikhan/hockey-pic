import { describe, expect, it } from "vitest";
import {
  buildRepoIndexedDbName,
  buildRepoLocalStorageKey,
  resolveRepoStorageNamespace,
} from "../src/pipeline/storageNamespace";

describe("GitHub Pages shared-origin storage namespacing", () => {
  it("isolates IndexedDB and localStorage keys per repo on <owner>.github.io", () => {
    const hockeyLoc = {
      hostname: "pelikhan.github.io",
      pathname: "/hockey-pic/",
    };
    const otherRepoLoc = {
      hostname: "pelikhan.github.io",
      pathname: "/cracktro/index.html",
    };

    expect(resolveRepoStorageNamespace(hockeyLoc)).toBe("pelikhan__hockey-pic");
    expect(resolveRepoStorageNamespace(otherRepoLoc)).toBe("pelikhan__cracktro");

    const hockeyDb = buildRepoIndexedDbName("studio-v1", hockeyLoc);
    const otherDb = buildRepoIndexedDbName("studio-v1", otherRepoLoc);

    expect(hockeyDb).toBe("pelikhan__hockey-pic:idb:studio-v1");
    expect(otherDb).toBe("pelikhan__cracktro:idb:studio-v1");
    expect(hockeyDb).not.toBe(otherDb);

    expect(buildRepoLocalStorageKey("weights", hockeyLoc)).toBe(
      "pelikhan__hockey-pic:ls:weights",
    );
  });

  it("falls back cleanly to hockey-pic on root localhost dev/preview servers", () => {
    const localRoot = {
      hostname: "localhost",
      pathname: "/index.html",
    };
    expect(resolveRepoStorageNamespace(localRoot)).toBe("hockey-pic");
    expect(buildRepoIndexedDbName("studio-v1", localRoot)).toBe(
      "hockey-pic:idb:studio-v1",
    );
  });
});
