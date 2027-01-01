import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const repoRoot = path.resolve(import.meta.dirname, "..");
const workflowsDir = path.join(repoRoot, ".github", "workflows");

function readRepoFile(...segments: string[]): string {
  return fs.readFileSync(path.join(repoRoot, ...segments), "utf8");
}

describe("GitHub Actions CI, Pages deployment, and test-tier config", () => {
  const workflowFiles = ["ci.yml", "deploy-pages.yml", "florence-browser.yml"] as const;

  it("pins every GitHub Action to a full 40-char commit SHA with version comments", () => {
    const usesRegex = /^\s*-?\s*uses:\s*([^\s#]+)(?:\s+#\s*(\S+))?/gm;

    for (const file of workflowFiles) {
      const content = readRepoFile(".github", "workflows", file);
      const matches = [...content.matchAll(usesRegex)];
      expect(matches.length, `${file} should use pinned actions`).toBeGreaterThan(0);

      for (const [, actionRef, versionComment] of matches) {
        expect(
          actionRef,
          `${file}: ${actionRef} must be pinned to a 40-hex commit SHA`,
        ).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}$/);
        expect(
          versionComment,
          `${file}: ${actionRef} should include a version comment`,
        ).toMatch(/^v\d+/);
      }
    }
  });

  it("enforces persist-credentials: false on every checkout and avoids template injection in run blocks", () => {
    for (const file of workflowFiles) {
      const content = readRepoFile(".github", "workflows", file);

      const checkoutBlocks = content.split(/(?=\buses:\s*actions\/checkout@)/).slice(1);
      expect(checkoutBlocks.length, `${file} should have at least one checkout`).toBeGreaterThan(0);
      for (const block of checkoutBlocks) {
        const stepChunk = block.split(/\n\s+-\s+name:/)[0];
        expect(stepChunk, `${file} checkout step must disable credential persistence`).toMatch(
          /persist-credentials:\s*false/,
        );
      }

      const runLines = content
        .split("\n")
        .filter((line) => /^\s*run:\s*/.test(line));
      for (const line of runLines) {
        expect(line, `${file} must not interpolate expressions inside run:`).not.toContain("${{");
      }
    }
  });

  it("uses least-privilege top-level permissions: {} and restricts Pages write scopes to deploy job", () => {
    const ci = readRepoFile(".github", "workflows", "ci.yml");
    const deploy = readRepoFile(".github", "workflows", "deploy-pages.yml");

    expect(ci).toMatch(/^permissions:\s*\{\}\s*$/m);
    expect(ci).not.toMatch(/pages:\s*write/);
    expect(ci).not.toMatch(/id-token:\s*write/);
    expect(ci).toMatch(/cancel-in-progress:\s*true/);
    expect(ci).toContain("npm run lint");
    expect(ci).toContain("npm run typecheck");
    expect(ci).toContain("npm run test:fast");
    expect(ci).toContain("npm run build");

    expect(deploy).toMatch(/^permissions:\s*\{\}\s*$/m);
    const [buildSection, deploySection] = deploy.split(/\n {2}deploy:\n/);
    expect(buildSection).toBeDefined();
    expect(deploySection).toBeDefined();

    expect(buildSection).not.toMatch(/pages:\s*write/);
    expect(buildSection).not.toMatch(/id-token:\s*write/);
    expect(buildSection).toContain("npm run lint");
    expect(buildSection).toContain("npm run typecheck");
    expect(buildSection).toContain("npm run test:full");
    expect(buildSection).toContain("npm run build");
    expect(buildSection).toContain("actions/upload-pages-artifact@");
    expect(buildSection).toMatch(/path:\s*\.\/dist/);

    expect(deploySection).toMatch(/needs:\s*build/);
    expect(deploySection).toMatch(/pages:\s*write/);
    expect(deploySection).toMatch(/id-token:\s*write/);
    expect(deploySection).toMatch(/name:\s*github-pages/);
    expect(deploySection).toContain("actions/deploy-pages@");
  });

  it("configures fast PR test tier separately from the full test suite", () => {
    const pkg = JSON.parse(readRepoFile("package.json")) as {
      scripts: Record<string, string>;
    };

    expect(pkg.scripts.lint).toContain("eslint");
    expect(pkg.scripts.typecheck).toContain("tsc --noEmit");
    expect(pkg.scripts["test:fast"]).toContain("HOCKEY_PIC_FAST_TESTS=1");
    expect(pkg.scripts["test:fast"]).toContain("vitest.fast.config.ts");
    expect(pkg.scripts["test:full"]).toBe("vitest run");
    expect(pkg.scripts.test).toBe("vitest run");

    const fastCfg = readRepoFile("vitest.fast.config.ts");
    expect(fastCfg).toContain("*.integration.test.");
    expect(fastCfg).toContain("*.full.test.");
    expect(fastCfg).toContain("tests/pipelineIntegration.test.ts");
    expect(fastCfg).toContain('HOCKEY_PIC_FAST_TESTS: "1"');
  });

  it("contains only expected workflow files under .github/workflows", () => {
    const files = fs.readdirSync(workflowsDir).sort();
    expect(files).toEqual(workflowFiles);
  });
});
