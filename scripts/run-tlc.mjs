#!/usr/bin/env node
/**
 * Runs TLC (TLA+ model checker) against `specs/tla/BackgroundJobStateMachine.tla`.
 * Checks both the full safety state space (including crashes, pauses, cancels,
 * and SD card removal/reinsertion) and the fair-progress liveness property.
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const tlaDir = path.join(repoRoot, "specs", "tla");
const cacheDir = path.join(repoRoot, ".cache");
const jarPath = path.join(cacheDir, "tla2tools.jar");
const TLA_TOOLS_URL =
  "https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar";

function findJava() {
  const candidates = [
    process.env.JAVA_HOME ? path.join(process.env.JAVA_HOME, "bin", "java") : null,
    "/opt/homebrew/opt/openjdk@21/bin/java",
    "/opt/homebrew/opt/openjdk/bin/java",
    "/usr/local/opt/openjdk@21/bin/java",
    "/usr/local/opt/openjdk/bin/java",
    "java",
  ].filter(Boolean);

  for (const bin of candidates) {
    try {
      execFileSync(bin, ["-version"], { stdio: "ignore" });
      return bin;
    } catch {
      // try next candidate
    }
  }
  throw new Error(
    "Java runtime not found. Install OpenJDK 17+ or set JAVA_HOME to run TLC.",
  );
}

function ensureTlaToolsJar() {
  if (fs.existsSync(jarPath) && fs.statSync(jarPath).size > 1_000_000) {
    return jarPath;
  }
  fs.mkdirSync(cacheDir, { recursive: true });
  console.log(`Downloading tla2tools.jar to ${path.relative(repoRoot, jarPath)}...`);
  execFileSync("curl", ["-fsSL", "-o", jarPath, TLA_TOOLS_URL], { stdio: "inherit" });
  return jarPath;
}

function runTlc(javaBin, jar, cfgFile, label) {
  const metaDir = path.join(cacheDir, "tlc-states", label);
  fs.rmSync(metaDir, { recursive: true, force: true });
  fs.mkdirSync(metaDir, { recursive: true });
  console.log(`\n=== Running TLC (${label}) ===`);
  execFileSync(
    javaBin,
    [
      "-XX:+UseParallelGC",
      "-cp",
      jar,
      "tlc2.TLC",
      "-workers",
      "auto",
      "-metadir",
      metaDir,
      "-config",
      cfgFile,
      path.join(tlaDir, "BackgroundJobStateMachine.tla"),
    ],
    { stdio: "inherit" },
  );
}

const javaBin = findJava();
const jar = ensureTlaToolsJar();

runTlc(
  javaBin,
  jar,
  path.join(tlaDir, "BackgroundJobStateMachine.cfg"),
  "safety",
);
runTlc(
  javaBin,
  jar,
  path.join(tlaDir, "BackgroundJobStateMachine.liveness.cfg"),
  "liveness",
);
console.log("\nTLC model checking passed for all safety and liveness properties.");
