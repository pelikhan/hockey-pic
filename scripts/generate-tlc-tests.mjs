#!/usr/bin/env node
/**
 * Uses TLC (TLA+ model checker) to automatically synthesize concrete,
 * formally valid execution traces for `BackgroundJobStateMachine.tla`
 * and writes them to `tests/fixtures/tlcGeneratedTraces.json`.
 *
 * Each scenario is encoded as a negated invariant in `BackgroundJobTestGen.tla`.
 * TLC performs BFS to find the shortest valid trace reaching the goal and dumps
 * the trace in JSON via `-dumpTrace json`.
 */
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const tlaDir = path.join(repoRoot, "specs", "tla");
const cacheDir = path.join(repoRoot, ".cache");
const jarPath = path.join(cacheDir, "tla2tools.jar");
const outFile = path.join(repoRoot, "tests", "fixtures", "tlcGeneratedTraces.json");

const SCENARIOS = [
  {
    id: "media-eject-and-resume",
    description:
      "SD card ejected mid-flight -> cached non-media task completes while waiting -> SD card reinserted -> media tasks complete with zero retry burn",
    invariant: "GoalNotReached_MediaEjectAndResume",
  },
  {
    id: "pause-survives-crash-and-resumes",
    description:
      "Job paused -> Service Worker crashes while paused -> SW recovers keeping job PAUSED -> user resumes -> job completes",
    invariant: "GoalNotReached_PauseSurvivesCrashAndResumes",
  },
  {
    id: "crash-reclaims-lease-zero-burn",
    description:
      "Service Worker crashes mid-task -> restart reclaims processing lease without burning retry attempts -> job completes",
    invariant: "GoalNotReached_CrashReclaimsLease",
  },
  {
    id: "transient-retry-succeeds",
    description:
      "Task fails transiently and retries with backoff -> succeeds on retry -> job completes with 0 failed tasks",
    invariant: "GoalNotReached_TransientRetrySucceeds",
  },
  {
    id: "fatal-dead-letter-isolates-sibling",
    description:
      "One photo fails fatally (corrupt file) and dead-letters immediately while sibling photos complete",
    invariant: "GoalNotReached_FatalIsolatesSibling",
  },
  {
    id: "cancel-from-waiting-for-media",
    description:
      "SD card ejected -> job enters WAITING_FOR_MEDIA -> user cancels -> remaining tasks cancelled cleanly",
    invariant: "GoalNotReached_CancelFromWaitingForMedia",
  },
];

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
      // try next
    }
  }
  throw new Error("Java runtime not found. Install OpenJDK 17+ or set JAVA_HOME.");
}

/**
 * Infer the concrete high-level action between state[i-1] and state[i]
 * from the exact TLA+ state diff so the trace-replay harness can drive
 * the real TypeScript engine deterministically.
 */
function inferAction(prev, curr) {
  if (prev.swAlive && !curr.swAlive) return { action: "ServiceWorkerCrash" };
  if (!prev.swAlive && curr.swAlive) return { action: "RecoverAfterRestart" };
  if (prev.mediaAvailable && !curr.mediaAvailable) return { action: "RemoveMedia" };
  if (!prev.mediaAvailable && curr.mediaAvailable) return { action: "ReinsertMedia" };
  if (prev.jobState === "QUEUED" && curr.jobState === "RUNNING") return { action: "StartJob" };
  if (prev.jobState !== "PAUSED" && curr.jobState === "PAUSED") return { action: "PauseJob" };
  if (prev.jobState === "PAUSED" && curr.jobState === "RUNNING") return { action: "ResumeJob" };
  if (prev.jobState !== "CANCELLED" && curr.jobState === "CANCELLED") return { action: "CancelJob" };
  if (prev.jobState === "WAITING_FOR_MEDIA" && curr.jobState === "RUNNING") {
    return { action: "ReconnectMedia" };
  }
  if (
    (prev.jobState === "RUNNING" || prev.jobState === "WAITING_FOR_MEDIA") &&
    (curr.jobState === "COMPLETED" || curr.jobState === "FAILED")
  ) {
    return { action: "FinalizeJob" };
  }

  for (const t of Object.keys(curr.taskState)) {
    const pState = prev.taskState[t];
    const cState = curr.taskState[t];
    const pAtt = prev.attempts[t];
    const cAtt = curr.attempts[t];
    if (pState === "queued" && cState === "processing") {
      return { action: "ClaimTask", taskId: t };
    }
    if (pState === "processing" && cState === "completed") {
      return { action: "CompleteTask", taskId: t };
    }
    if (pState === "processing" && cState === "queued" && cAtt === pAtt && curr.jobState === "WAITING_FOR_MEDIA") {
      return { action: "DetectMediaLossDuringTask", taskId: t };
    }
    if (pState === "processing" && cState === "queued" && cAtt === pAtt + 1) {
      return { action: "FailTaskTransient", taskId: t };
    }
    if (pState === "processing" && cState === "failed" && cAtt === pAtt + 1) {
      return { action: cAtt === 1 ? "FailTaskFatal" : "FailTaskTransient", taskId: t };
    }
  }
  throw new Error(`Unable to infer action from ${JSON.stringify(prev)} -> ${JSON.stringify(curr)}`);
}

const javaBin = findJava();
if (!fs.existsSync(jarPath)) {
  throw new Error(`tla2tools.jar not found at ${jarPath}. Run "npm run tla:check" first.`);
}

const tmpDir = path.join(cacheDir, "tlc-gen");
fs.rmSync(tmpDir, { recursive: true, force: true });
fs.mkdirSync(tmpDir, { recursive: true });

const generatedTraces = [];

for (const scenario of SCENARIOS) {
  const cfgPath = path.join(tmpDir, `${scenario.id}.cfg`);
  const tracePath = path.join(tmpDir, `${scenario.id}.trace.json`);
  const metaDir = path.join(tmpDir, `meta-${scenario.id}`);
  fs.mkdirSync(metaDir, { recursive: true });

  fs.writeFileSync(
    cfgPath,
    [
      "SPECIFICATION GenSpec",
      "CONSTANTS",
      '  Tasks = {"t1", "t2", "t3"}',
      "  MaxAttempts = 2",
      '  MediaTaskSet = {"t1", "t2"}',
      `INVARIANT ${scenario.invariant}`,
    ].join("\n") + "\n",
  );

  const result = spawnSync(
    javaBin,
    [
      "-XX:+UseParallelGC",
      "-cp",
      jarPath,
      "tlc2.TLC",
      "-workers",
      "1",
      "-metadir",
      metaDir,
      "-dumpTrace",
      "json",
      tracePath,
      "-config",
      cfgPath,
      path.join(tlaDir, "BackgroundJobTestGen.tla"),
    ],
    { encoding: "utf8" },
  );

  if (!fs.existsSync(tracePath)) {
    throw new Error(
      `TLC did not produce a trace for scenario "${scenario.id}" (exit ${result.status}).\n${result.stdout}\n${result.stderr}`,
    );
  }

  const raw = JSON.parse(fs.readFileSync(tracePath, "utf8"));
  // TLC JSON trace format: { counterexample: { state: [[num, { jobState, ... }], ...] } }
  const stateEntries = raw.counterexample?.state ?? raw.state ?? [];
  if (!Array.isArray(stateEntries) || stateEntries.length < 2) {
    throw new Error(`Unexpected TLC trace JSON shape for ${scenario.id}: ${Object.keys(raw).join(", ")}`);
  }

  const states = stateEntries.map((entry) => {
    const s = Array.isArray(entry) ? entry[1] : entry;
    return {
      jobState: s.jobState,
      taskState: s.taskState,
      attempts: s.attempts,
      mediaAvailable: s.mediaAvailable,
      swAlive: s.swAlive,
    };
  });

  const steps = [];
  for (let i = 1; i < states.length; i += 1) {
    const inferred = inferAction(states[i - 1], states[i]);
    steps.push({
      step: i,
      ...inferred,
      expected: states[i],
    });
  }

  generatedTraces.push({
    id: scenario.id,
    description: scenario.description,
    constants: {
      tasks: ["t1", "t2", "t3"],
      mediaTasks: ["t1", "t2"],
      maxAttempts: 2,
    },
    initialState: states[0],
    steps,
  });

  console.log(`Generated TLC trace "${scenario.id}": ${steps.length} steps`);
}

fs.mkdirSync(path.dirname(outFile), { recursive: true });
fs.writeFileSync(outFile, JSON.stringify({ generatedBy: "TLC", traces: generatedTraces }, null, 2) + "\n");

// Remove temporary *_TTrace_* files written by TLC next to the spec
for (const entry of fs.readdirSync(tlaDir)) {
  if (entry.includes("_TTrace_")) {
    fs.rmSync(path.join(tlaDir, entry), { force: true });
  }
}
console.log(`\nWrote ${generatedTraces.length} TLC-generated traces to ${path.relative(repoRoot, outFile)}`);
