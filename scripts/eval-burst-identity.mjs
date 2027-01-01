import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { registerSrcTsHooks } from "./eval-lib.mjs";

registerSrcTsHooks();
const { buildBurstTracklets } = await import("../src/lib/partialIdentity.ts");
const { propagateCrossFrameHockeyIdentities } = await import("../src/pipeline/identityPropagation.ts");
const { DEFAULT_PIPELINE_CONFIG } = await import("../src/types.ts");

const team = "Replay team";
const rate = (numerator, denominator) => denominator ? numerator / denominator : null;

function validateBurst(frames) {
  if (!Array.isArray(frames) || frames.length < 2) throw new Error("Each burst needs at least two frames.");
  let previousTime = -Infinity;
  for (const frame of frames) {
    if (!Number.isFinite(frame?.timeMs) || frame.timeMs < previousTime ||
        !["away", "profile", "three_quarter", "frontal"].includes(frame.orientation) ||
        !Array.isArray(frame.players)) {
      throw new Error("Expected ordered frame timestamps, pose orientation and a players array.");
    }
    previousTime = frame.timeMs;
    const seen = new Set();
    for (const player of frame.players) {
      const { box, playerId, jersey, read } = player ?? {};
      if (!box || ![box.x1, box.y1, box.x2, box.y2].every(n => Number.isFinite(n) && n >= 0 && n <= 1) ||
          box.x1 >= box.x2 || box.y1 >= box.y2 ||
          !(playerId === null || (typeof playerId === "string" && playerId.length > 0)) ||
          (playerId !== null && seen.has(playerId)) ||
          ![jersey, read].every(n => n === undefined || (typeof n === "string" && /^\d{1,2}$/.test(n)))) {
        throw new Error("Invalid player label, duplicate player in frame, normalized box, or jersey number.");
      }
      seen.add(playerId);
    }
  }
}

export function evaluateBurstIdentity(bursts) {
  if (!Array.isArray(bursts) || !bursts.length) throw new Error("Expected a nonempty array of bursts.");
  const links = { correct: 0, predicted: 0, possible: 0, unscored: 0 };
  const away = { labeled: 0, unlabeled: 0, correct: 0, wrong: 0, abstained: 0, unscoredAssignments: 0 };
  for (const frames of bursts) {
    validateBurst(frames);
    const truth = new Map();
    const numbers = new Set();
    const photos = frames.map(({ timeMs, orientation, players: observations }, index) => {
      const players = observations.map((player, i) => {
        const box = { ...player.box };
        const read = orientation === "away" && i === 0 ? null : player.read ?? null;
        truth.set(box, player.playerId);
        if (read !== null) numbers.add(read);
        return { box, read };
      });
      return {
        id: String(index), burstId: "replay", burstIndex: index, burstSize: frames.length,
        lastModified: timeMs, operatorDecision: "auto", matchedPlayers: [],
        layer2: {
          playerCount: players.length, playerSharpnessScore: 80, faceOrientation: orientation,
          primarySubjectBox: players[0]?.box ?? null,
          otherPlayerBoxes: players.slice(1).map(player => ({ box: player.box, score: 1, isReferee: false })),
        },
        layer3: {
          vlmAnalyzed: true, actions: [], caption: "",
          detectedPlayers: players.map((player, i) => ({
            team, isPrimary: i === 0, confidence: 0.95,
            jerseyNumber: player.read,
          })),
        },
      };
    });
    const priorCounts = new Map();
    for (const id of truth.values()) {
      if (id === null) continue;
      const prior = priorCounts.get(id) ?? 0;
      links.possible += prior;
      priorCounts.set(id, prior + 1);
    }
    for (const { detections } of buildBurstTracklets(photos)) {
      const counts = new Map();
      let labeled = 0;
      detections.forEach(({ box }, i) => {
        const id = truth.get(box);
        if (id == null) {
          links.unscored += i;
          return;
        }
        links.unscored += i - labeled;
        links.predicted += labeled;
        labeled++;
        const prior = counts.get(id) ?? 0;
        links.correct += prior;
        counts.set(id, prior + 1);
      });
    }

    // The replay roster contains only supplied reads, never held-out jersey truth.
    const roster = [...numbers].map(jerseyNumber => ({ team, jerseyNumber, playerName: "" }));
    propagateCrossFrameHockeyIdentities(photos, { ...DEFAULT_PIPELINE_CONFIG, targetTeamName: team }, roster);
    for (const [index, frame] of frames.entries()) {
      if (frame.orientation !== "away" || !frame.players.length) continue;
      const actual = photos[index].matchedPlayers.find(player => player.isPrimary)?.jerseyNumber;
      const expected = frame.players[0].jersey;
      if (!expected) {
        away.unlabeled++;
        away.unscoredAssignments += Number(Boolean(actual));
        continue;
      }
      away.labeled++;
      if (!actual) away.abstained++;
      else if (Number(actual) === Number(expected)) away.correct++;
      else away.wrong++;
    }
  }
  return {
    version: 1, bursts: bursts.length,
    association: { ...links, precision: rate(links.correct, links.predicted), recall: rate(links.correct, links.possible) },
    awayPrimary: {
      ...away, precision: rate(away.correct, away.correct + away.wrong),
      recall: rate(away.correct, away.labeled), coverage: rate(away.correct + away.wrong, away.labeled),
    },
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const { values } = parseArgs({ options: { input: { type: "string" }, help: { type: "boolean" } } });
    if (values.help) console.log("Usage: node scripts/eval-burst-identity.mjs --input <local-labeled-bursts.json>");
    else {
      if (!values.input) throw new Error("Pass --input <local-labeled-bursts.json>.");
      const bursts = JSON.parse(readFileSync(values.input, "utf8"));
      console.log(JSON.stringify(evaluateBurstIdentity(bursts), null, 2));
    }
  } catch (error) {
    console.error(`Burst identity eval failed: ${error.message}`);
    process.exitCode = 1;
  }
}
