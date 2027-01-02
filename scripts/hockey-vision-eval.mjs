import { readdirSync } from "node:fs";
import path from "node:path";

export const SCORED_DETECTORS = ["hockey-vision-puck", "hockey-vision-player"];

/** Finds exported `<detector-id>.onnx` graphs (see scripts/export-hockey-onnx.py) in a local directory. */
export function findHockeyVisionGraphs(directory, detectorIds = SCORED_DETECTORS) {
  const files = new Set(readdirSync(directory));
  return detectorIds
    .filter((id) => files.has(`${id}.onnx`))
    .map((id) => ({ id, file: path.join(directory, `${id}.onnx`) }));
}

function median(values) {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Paired comparison of the same photos ranked without (control) and with (treatment)
 * Hockey-Vision evidence. Descriptive only: without keeper labels it measures how much
 * ranking moves, not whether it improved.
 */
export function compareHockeyVisionRankings(control, treatment, evidenceById) {
  const controlById = new Map(control.map((photo) => [photo.id, photo]));
  const deltas = [];
  const rankShifts = [];
  let scoreChanged = 0;
  for (const photo of treatment) {
    const before = controlById.get(photo.id);
    if (!before) throw new Error(`Photo ${photo.id} is missing from the control ranking.`);
    const delta = photo.finalScore - before.finalScore;
    if (Math.abs(delta) > 1e-9) {
      scoreChanged += 1;
      deltas.push(delta);
    }
    rankShifts.push(Math.abs(photo.globalRank - before.globalRank));
  }
  const selectedControl = new Set(control.filter((p) => p.selectedForGame).map((p) => p.id));
  const selectedTreatment = new Set(treatment.filter((p) => p.selectedForGame).map((p) => p.id));
  const added = [...selectedTreatment].filter((id) => !selectedControl.has(id));
  const removed = [...selectedControl].filter((id) => !selectedTreatment.has(id));
  const evidence = [...evidenceById.values()];
  return {
    photos: treatment.length,
    puckBonusPhotos: evidence.filter((e) => e.puckBonus > 0).length,
    goalieBonusPhotos: evidence.filter((e) => e.goalieBonus > 0).length,
    officialOnlyPhotos: evidence.filter((e) => e.officialOnly).length,
    scoreChanged,
    medianScoreDelta: median(deltas),
    minScoreDelta: deltas.length ? Math.min(...deltas) : null,
    maxScoreDelta: deltas.length ? Math.max(...deltas) : null,
    medianAbsRankShift: median(rankShifts),
    maxAbsRankShift: rankShifts.length ? Math.max(...rankShifts) : null,
    selectedControl: selectedControl.size,
    selectedTreatment: selectedTreatment.size,
    selectedOverlap: [...selectedTreatment].filter((id) => selectedControl.has(id)).length,
    selectedAdded: added.length,
    selectedRemoved: removed.length,
    selectedRemovedOfficialOnly: removed.filter((id) => evidenceById.get(id)?.officialOnly).length,
  };
}
