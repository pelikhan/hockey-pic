import { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { LoupeModal } from "../../src/components/LoupeModal";
import { PhotoGrid } from "../../src/components/PhotoGrid";
import { DEFAULT_GALLERY_VIEW } from "../../src/components/photoPresentation";
import { useKeyboardGuard } from "../../src/components/decisionGuard";
import { useLatestCallback } from "../../src/components/useLatestCallback";
import { shortcutAction, useShortcuts } from "../../src/lib/shortcuts";
import {
  applyEdits, EMPTY_OPERATOR_HISTORY, recordEdits, redoEdits, undoEdits,
} from "../../src/lib/operatorEdits";
import {
  loadPreference, loadSessionPhotos, savePhotosBatch, savePreference,
} from "../../src/lib/storage";
import "../../src/styles/studio.css";

const COUNT = 1200;
const canvas = document.createElement("canvas");
canvas.width = 1000;
canvas.height = 660;
const context = canvas.getContext("2d");
context.fillStyle = "#b9d1db";
context.fillRect(0, 0, 1000, 660);
context.fillStyle = "#26445e";
context.fillRect(0, 70, 1000, 95);
context.fillStyle = "#f1f5f6";
context.fillRect(0, 165, 1000, 495);
context.strokeStyle = "#af4d56";
context.lineWidth = 6;
context.beginPath();
context.ellipse(510, 460, 190, 100, 0, 0, Math.PI * 2);
context.moveTo(500, 165);
context.lineTo(500, 660);
context.stroke();
const previews = [];
for (let frame = 0; frame < 8; frame++) {
  const image = document.createElement("canvas");
  image.width = canvas.width;
  image.height = canvas.height;
  const ctx = image.getContext("2d");
  ctx.drawImage(canvas, 0, 0);
  const x = 340 + frame * 34;
  ctx.fillStyle = "#225a94";
  ctx.fillRect(x, 270, 70, 105);
  ctx.fillStyle = "#1c2531";
  ctx.beginPath();
  ctx.arc(x + 35, 249, 24, 0, Math.PI * 2);
  ctx.fill();
  ctx.lineWidth = 16;
  ctx.strokeStyle = "#1c2531";
  ctx.beginPath();
  ctx.moveTo(x + 20, 365); ctx.lineTo(x - 10, 438);
  ctx.moveTo(x + 50, 365); ctx.lineTo(x + 85, 422);
  ctx.stroke();
  ctx.lineWidth = 7;
  ctx.beginPath();
  ctx.moveTo(x + 60, 315); ctx.lineTo(x + 140, 443); ctx.lineTo(x + 180, 443);
  ctx.stroke();
  ctx.fillStyle = "#162334";
  ctx.fillRect(x + 190, 447, 16, 5);
  previews.push(await new Promise((resolve) => image.toBlob(resolve, "image/jpeg")));
}
const loadImage = async (p) => previews[p.burstIndex % previews.length];
const loadOriginal = async () => null;
const makeGame = (game) => Array.from({ length: COUNT }, (_, i) => ({
  id: `sample-${game}-${i}`,
  sessionId: `synthetic-game-${game}`,
  learningGameId: `synthetic-game-${game}`,
  stemKey: `sample-${game}-${i}`,
  fileName: `Sample-${game}-${String(i).padStart(4, "0")}.JPG`,
  relativePath: `Sample-${game}-${String(i).padStart(4, "0")}.JPG`,
  fingerprint: `${game}-${i}`,
  fileSize: 200000,
  lastModified: 1700000000000 + game * 7200000 + i * 120,
  exif: {
    captureTimeMs: 1700000000000 + game * 7200000 + i * 120,
    exposureTimeSec: 1 / 1000, shutterLabel: "1/1000", fNumber: 2.8, iso: 1600,
    focalLengthMm: 120, orientation: 1, cameraModel: "Synthetic camera", width: 1000, height: 660,
  },
  stageStatus: i % 6 === 0 ? "layer3_scored" : i % 7 === 0 ? "rejected_blur" : "burst_duplicate",
  burstId: `game-${game}-burst-${Math.floor(i / 80)}`,
  burstIndex: i % 80, burstSize: 80, isBurstLeader: i % 80 === 0,
  layer1: { exposureScore: 80, technicalQuality: 80, opticalMotionScore: 70 },
  layer2: null, layer3: null,
  matchedPlayers: [], manualJerseyNumber: null, manualPlayerName: null,
  operatorDecision: "auto", starRating: 0,
  sharpnessSubScore: 45 + i % 50, faceEyeSubScore: 60, movementSubScore: 70,
  framingSubScore: 80, editorialSubScore: 70, finalScore: 90 - i % 80,
  globalRank: i + 1, selectedForGame: i % 80 === 0, selectionRank: i % 80 === 0 ? i / 80 + 1 : null,
  selectionReason: i % 80 === 0 ? "top_ranked" : "not_selected",
}));

const metrics = window.reviewMetrics = {
  edits: 0, undos: 0, redos: 0, replacements: 0, keys: 0, mouse: 0, errors: [], writes: 0,
};
document.addEventListener("keydown", () => metrics.keys++, true);
document.addEventListener("pointerdown", () => metrics.mouse++, true);
window.addEventListener("error", (event) => metrics.errors.push(`${window.reviewStep ?? "initial"}: ${event.message}`));
const initial = await Promise.all([1, 2].map(async (game) => {
  const restored = await loadSessionPhotos(`synthetic-game-${game}`);
  if (restored.length) return restored;
  const photos = makeGame(game);
  await savePhotosBatch(photos);
  return photos;
}));
const initialPosition = await loadPreference("synthetic-resume-1");
window.reviewPreference = loadPreference;

function Studio() {
  useKeyboardGuard();
  const { bindings } = useShortcuts();
  const [games, setGames] = useState(initial);
  const [game, setGame] = useState(0);
  const [view, setView] = useState({ ...DEFAULT_GALLERY_VIEW, filter: "all" });
  const [loupe, setLoupe] = useState(null);
  const [position, setPosition] = useState(initialPosition);
  const [history, setHistory] = useState(EMPTY_OPERATOR_HISTORY);
  const live = useRef({ games, history, game });
  live.current = { games, history, game };
  const photos = games[game];
  window.reviewPhotos = photos;
  window.reviewRerank = () => setGames((current) =>
    current.map((shots) => shots.map((p) => ({ ...p, finalScore: p.finalScore + 0.01 }))),
  );
  const save = (next) => {
    metrics.writes++;
    void savePhotosBatch(next).then(() => metrics.writes--).catch((error) => {
      metrics.errors.push(error.message); metrics.writes--;
    });
  };
  const apply = (step) => {
    if (!step) return;
    const state = live.current;
    const next = applyEdits(state.games[state.game], step.edits, () => []);
    const nextGames = state.games.map((shots, i) => i === state.game ? next : shots);
    live.current = { ...state, games: nextGames, history: step.history };
    setGames(nextGames);
    setHistory(step.history);
    save(next.filter((p) => step.edits.some((edit) => edit.photoId === p.id)));
  };
  const undo = useLatestCallback(() => { metrics.undos++; apply(undoEdits(live.current.history)); });
  const redo = useLatestCallback(() => { metrics.redos++; apply(redoEdits(live.current.history)); });
  useEffect(() => {
    const key = (event) => {
      if (event.target.closest("input, textarea, select")) return;
      const action = shortcutAction(event, bindings);
      if (action !== "undo" && action !== "redo") return;
      event.preventDefault();
      if (!event.repeat) (action === "undo" ? undo : redo)();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  const historyControls = useMemo(() => ({
    undoLabel: history.past.at(-1)?.label ?? null,
    redoLabel: history.future[0]?.label ?? null,
    onUndo: undo, onRedo: redo,
  }), [history, undo, redo]);
  const orderedIds = loupe?.orderedIds;
  const queue = useMemo(() => orderedIds?.map((id) => photos.find((p) => p.id === id)).filter(Boolean) ?? [], [orderedIds, photos]);
  const openPhoto = useLatestCallback((photoId, orderedIds) => setLoupe({ photoId, orderedIds }));
  const resumeReview = useLatestCallback(() => setLoupe(position));
  const editGallery = useLatestCallback((label, edits) =>
    apply(recordEdits(live.current.history, (id) => photos.find((p) => p.id === id), label, edits)),
  );
  return <div className="studio">
    <header className="app-header">
      <strong>Synthetic review playtest</strong>
      <button onClick={async () => {
        const next = game === 0 ? 1 : 0;
        setGame(next);
        setPosition(await loadPreference(`synthetic-resume-${next + 1}`));
      }}>Switch sample game</button>
      <button onClick={() => setLoupe({
        photoId: photos[0].id, orderedIds: photos.filter((p) => p.isBurstLeader).map((p) => p.id),
      })}>Review burst leaders</button>
      <button onClick={window.reviewRerank}>Background rerank</button>
    </header>
    <PhotoGrid
      photos={photos} view={view} onViewChange={setView} targetCount={200}
      loadImage={loadImage}
      onOpenPhoto={openPhoto}
      onEdit={editGallery}
      history={historyControls} hasRanking
      resumeReview={position ? resumeReview : undefined}
    />
    {loupe && <LoupeModal
      photos={queue} allPhotos={photos} photoId={loupe.photoId} initialFrameId={loupe.activeFrameId}
      history={historyControls} isSaving={false}
      loadImage={loadImage}
      loadOriginal={loadOriginal}
      onNavigate={(photoId) => setLoupe((current) => ({ ...current, photoId }))}
      onReview={(orderedIds) => setLoupe({ photoId: orderedIds[0], orderedIds })}
      onClose={() => setLoupe(null)}
      onPosition={(photoId, activeFrameId) => {
        const next = { photoId, activeFrameId, orderedIds: loupe.orderedIds, updatedAt: Date.now() };
        setPosition(next);
        metrics.writes++;
        void savePreference(`synthetic-resume-${game + 1}`, next).then(() => metrics.writes--).catch((error) => {
          metrics.errors.push(error.message); metrics.writes--;
        });
      }}
      onEdit={(label, edits) => {
        metrics.edits++;
        metrics.replacements += edits.filter((edit) => edit.intents?.some((i) => i.action === "replace")).length;
        apply(recordEdits(live.current.history, (id) => live.current.games[game].find((p) => p.id === id), label, edits));
      }}
    />}
  </div>;
}

createRoot(document.getElementById("root")).render(<Studio />);
