import { useState } from "react";
import { createRoot } from "react-dom/client";
import { FunnelTelemetry } from "../../src/components/FunnelTelemetry";
import { PhotoGrid } from "../../src/components/PhotoGrid";
import { PipelineActions } from "../../src/components/PipelineHeader";
import { ActionButton } from "../../src/components/ActionButton";
import { ModalDialog } from "../../src/components/ModalDialog";
import { DEFAULT_GALLERY_VIEW } from "../../src/components/photoPresentation";
import { applyEdits, EMPTY_OPERATOR_HISTORY, recordEdits, undoEdits } from "../../src/lib/operatorEdits";
import { createInitialProgress } from "../../src/pipeline/pipelineController";
import "../../src/styles/studio.css";

const noop = () => {};
const loadImage = async () => null;
const preview = new Blob(['<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"><rect width="120" height="80" fill="#bad8ef"/><circle cx="60" cy="40" r="26" fill="none" stroke="#ab4343"/></svg>'], { type: "image/svg+xml" });
const galleryPhotos = Array.from({ length: 60 }, (_, i) => ({
  id: `rink-${i}`, fileName: `rink-${i}.jpg`, relativePath: `rink-${i}.jpg`,
  globalRank: 60 - i, finalScore: i, starRating: 0, operatorDecision: "auto",
  selectedForGame: true, matchedPlayers: [], manualJerseyNumber: null, exif: {},
  layer1: null, layer2: null, layer3: null, stageStatus: "ranked",
}));
const photos = [0, 1, 2, 3, 4, 5].map(index => ({
  id: `sample-${index}`,
  lastModified: Date.UTC(2025, 0, 1) + index * 1000,
  exif: {},
  layer1: { exposureScore: 80 },
  layer2: index > 0 ? { playerSharpnessScore: 80 } : null,
  layer3: index > 2 ? { siglipActionScore: 80 } : null,
  stageStatus: ["previewed", "rejected_blur", "pose_done", "burst_duplicate", "ranked", "ranked"][index],
  selectedForGame: index === 5,
  burstId: "sample-burst",
  burstSize: 2,
}));
const progress = {
  ...createInitialProgress(),
  phase: "complete",
  totalDiscovered: 100,
  layer1Completed: 100,
  layer2Total: 100,
  layer2Completed: 100,
  poseSurvivors: 90,
  playerSharpTotal: 90,
  playerSharpCompleted: 90,
  playerSharpSurvivors: 80,
  layer3Total: 30,
  layer3Completed: 30,
  layer3Survivors: 30,
  layer3Dropped: 50,
  distinctTotal: 30,
  distinctCompleted: 30,
  distinctSurvivors: 20,
  distinctDuplicates: 10,
  selectedCount: 8,
};

function Studio() {
  const [view, setView] = useState(DEFAULT_GALLERY_VIEW);
  const [shots, setShots] = useState(() => location.search === "?gallery" ? galleryPhotos : []);
  const [history, setHistory] = useState(EMPTY_OPERATOR_HISTORY);
  const apply = step => {
    if (!step) return;
    setHistory(step.history);
    setShots(applyEdits(shots, step.edits, noop));
  };
  const [dialog, setDialog] = useState(false);
  const running = new URLSearchParams(location.search).has("running");
  const phase = running ? "layer3_siglip" : progress.phase;
  return (
    <div className="studio">
      <FunnelTelemetry
        progress={{ ...progress, phase, layer3Completed: running ? 10 : 30 }}
        actions={<PipelineActions
          phase={phase}
          platformReport={{ canReadWriteFilesystem: true, allRequiredPassed: true }}
          photoCount={100}
          exportCount={8}
          enhancedFolder={null}
          onOpenReset={() => setDialog(true)}
          canReset={new URLSearchParams(location.search).has("reset")}
        />}
        captureResumeQueued={false}
        captureResumeBlocked={null}
        targetCount={8}
        forecast={null}
        photos={photos}
        recentPhotos={[]}
        loadImage={loadImage}
        filter={view.filter}
        onFilterChange={(filter) => setView({ ...view, filter })}
        timeRange={null}
        onTimeRangeChange={noop}
      />
      <div className="studio__body">
        <aside />
        <PhotoGrid
          photos={shots}
          view={view}
          onViewChange={setView}
          targetCount={8}
          loadImage={async () => preview}
          onEdit={(label, edits) => apply(recordEdits(history, id => shots.find(p => p.id === id), label, edits))}
          history={{ undoLabel: history.past.at(-1)?.label, redoLabel: null, onUndo: () => apply(undoEdits(history)) }}
          hasRanking
        />
      </div>
      {dialog && (
        <ModalDialog title="Sample dialog" onClose={() => setDialog(false)} footer={
          <ActionButton disabledReason="This sample action is unavailable.">Confirm</ActionButton>
        }>Synthetic content</ModalDialog>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")).render(<Studio />);
