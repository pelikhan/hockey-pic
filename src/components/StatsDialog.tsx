import { useId, useMemo, useState, type CSSProperties, type ReactNode } from "react";
import type { PhotoRecord } from "../types";
import { ModalDialog } from "./ModalDialog";
import { evaluateRanking, summarizePhotos, type CategoryStats, type Histogram, type RankBand } from "./photoStats";
import "../styles/stats.css";

const fmt = (value: number) => value.toLocaleString("en-US");
const photoCount = (value: number) => `${fmt(value)} ${value === 1 ? "photo" : "photos"}`;
const percent = (count: number, total: number) => {
  const share = total ? (count / total) * 100 : 0;
  return share > 0 && share < 1 ? "<1%" : `${Math.round(share)}%`;
};

function Chart({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  const id = useId();
  return (
    <section className="stats__chart" aria-labelledby={id}>
      <h4 id={id}>{title}</h4>
      {children}
      {note && <p className="hint">{note}</p>}
    </section>
  );
}

function Categories({ title, data, note }: { title: string; data: CategoryStats; note?: string }) {
  const missing = data.missing > 0 ? `${photoCount(data.missing)} with no value.` : "";
  return (
    <Chart title={title} note={[note, data.measured > 0 && missing].filter(Boolean).join(" ")}>
      {data.measured === 0 ? <p className="muted">No data yet.</p> : (
        <ul className="stats__rows" role="list">
          {data.rows.map(({ label, count }) => (
            <li key={label}>
              <span>{label}</span>
              <span className="bar bar--large" aria-hidden="true">
                <span style={{ inlineSize: `${(count / data.measured) * 100}%` }} />
              </span>
              <span className="num">{fmt(count)} <span className="muted">{percent(count, data.measured)}</span></span>
            </li>
          ))}
        </ul>
      )}
    </Chart>
  );
}

interface Column {
  label: string;
  value: number;
  /** The part of `value` that is in Best. */
  best?: number;
}

function Columns({ columns, max, start, end, gate }: {
  columns: Column[];
  max: number;
  start: string;
  end: string;
  gate?: number;
}) {
  const height = (value: number): CSSProperties => ({ blockSize: `${max ? (value / max) * 100 : 0}%` });
  return (
    <>
      <div className="stats__plot">
        <ol role="list">
          {columns.map(({ label, value, best }) => (
            <li key={label} title={label}>
              <span className="sr-only">{label}</span>
              <span className="stats__column" style={height(value)} aria-hidden="true" />
              {!!best && <span className="stats__column stats__column--best" style={height(best)} aria-hidden="true" />}
            </li>
          ))}
        </ol>
        {gate !== undefined && <span className="stats__gate" style={{ insetInlineStart: `${gate}%` }} aria-hidden="true" />}
      </div>
      <div className="stats__axis num" aria-hidden="true"><span>{start}</span><span>{end}</span></div>
    </>
  );
}

function ScoreHistogram({ title, data, gate, showBest }: {
  title: string; data: Histogram; gate?: number; showBest: boolean;
}) {
  const note = [
    gate !== undefined && `The dashed line is your minimum of ${gate}.`,
    data.measured > 0 && data.missing > 0 && `${photoCount(data.missing)} with no value.`,
  ].filter(Boolean).join(" ");
  return (
    <Chart title={title} note={note}>
      {data.measured === 0 ? <p className="muted">No data yet.</p> : (
        <>
          <p className="stats__summary num">
            Average {data.mean!.toFixed(1)} · Median {data.median!.toFixed(1)}
          </p>
          <Columns
            columns={data.bins.map(({ from, to, count, best }) => ({
              label: `${from}–${to}: ${photoCount(count)}${showBest ? `, ${fmt(best)} in Best` : ""}`,
              value: count,
              best: showBest ? best : 0,
            }))}
            max={Math.max(...data.bins.map((bin) => bin.count))}
            start="0"
            end="100"
            gate={gate}
          />
        </>
      )}
    </Chart>
  );
}

function RankCharts({ bands, showBest, multipleGames }: {
  bands: RankBand[]; showBest: boolean; multipleGames: boolean;
}) {
  const last = bands.at(-1);
  if (!last) return <p className="muted">No ranked photos yet.</p>;
  const range = ({ from, to }: RankBand) => (from === to ? `Rank ${fmt(from)}` : `Ranks ${fmt(from)}–${fmt(to)}`);
  const axis = { start: "Rank 1", end: fmt(last.to) };
  const note = multipleGames ? "Each game has its own ranking, so the games are combined here." : undefined;
  return (
    <>
      <Chart title="Photos by rank" note={note}>
        <Columns
          columns={bands.map((band) => ({
            label: `${range(band)}: ${photoCount(band.count)}${showBest ? `, ${fmt(band.best)} in Best` : ""}`,
            value: band.count,
            best: showBest ? band.best : 0,
          }))}
          max={Math.max(...bands.map((band) => band.count))}
          {...axis}
        />
      </Chart>
      <Chart title="Average score by rank">
        <Columns
          columns={bands.map((band) => ({
            label: `${range(band)}: ${band.meanScore === null ? "no photos" : `average score ${band.meanScore.toFixed(1)}`}`,
            value: band.meanScore ?? 0,
          }))}
          max={100}
          {...axis}
        />
      </Chart>
    </>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  const id = useId();
  return (
    <section className="stats__group" aria-labelledby={id}>
      <h3 id={id}>{title}</h3>
      <div className="stats__grid">{children}</div>
    </section>
  );
}

const score = (value: number | null) => value?.toFixed(1) ?? "–";
const signed = (value: number | null, digits: number) => {
  if (value === null) return "–";
  const text = value.toFixed(digits);
  return Number(text) === 0 ? text.replace("-", "") : `${value > 0 ? "+" : ""}${text}`;
};

function RankingQuality({ data }: { data: ReturnType<typeof evaluateRanking> }) {
  const favorites = data.favoriteScores.measured;
  const excluded = data.excludedScores.measured;
  return (
    <Group title="How well the ranking works">
      <section className="stats__chart stats__chart--wide" aria-labelledby="stats-effects">
        <h4 id="stats-effects">What sets Best apart</h4>
        <div className="stats__scroll">
          <table className="stats__table num">
            <thead>
              <tr>
                <th scope="col">Average score</th><th scope="col">Best</th><th scope="col">Not chosen</th>
                <th scope="col">Difference</th><th scope="col">Link to final score</th>
              </tr>
            </thead>
            <tbody>
              {data.effects.map(({ label, bestMean, otherMean, correlation }, i) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td>{score(bestMean)}</td>
                  <td>{score(otherMean)}</td>
                  <td>{signed(bestMean !== null && otherMean !== null ? bestMean - otherMean : null, 1)}</td>
                  <td>{i === 0 ? "" : signed(correlation, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">
          From {photoCount(data.compared)} with a sharp player that you haven’t decided on. A link near +1 means the final
          score closely follows that score. Near 0 means it has little effect.
          {data.compared > 0 && data.effects[0]!.otherMean === null &&
            " All of them are in Best, so there is nothing to compare. Lower Photos per game to see a difference."}
        </p>
      </section>
      <Chart title="Agreement with your decisions">
        {data.agreement === null ? (
          <p className="muted">Favorite some photos and exclude others to see how well the scores match your choices.</p>
        ) : (
          <>
            <p className="stats__figure num">{percent(data.agreement, 1)}</p>
            <p className="hint">
              How often a favorite scores higher than a photo you excluded. 50% is no better than chance.
              Based on {fmt(favorites)} favorites and {fmt(excluded)} excluded. Wrong-team photos and favorites with no
              player aren’t counted, because those decisions change the score.
            </p>
          </>
        )}
      </Chart>
      {favorites > 0 && <ScoreHistogram title="Scores of your favorites" data={data.favoriteScores} showBest={false} />}
      {excluded > 0 && <ScoreHistogram title="Scores of photos you excluded" data={data.excludedScores} showBest={false} />}
      {data.favoriteResults.measured > 0 && (
        <Categories title="What the filters did with your favorites" data={data.favoriteResults}
          note="Favorites that did not pass every step are photos the ranking could have missed." />
      )}
      <Categories title="Pose results" data={data.poseSource} />
      <Categories title="Action results" data={data.actionSource} />
    </Group>
  );
}

export interface StatsDialogProps {
  /** The ranked photos of the games in scope, before gallery filters. */
  photos: readonly PhotoRecord[];
  minSharpnessGate: number;
  gameCount?: number;
  onClose: () => void;
}

/** Shows how well the ranking works, with charts of the scores and the analysis behind it. */
export function StatsDialog({ photos, minSharpnessGate, gameCount = 1, onClose }: StatsDialogProps) {
  const [scope, setScope] = useState<"all" | "best">("all");
  const bestPhotos = useMemo(() => photos.filter((photo) => photo.selectedForGame), [photos]);
  const shown = scope === "best" ? bestPhotos : photos;
  const overall = useMemo(() => summarizePhotos(photos, minSharpnessGate), [photos, minSharpnessGate]);
  const quality = useMemo(() => evaluateRanking(photos, minSharpnessGate), [photos, minSharpnessGate]);
  const stats = useMemo(
    () => (scope === "best" ? summarizePhotos(bestPhotos, minSharpnessGate) : overall),
    [scope, bestPhotos, overall, minSharpnessGate],
  );
  const showBest = scope === "all" && stats.best > 0;
  const countOf = (data: CategoryStats, ...names: string[]) =>
    data.rows.reduce((sum, row) => sum + (names.includes(row.label) ? row.count : 0), 0);
  const share = (data: CategoryStats, ...names: string[]) =>
    data.measured ? percent(countOf(data, ...names), data.measured) : "–";
  const totals = [
    ["Photos", fmt(overall.total)],
    ["Poses analyzed", fmt(overall.analyzed)],
    ["In Best", fmt(overall.best)],
    ["Matches your decisions", quality.agreement === null ? "–" : percent(quality.agreement, 1)],
    ["Blurry", share(overall.sharpness, "Blurry")],
    ["Players together", share(overall.subjects, "2 players together", "3 players together")],
  ];

  return (
    <ModalDialog
      title="Statistics"
      className="sheet--stats"
      description={`How the ranking behaves in ${gameCount > 1 ? `${gameCount} games` : "this game"}, and what the analysis found. Gallery filters don’t apply.`}
      onClose={onClose}
    >
      <dl className="stats__totals">
        {totals.map(([label, value]) => (
          <div key={label}><dt>{label}</dt><dd className="num">{value}</dd></div>
        ))}
      </dl>
      <RankingQuality data={quality} />
      <div className="stats__controls">
        <div className="segmented" role="group" aria-label="Photos to chart below">
          <button type="button" aria-pressed={scope === "all"} onClick={() => setScope("all")}>
            All photos<span className="segmented__count num">{fmt(photos.length)}</span>
          </button>
          <button type="button" aria-pressed={scope === "best"} onClick={() => setScope("best")}>
            Best<span className="segmented__count num">{fmt(bestPhotos.length)}</span>
          </button>
        </div>
        {showBest && (
          <p className="stats__key">
            <span data-key="all">All photos</span><span data-key="best">In Best</span>
          </p>
        )}
      </div>
      {shown.length === 0 ? <p className="muted">There are no photos here yet.</p> : (
        <>
          <Group title="Scores and ranks">
            <ScoreHistogram title="Final score" data={stats.finalScore} showBest={showBest} />
            <RankCharts bands={stats.ranks} showBest={showBest} multipleGames={gameCount > 1} />
            {stats.scores.map(({ label, gate, data }) => (
              <ScoreHistogram key={label} title={label} gate={gate} data={data} showBest={showBest} />
            ))}
          </Group>
          <Group title="Sharpness">
            <Categories title="Sharp or blurry" data={stats.sharpness} />
            <Categories title="Player focus" data={stats.focus} />
          </Group>
          <Group title="Players">
            <Categories title="Main subject" data={stats.subjects}
              note="Together means they interact, such as a duel or a celebration." />
            <Categories title="Players in the frame" data={stats.playerCount} />
            <Categories title="Interactions" data={stats.interactions} />
            <Categories title="Jersey of the main player" data={stats.jersey} />
            <Categories title="Identified players" data={stats.player} />
          </Group>
          <Group title="Composition and action">
            <Categories title="Framing" data={stats.framing} />
            <Categories title="Pose" data={stats.pose} />
            <Categories title="Face" data={stats.face} />
            <Categories title="Eyes" data={stats.eyes} />
            <Categories title="Action" data={stats.action} />
          </Group>
          <Group title="Selection">
            <Categories title="Photos left after each step" data={stats.funnel} />
            <Categories title="Why photos are in Best or not" data={stats.selection} />
            <Categories title="Photos by burst size" data={stats.burstSize} />
            <Categories title="Your decisions" data={stats.decisions} />
            <Categories title="Star ratings" data={stats.stars} />
          </Group>
          <Group title="Camera settings">
            <Categories title="ISO" data={stats.iso} />
            <Categories title="Shutter speed" data={stats.shutter} />
            <Categories title="Focal length" data={stats.focalLength} />
          </Group>
        </>
      )}
    </ModalDialog>
  );
}
