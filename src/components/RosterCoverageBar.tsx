import { AlertTriangle, CheckCircle2, CircleHelp, Images, XCircle } from "lucide-react";
import type { RosterCoverageSummary } from "../types";
import { missingFramingText, playerKey, type PlayerFilter } from "./photoPresentation";

export interface RosterCoverageBarProps {
  coverage: readonly RosterCoverageSummary[];
  /** Selected photos across all players. */
  totalCount: number;
  unassignedCount: number;
  preferredMinPerPlayer: number;
  activeFilter: PlayerFilter;
  hasRoster: boolean;
  onFilterChange: (filter: PlayerFilter) => void;
}

const STATUS = {
  met: { Icon: CheckCircle2, tone: "pass" },
  partial: { Icon: AlertTriangle, tone: "warn" },
  missing: { Icon: XCircle, tone: "fail" },
} as const;

export function RosterCoverageBar({
  coverage,
  totalCount,
  unassignedCount,
  preferredMinPerPlayer,
  activeFilter,
  hasRoster,
  onFilterChange,
}: RosterCoverageBarProps) {
  const describe = (entry: RosterCoverageSummary) => {
    const { selectedCount, status } = entry;
    const count = `${selectedCount} ${selectedCount === 1 ? "photo" : "photos"}`;
    if (status === "met") return `${count} — target met`;
    if (status === "missing") return "No confirmed selected photo";
    const missing = missingFramingText(entry);
    return missing
      ? `${count} — needs ${missing}`
      : `${count} — below ${preferredMinPerPlayer}-photo target`;
  };

  return (
    <nav className="roster-bar" aria-label="Team roster coverage filter">
      <ul role="list">
        <li>
          <button
            type="button"
            className="pill"
            aria-pressed={activeFilter === "all"}
            onClick={() => onFilterChange("all")}
          >
            <Images size={14} />
            All Players
            <span className="pill__count num">
              {totalCount}
              <span className="sr-only"> photos</span>
            </span>
          </button>
        </li>
        <li>
          <button
            type="button"
            className="pill"
            aria-pressed={activeFilter === "unassigned"}
            onClick={() => onFilterChange("unassigned")}
          >
            <CircleHelp size={14} />
            Unassigned
            <span className="pill__count num">
              {unassignedCount}
              <span className="sr-only"> photos</span>
            </span>
          </button>
        </li>
        {coverage.map((entry) => {
          const key = playerKey(entry.player);
          const { Icon, tone } = STATUS[entry.status];
          const text = describe(entry);
          return (
            <li key={key}>
              <button
                type="button"
                className="pill"
                aria-pressed={activeFilter === key}
                title={text}
                onClick={() => onFilterChange(activeFilter === key ? "all" : key)}
              >
                <Icon size={14} className={`status-icon status-icon--${tone}`} />
                <span className="num">#{entry.player.jerseyNumber}</span>
                {entry.player.playerName}
                <span className="pill__count num" aria-hidden="true">
                  {entry.selectedCount}
                </span>
                <span className="sr-only">, {text}</span>
              </button>
            </li>
          );
        })}
        {!hasRoster && (
          <li className="roster-bar__hint">
            No roster yet. Add your players with Roster (⌘R) to put names on photos.
          </li>
        )}
      </ul>
    </nav>
  );
}
