import { useId, useRef, useState } from "react";
import { FileUp, Plus, RotateCcw, Trash2 } from "lucide-react";
import type { RosterPlayer } from "../types";
import type { TeamRoster } from "../lib/teamRosters";
import { ActionButton } from "./ActionButton";
import { ModalDialog } from "./ModalDialog";
import {
  normalizeJerseyNumber,
  parseRosterCsv,
  validatePlayer,
} from "./rosterCsv";

export interface RosterEditorModalProps {
  roster: readonly RosterPlayer[];
  /** The team being edited, with its original players. */
  team: TeamRoster;
  onSave: (roster: RosterPlayer[]) => void;
  onClose: () => void;
}

interface Row extends RosterPlayer {
  rowId: number;
}

export function RosterEditorModal({
  roster,
  team,
  onSave,
  onClose,
}: RosterEditorModalProps) {
  const id = useId();
  const nextRowId = useRef(0);
  const toRows = (players: readonly RosterPlayer[]): Row[] =>
    players.map((p) => ({ ...p, rowId: nextRowId.current++ }));

  const [rows, setRows] = useState<Row[]>(() => toRows(roster));
  const [csv, setCsv] = useState("");
  const [status, setStatus] = useState("");
  const [importErrors, setImportErrors] = useState<string[]>([]);
  const [showErrors, setShowErrors] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const tableRef = useRef<HTMLTableElement>(null);
  const addRef = useRef<HTMLButtonElement>(null);

  const errors = new Map<number, string>();
  const seen = new Set<string>();
  for (const row of rows) {
    const number = normalizeJerseyNumber(row.jerseyNumber);
    const key = `${row.team.trim().toLowerCase()}::${number}`;
    const problem =
      validatePlayer({ ...row, jerseyNumber: number }) ??
      (seen.has(key) ? `#${number} is already on this team.` : null);
    if (problem) errors.set(row.rowId, problem);
    else seen.add(key);
  }

  const importText = (text: string, source: string) => {
    const result = parseRosterCsv(text, team.teamName);
    setImportErrors(result.errors);
    if (result.players.length === 0) {
      setStatus("");
      return;
    }
    setRows(toRows(result.players));
    setShowErrors(false);
    setStatus(`Loaded ${result.players.length} players from ${source}.`);
  };

  const importFile = async (file: File | undefined) => {
    if (!file) return;
    try {
      importText(await file.text(), file.name);
    } catch {
      setImportErrors([`${file.name} could not be read.`]);
    }
  };

  const update = (rowId: number, patch: Partial<RosterPlayer>) =>
    setRows((prev) => prev.map((r) => (r.rowId === rowId ? { ...r, ...patch } : r)));

  const focusRow = (rowId: number) =>
    requestAnimationFrame(() =>
      tableRef.current
        ?.querySelector<HTMLInputElement>(`[data-row="${rowId}"] input`)
        ?.focus(),
    );

  const add = () => {
    const row: Row = {
      rowId: nextRowId.current++,
      team: rows[rows.length - 1]?.team ?? team.teamName,
      jerseyNumber: "",
      playerName: "",
    };
    setRows((prev) => [...prev, row]);
    focusRow(row.rowId);
  };

  const remove = (index: number) => {
    const removed = rows[index]!;
    const neighbor = rows[index + 1] ?? rows[index - 1];
    setRows(rows.filter((r) => r !== removed));
    setStatus(`Removed ${removed.playerName || "the player"}.`);
    if (neighbor) focusRow(neighbor.rowId);
    else addRef.current?.focus();
  };

  const save = () => {
    const firstInvalid = rows.find((r) => errors.has(r.rowId));
    if (firstInvalid) {
      setShowErrors(true);
      focusRow(firstInvalid.rowId);
      return;
    }
    onSave(
      rows.map(({ team, jerseyNumber, playerName, position, nameplate, captaincy }) => ({
        team: team.trim(),
        jerseyNumber: normalizeJerseyNumber(jerseyNumber),
        playerName: playerName.trim(),
        ...(position?.trim() ? { position: position.trim() } : {}),
        ...(nameplate?.trim() ? { nameplate: nameplate.trim() } : {}),
        ...(captaincy === "C" || captaincy === "A" ? { captaincy } : {}),
      })),
    );
    onClose();
  };

  return (
    <ModalDialog
      className="sheet--roster"
      title={`${team.label} roster`}
      description="Players are matched by team color and jersey number, never by face. Changes stay in this browser."
      onClose={onClose}
      statusMessage={status}
      alertMessage={
        showErrors && errors.size > 0
          ? `${errors.size} ${errors.size === 1 ? "row needs" : "rows need"} a correction.`
          : ""
      }
      footer={
        <>
          <span className="muted num sheet__footer-note">{rows.length} players</span>
          <ActionButton onClick={onClose}>Cancel</ActionButton>
          <ActionButton variant="primary" onClick={save}>
            Save Roster
          </ActionButton>
        </>
      }
    >
      <section aria-labelledby={`${id}-import`} className="stack">
        <h3 id={`${id}-import`}>Import</h3>
        <div className="button-row">
          <ActionButton icon={<FileUp size={16} />} onClick={() => fileRef.current?.click()}>
            Import CSV File
          </ActionButton>
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              void importFile(file);
            }}
          />
          <ActionButton
            icon={<RotateCcw size={16} />}
            onClick={() => {
              setRows(toRows(team.players));
              setImportErrors([]);
              setShowErrors(false);
              setStatus(`Restored the original ${team.players.length} players.`);
            }}
          >
            Restore Original
          </ActionButton>
        </div>
        <details>
          <summary>Paste CSV text</summary>
          <div className="field">
            <label htmlFor={`${id}-csv`}>CSV text</label>
            <textarea
              id={`${id}-csv`}
              className="mono"
              rows={5}
              spellCheck={false}
              value={csv}
              aria-describedby={`${id}-csv-hint`}
              onChange={(e) => setCsv(e.target.value)}
            />
            <p id={`${id}-csv-hint`} className="hint">
              Columns: team, jersey_number, player_name, position. Importing replaces the
              players below.
            </p>
            <div className="button-row">
              <ActionButton
                disabledReason={csv.trim() ? null : "Paste CSV text first."}
                onClick={() => importText(csv, "the pasted text")}
              >
                Import Text
              </ActionButton>
            </div>
          </div>
        </details>
        <p className="muted" aria-hidden="true">
          {status}
        </p>
        <div role="alert">
          {importErrors.length > 0 && (
            <ul className="error-list">
              {importErrors.map((error) => (
                <li key={error}>{error}</li>
              ))}
            </ul>
          )}
        </div>
      </section>

      <section aria-labelledby={`${id}-players`} className="stack">
        <h3 id={`${id}-players`}>Players</h3>
        {rows.length > 0 && (
          <table ref={tableRef} className="roster-table">
            <thead>
              <tr>
                <th scope="col">Number</th>
                <th scope="col">Name</th>
                <th scope="col">Position</th>
                <th scope="col">Team</th>
                <th scope="col">
                  <span className="sr-only">Remove</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => {
                const error = showErrors ? errors.get(row.rowId) : undefined;
                const errorId = `${id}-error-${row.rowId}`;
                const who = `row ${index + 1}`;
                return (
                  <tr key={row.rowId} data-row={row.rowId}>
                    <td data-label="Number">
                      <input
                        type="text"
                        inputMode="numeric"
                        className="num"
                        size={3}
                        aria-label={`Jersey number, ${who}`}
                        aria-invalid={error ? true : undefined}
                        aria-describedby={error ? errorId : undefined}
                        value={row.jerseyNumber}
                        onChange={(e) => update(row.rowId, { jerseyNumber: e.target.value })}
                      />
                    </td>
                    <td data-label="Name">
                      <input
                        type="text"
                        aria-label={`Name, ${who}`}
                        value={row.playerName}
                        onChange={(e) => update(row.rowId, { playerName: e.target.value })}
                      />
                      {error && (
                        <p id={errorId} className="field__error">
                          {error}
                        </p>
                      )}
                    </td>
                    <td data-label="Position">
                      <input
                        type="text"
                        size={10}
                        aria-label={`Position, ${who}`}
                        value={row.position ?? ""}
                        onChange={(e) => update(row.rowId, { position: e.target.value })}
                      />
                    </td>
                    <td data-label="Team">
                      <input
                        type="text"
                        aria-label={`Team, ${who}`}
                        value={row.team}
                        onChange={(e) => update(row.rowId, { team: e.target.value })}
                      />
                    </td>
                    <td>
                      <button
                        type="button"
                        className="icon-button"
                        aria-label={`Remove ${row.playerName || who}`}
                        onClick={() => remove(index)}
                      >
                        <Trash2 size={16} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
        <div className="button-row">
          <button ref={addRef} type="button" className="button button--default" onClick={add}>
            <Plus size={16} />
            <span>Add Player</span>
          </button>
        </div>
      </section>
    </ModalDialog>
  );
}
