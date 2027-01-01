import { useState } from "react";
import {
  configureShortcuts, DEFAULT_SHORTCUTS, shortcutChord, useShortcuts,
  type ShortcutAction, type ShortcutMap,
} from "../lib/shortcuts";

export function ShortcutSettings() {
  const { bindings, error: loadError } = useShortcuts();
  const [draft, setDraft] = useState<ShortcutMap | null>(null);
  const [message, setMessage] = useState("");
  return (
    <details className="shortcut-settings">
      <summary>Keyboard shortcuts</summary>
      <p>Focus a binding and press the new keys. Each binding must be unique. Text fields keep native editing keys.</p>
      <div className="shortcut-settings__keys">
        {(Object.keys(DEFAULT_SHORTCUTS) as ShortcutAction[]).map((action) => (
          <label key={action}>
            {action.replace(/([A-Z])/g, " $1")}
            <input
              aria-label={`Shortcut for ${action}`}
              readOnly
              value={(draft ?? bindings)[action]}
              onKeyDown={(event) => {
                if (event.key === "Tab") return;
                event.stopPropagation();
                if (event.key === "Escape") { event.currentTarget.blur(); return; }
                event.preventDefault();
                if (["Shift", "Control", "Meta", "Alt"].includes(event.key)) return;
                setDraft({ ...(draft ?? bindings), [action]: shortcutChord(event) });
              }}
            />
          </label>
        ))}
      </div>
      <button type="button" onClick={() => {
        void configureShortcuts(draft ?? bindings).then(() => {
          setDraft(null);
          setMessage("Shortcuts saved.");
        }).catch((cause: unknown) => setMessage(String(cause)));
      }}>Save shortcuts</button>{" "}
      <button type="button" onClick={() => setDraft({ ...DEFAULT_SHORTCUTS })}>Reset draft</button>
      <p role="status">{message || loadError}</p>
    </details>
  );
}
