import { useEffect, useSyncExternalStore } from "react";
import { loadPreference, savePreference } from "./storage";

/** One map, no legacy aliases. Native text editing and widget keys stay native. */
export const DEFAULT_SHORTCUTS = {
  previous: "ArrowLeft", next: "ArrowRight",
  burstPrevious: "ArrowUp", burstNext: "ArrowDown",
  pagePrevious: "PageUp", pageNext: "PageDown", first: "Home", last: "End",
  favorite: "f", exclude: "x", blurry: "b", wrongTeam: "t", clear: "u",
  rating0: "0", rating1: "1", rating2: "2", rating3: "3", rating4: "4", rating5: "5",
  confirm: "r", flag: "g", annotate: ";", player: "j",
  replace: "s", distinct: "d", compare: "q", select: "k",
  nextUnreviewed: "n", autoAdvance: "a", overlays: "h", pose: "o",
  details: "\\",
  tools: "i",
  enhance: "e", crop: "c", cropLooser: "[", cropTighter: "]", cropPreview: "v",
  zoom: "z", zoomIn: "=", zoomOut: "-", panLeft: "Shift+ArrowLeft",
  panRight: "Shift+ArrowRight", panUp: "Shift+ArrowUp", panDown: "Shift+ArrowDown",
  undo: "Mod+z", redo: "Mod+Shift+z", lock: "Shift+l", openFolder: "Mod+o",
} as const;

export type ShortcutAction = keyof typeof DEFAULT_SHORTCUTS;
export type ShortcutMap = Record<ShortcutAction, string>;
type KeyEvent = Pick<KeyboardEvent, "key" | "metaKey" | "ctrlKey" | "altKey" | "shiftKey">;
const KEY = "review-shortcuts-v1";
let bindings: ShortcutMap = { ...DEFAULT_SHORTCUTS };
let revision = 0;
let loading: Promise<void> | undefined;
let error = "";
const listeners = new Set<() => void>();
const notify = () => listeners.forEach((listener) => listener());

export function shortcutChord(event: KeyEvent) {
  return [
    ...(event.metaKey || event.ctrlKey ? ["Mod"] : []),
    ...(event.altKey ? ["Alt"] : []),
    ...(event.shiftKey ? ["Shift"] : []),
    event.key.toLowerCase(),
  ].join("+");
}

const canonical = (chord: string) => chord.toLowerCase().split("+").sort().join("+");

export function shortcutAction(event: KeyEvent, map: ShortcutMap = bindings): ShortcutAction | undefined {
  if (event.ctrlKey && event.metaKey) return;
  const chord = canonical(shortcutChord(event));
  return (Object.keys(map) as ShortcutAction[]).find((action) => canonical(map[action]) === chord);
}

export function shortcutLabel(action: ShortcutAction) {
  return bindings[action].replace("Mod+", "Ctrl/Cmd+");
}

export function shortcutAria(action: ShortcutAction) {
  const chord = bindings[action];
  return chord.includes("Mod+")
    ? `${chord.replace("Mod+", "Control+")} ${chord.replace("Mod+", "Meta+")}` : chord;
}

export function validateShortcuts(map: ShortcutMap): string | null {
  const used = new Set<string>();
  for (const action of Object.keys(DEFAULT_SHORTCUTS) as ShortcutAction[]) {
    const chord = map[action];
    if (typeof chord !== "string" || !chord.trim()) return `Missing shortcut: ${action}`;
    const parts = chord.split("+");
    const key = parts.pop()!;
    if (["tab", "escape", "enter", " ", "shift", "control", "meta", "alt"].includes(key.toLowerCase()) ||
        parts.some((part) => !["Mod", "Shift", "Alt"].includes(part))) {
      return `Reserved or invalid shortcut: ${chord}`;
    }
    const normalized = canonical(chord);
    if (used.has(normalized)) return `Shortcut already assigned: ${chord}`;
    used.add(normalized);
  }
  return null;
}

function initialize() {
  if (!loading) {
    const at = revision;
    loading = loadPreference<ShortcutMap>(KEY).then((saved) => {
      if (!saved || revision !== at) return;
      const merged = { ...DEFAULT_SHORTCUTS, ...saved };
      const problem = validateShortcuts(merged);
      if (problem) throw new Error(problem);
      bindings = merged;
      notify();
    }).catch((cause: unknown) => {
      error = `Could not load shortcuts: ${String(cause)}`;
      notify();
    });
  }
}

export async function configureShortcuts(map: ShortcutMap) {
  const problem = validateShortcuts(map);
  if (problem) throw new Error(problem);
  revision++;
  await savePreference(KEY, map);
  bindings = { ...map };
  error = "";
  notify();
}

export function useShortcuts() {
  useEffect(initialize, []);
  const map = useSyncExternalStore(
    (listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; },
    () => bindings, () => bindings,
  );
  const loadError = useSyncExternalStore(
    (listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; },
    () => error, () => error,
  );
  return { bindings: map, error: loadError, label: shortcutLabel };
}
