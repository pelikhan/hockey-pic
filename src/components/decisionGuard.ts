import { useEffect, useSyncExternalStore } from "react";
import type { OperatorVerdict } from "../lib/operatorEdits";

/** A photo must be on screen this long before a key can decide on it. */
export const MIN_VIEW_MS = 200;
/** Time allowed for the second press that overrides an earlier decision. */
export const CONFIRM_MS = 3000;
/** This many keys held together is a hand, a book, or a cat, not a choice. */
export const LOCK_KEY_COUNT = 3;

export type GuardVerdict =
  | { accepted: true }
  | { accepted: false; reason: "repeat" }
  | { accepted: false; reason: "locked" | "not_seen" | "confirm"; message: string };

export interface GuardRequest {
  photoId: string;
  current: OperatorVerdict;
  next: OperatorVerdict;
  repeat: boolean;
  now: number;
}

const excludes = (verdict: OperatorVerdict) =>
  verdict === "reject" || verdict === "blurry" || verdict === "wrong_team";

/**
 * Decides whether a key press was meant. It rejects held keys, presses made before the
 * photo could be seen, and single presses that would reverse an earlier decision.
 */
export function createDecisionGuard() {
  let locked = false;
  let shown: { photoId: string; at: number } | null = null;
  let pending: { photoId: string; next: OperatorVerdict; at: number } | null = null;
  const held = new Set<string>();
  const listeners = new Set<() => void>();

  const setLocked = (value: boolean) => {
    if (locked === value) return;
    locked = value;
    pending = null;
    listeners.forEach((listener) => listener());
  };

  return {
    isLocked: () => locked,
    setLocked,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    /** Call when the pixels of `photoId` are on screen. Null means nothing is visible. */
    photoShown(photoId: string | null, now: number) {
      if (shown?.photoId !== photoId) pending = null;
      shown = photoId === null ? null : { photoId, at: now };
    },
    keyPressed(code: string) {
      held.add(code);
      if (held.size >= LOCK_KEY_COUNT) setLocked(true);
    },
    keyReleased: (code: string) => void held.delete(code),
    releaseAll: () => held.clear(),
    /** True when the photo has been visible long enough to act on. */
    hasSettled: (now: number) => shown !== null && now - shown.at >= MIN_VIEW_MS,
    /** True while any key is held, so a mash cannot also unlock the keys. */
    isBusy: () => held.size > 0,
    check({ photoId, current, next, repeat, now }: GuardRequest): GuardVerdict {
      if (repeat) return { accepted: false, reason: "repeat" };
      if (locked) {
        return {
          accepted: false,
          reason: "locked",
          message: "Decision keys are locked. Press Shift+L to unlock.",
        };
      }
      if (shown?.photoId !== photoId || now - shown.at < MIN_VIEW_MS) {
        return {
          accepted: false,
          reason: "not_seen",
          message: "Key ignored: too fast. Press it again.",
        };
      }
      const reverses = current === "pick" ? excludes(next) : next === "pick" && excludes(current);
      if (reverses) {
        const confirmed =
          pending?.photoId === photoId &&
          pending.next === next &&
          now - pending.at <= CONFIRM_MS;
        if (!confirmed) {
          pending = { photoId, next, at: now };
          return {
            accepted: false,
            reason: "confirm",
            message:
              next === "pick"
                ? `You ${
                    current === "blurry"
                      ? "flagged this photo as blurry"
                      : current === "wrong_team"
                        ? "flagged this photo as wrong team"
                        : "excluded this photo"
                  }. Press F again to make it a favorite.`
                : next === "blurry"
                  ? "This photo is a favorite. Press B again to flag it as blurry."
                  : next === "wrong_team"
                    ? "This photo is a favorite. Press T again to flag it as wrong team."
                    : "This photo is a favorite. Press X again to exclude it.",
          };
        }
      }
      pending = null;
      // Two different keys hit together must not both count.
      if (next !== current) shown.at = now;
      return { accepted: true };
    },
  };
}

/** Shared by the gallery and the Loupe, so a lock covers both. */
export const decisionGuard = createDecisionGuard();

/**
 * True for a Return or Space press that must not reach a button: a held key, or a press
 * on a decision button while the keys are locked or before the photo could be seen.
 */
export function blocksButtonKey(event: {
  key: string;
  repeat: boolean;
  target: EventTarget;
}): boolean {
  if (event.key !== "Enter" && event.key !== " ") return false;
  const button = (event.target as Element).closest("button");
  if (!button) return false;
  if (event.repeat) return true;
  if (!button.closest("[data-decision]")) return false;
  return decisionGuard.isLocked() || !decisionGuard.hasSettled(performance.now());
}

const MODIFIERS = /^(Shift|Meta|Control|Alt|CapsLock|Fn)/;

export function isTextEntry(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    target.closest("textarea, select, input:not([type=checkbox], [type=radio], [type=range])") !==
      null
  );
}

/** Tracks held keys for the whole page. Mount once. */
export function useKeyboardGuard(): void {
  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      // macOS sends no keyup for keys released while Command is down.
      if (event.metaKey || MODIFIERS.test(event.code) || isTextEntry(event.target)) return;
      if (event.code === "KeyL" && event.shiftKey && !event.repeat && !decisionGuard.isBusy()) {
        decisionGuard.setLocked(!decisionGuard.isLocked());
      }
      decisionGuard.keyPressed(event.code);
    };
    const up = (event: KeyboardEvent) => {
      if (event.key === "Meta") decisionGuard.releaseAll();
      else decisionGuard.keyReleased(event.code);
    };
    const release = () => decisionGuard.releaseAll();
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up, true);
    window.addEventListener("blur", release);
    return () => {
      release();
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up, true);
      window.removeEventListener("blur", release);
    };
  }, []);
}

export function useDecisionLock(): boolean {
  return useSyncExternalStore(
    decisionGuard.subscribe,
    decisionGuard.isLocked,
    decisionGuard.isLocked,
  );
}
