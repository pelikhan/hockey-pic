import { SW_BUILD_VERSION } from "./swVersion";

export type SwLogLevel = "debug" | "info" | "warn" | "error";

export interface SwLogEntry {
  timestamp: string;
  level: SwLogLevel;
  component: string;
  version: string;
  event: string;
  data?: Record<string, unknown>;
}

const MAX_LOG_RING_SIZE = 250;
const logRing: SwLogEntry[] = [];

function recordEntry(entry: SwLogEntry): void {
  logRing.push(entry);
  if (logRing.length > MAX_LOG_RING_SIZE) {
    logRing.splice(0, logRing.length - MAX_LOG_RING_SIZE);
  }
}

export function getRecentSwLogs(limit = 100): SwLogEntry[] {
  return logRing.slice(-limit);
}

export function clearSwLogs(): void {
  logRing.length = 0;
}

export interface SwLogger {
  debug(event: string, data?: Record<string, unknown>): void;
  info(event: string, data?: Record<string, unknown>): void;
  warn(event: string, data?: Record<string, unknown>): void;
  error(event: string, data?: Record<string, unknown>): void;
}

/**
 * Structured logger for the background Service Worker and job engine.
 * Emits version-stamped console logs and keeps a bounded in-memory ring buffer.
 */
export function createSwLogger(component: string): SwLogger {
  const emit = (level: SwLogLevel, event: string, data?: Record<string, unknown>): void => {
    const entry: SwLogEntry = {
      timestamp: new Date().toISOString(),
      level,
      component,
      version: SW_BUILD_VERSION,
      event,
      ...(data ? { data } : {}),
    };
    recordEntry(entry);

    const prefix = `[SW ${SW_BUILD_VERSION}][${component}] ${event}`;
    const fn =
      level === "error"
        ? console.error
        : level === "warn"
          ? console.warn
          : level === "debug"
            ? console.debug
            : console.info;

    try {
      if (data && Object.keys(data).length > 0) {
        fn(prefix, data);
      } else {
        fn(prefix);
      }
    } catch {
      // Never let logging break background execution
    }
  };

  return {
    debug: (event, data) => emit("debug", event, data),
    info: (event, data) => emit("info", event, data),
    warn: (event, data) => emit("warn", event, data),
    error: (event, data) => emit("error", event, data),
  };
}
