import type { JerseyReaderFailure } from "../types";

export class JerseyReaderUnavailableError extends Error {
  constructor(readonly kind: JerseyReaderFailure, cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause), { cause });
    this.name = "JerseyReaderUnavailableError";
  }
}
