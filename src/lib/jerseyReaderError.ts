import type { JerseyReaderFailure } from "../types";

export class JerseyReaderUnavailableError extends Error {
  readonly kind: JerseyReaderFailure;

  constructor(kind: JerseyReaderFailure, cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause), { cause });
    this.kind = kind;
    this.name = "JerseyReaderUnavailableError";
  }
}
