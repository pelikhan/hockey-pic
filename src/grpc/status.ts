/**
 * Canonical gRPC status codes (per https://grpc.io/docs/guides/status-codes/).
 */
export const GrpcStatusCode = {
  OK: 0,
  CANCELLED: 1,
  UNKNOWN: 2,
  INVALID_ARGUMENT: 3,
  DEADLINE_EXCEEDED: 4,
  NOT_FOUND: 5,
  ALREADY_EXISTS: 6,
  PERMISSION_DENIED: 7,
  RESOURCE_EXHAUSTED: 8,
  FAILED_PRECONDITION: 9,
  ABORTED: 10,
  OUT_OF_RANGE: 11,
  UNIMPLEMENTED: 12,
  INTERNAL: 13,
  UNAVAILABLE: 14,
  DATA_LOSS: 15,
  UNAUTHENTICATED: 16,
} as const;

export type GrpcStatusCodeValue = (typeof GrpcStatusCode)[keyof typeof GrpcStatusCode];

const STATUS_NAMES: Record<GrpcStatusCodeValue, string> = {
  [GrpcStatusCode.OK]: "OK",
  [GrpcStatusCode.CANCELLED]: "CANCELLED",
  [GrpcStatusCode.UNKNOWN]: "UNKNOWN",
  [GrpcStatusCode.INVALID_ARGUMENT]: "INVALID_ARGUMENT",
  [GrpcStatusCode.DEADLINE_EXCEEDED]: "DEADLINE_EXCEEDED",
  [GrpcStatusCode.NOT_FOUND]: "NOT_FOUND",
  [GrpcStatusCode.ALREADY_EXISTS]: "ALREADY_EXISTS",
  [GrpcStatusCode.PERMISSION_DENIED]: "PERMISSION_DENIED",
  [GrpcStatusCode.RESOURCE_EXHAUSTED]: "RESOURCE_EXHAUSTED",
  [GrpcStatusCode.FAILED_PRECONDITION]: "FAILED_PRECONDITION",
  [GrpcStatusCode.ABORTED]: "ABORTED",
  [GrpcStatusCode.OUT_OF_RANGE]: "OUT_OF_RANGE",
  [GrpcStatusCode.UNIMPLEMENTED]: "UNIMPLEMENTED",
  [GrpcStatusCode.INTERNAL]: "INTERNAL",
  [GrpcStatusCode.UNAVAILABLE]: "UNAVAILABLE",
  [GrpcStatusCode.DATA_LOSS]: "DATA_LOSS",
  [GrpcStatusCode.UNAUTHENTICATED]: "UNAUTHENTICATED",
};

export function grpcStatusName(code: GrpcStatusCodeValue): string {
  return STATUS_NAMES[code] ?? "UNKNOWN";
}

export function isRetryableGrpcStatus(code: GrpcStatusCodeValue): boolean {
  return (
    code === GrpcStatusCode.UNAVAILABLE ||
    code === GrpcStatusCode.DEADLINE_EXCEEDED ||
    code === GrpcStatusCode.RESOURCE_EXHAUSTED ||
    code === GrpcStatusCode.ABORTED
  );
}

export interface GrpcErrorDetails {
  reason?: string;
  mediaUnavailable?: boolean;
  retryAfterMs?: number;
  [key: string]: unknown;
}

export class GrpcError extends Error {
  readonly code: GrpcStatusCodeValue;
  readonly details?: GrpcErrorDetails;
  readonly metadata?: Record<string, string>;

  constructor(
    code: GrpcStatusCodeValue,
    message: string,
    details?: GrpcErrorDetails,
    metadata?: Record<string, string>,
  ) {
    super(message || grpcStatusName(code));
    this.name = "GrpcError";
    this.code = code;
    this.details = details;
    this.metadata = metadata;
  }

  get retryable(): boolean {
    return isRetryableGrpcStatus(this.code);
  }
}

export function toGrpcError(
  err: unknown,
  fallbackCode: GrpcStatusCodeValue = GrpcStatusCode.INTERNAL,
): GrpcError {
  if (err instanceof GrpcError) return err;
  if (err instanceof DOMException && err.name === "AbortError") {
    return new GrpcError(GrpcStatusCode.CANCELLED, err.message || "Call cancelled");
  }
  if (err instanceof Error) {
    return new GrpcError(fallbackCode, err.message || err.name);
  }
  return new GrpcError(fallbackCode, String(err));
}
