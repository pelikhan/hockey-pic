import type { GrpcErrorDetails, GrpcStatusCodeValue } from "./status";

export const GRPC_PROTOCOL_VERSION = "1";
export const GRPC_WIRE_MAGIC = "hockeypic-grpc/v1" as const;

export type GrpcMetadata = Record<string, string>;

export type GrpcCallType = "unary" | "server_stream" | "client_stream" | "bidi_stream";

/**
 * Structured-clone attachments (Blob, FileSystemDirectoryHandle, ImageBitmap, MessagePort)
 * travel alongside the length-prefixed gRPC frame so large binary photos never need
 * base64 encoding or extra copies across worker boundaries.
 */
export type GrpcAttachments = Record<string, unknown>;

export interface GrpcHeadersFrame {
  magic: typeof GRPC_WIRE_MAGIC;
  kind: "HEADERS";
  streamId: number;
  method: string;
  callType: GrpcCallType;
  metadata: GrpcMetadata;
}

export interface GrpcDataFrame {
  magic: typeof GRPC_WIRE_MAGIC;
  kind: "DATA";
  streamId: number;
  /** Standard 5-byte length-prefixed gRPC frame (1B flags + 4B BE length + UTF-8 JSON payload). */
  frame: Uint8Array;
  attachments?: GrpcAttachments;
}

export interface GrpcHalfCloseFrame {
  magic: typeof GRPC_WIRE_MAGIC;
  kind: "HALF_CLOSE";
  streamId: number;
}

export interface GrpcTrailersFrame {
  magic: typeof GRPC_WIRE_MAGIC;
  kind: "TRAILERS";
  streamId: number;
  status: GrpcStatusCodeValue;
  message: string;
  details?: GrpcErrorDetails;
  metadata: GrpcMetadata;
}

export interface GrpcCancelFrame {
  magic: typeof GRPC_WIRE_MAGIC;
  kind: "CANCEL";
  streamId: number;
  reason?: string;
}

export interface GrpcPingFrame {
  magic: typeof GRPC_WIRE_MAGIC;
  kind: "PING";
  pingId: number;
  sentAtMs: number;
}

export interface GrpcPongFrame {
  magic: typeof GRPC_WIRE_MAGIC;
  kind: "PONG";
  pingId: number;
  sentAtMs: number;
  receivedAtMs: number;
}

export type GrpcWireFrame =
  | GrpcHeadersFrame
  | GrpcDataFrame
  | GrpcHalfCloseFrame
  | GrpcTrailersFrame
  | GrpcCancelFrame
  | GrpcPingFrame
  | GrpcPongFrame;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/**
 * Encodes a message into the standard gRPC 5-byte length-prefixed wire format:
 *   byte 0: compression flag (0 = uncompressed)
 *   bytes 1..4: big-endian uint32 byte length of payload
 *   bytes 5..: UTF-8 serialized payload
 */
export function encodeGrpcFrame(payload: unknown): Uint8Array {
  const body = textEncoder.encode(JSON.stringify(payload ?? null));
  const out = new Uint8Array(5 + body.byteLength);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  out[0] = 0; // uncompressed
  view.setUint32(1, body.byteLength, false);
  out.set(body, 5);
  return out;
}

/**
 * Decodes a 5-byte length-prefixed gRPC frame and validates header & length integrity.
 */
export function decodeGrpcFrame<T = unknown>(frame: Uint8Array): T {
  if (!(frame instanceof Uint8Array) || frame.byteLength < 5) {
    throw new Error("Malformed gRPC frame: shorter than 5-byte header");
  }
  const compressed = frame[0];
  if (compressed !== 0) {
    throw new Error(`Unsupported gRPC compression flag: ${compressed}`);
  }
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const declaredLen = view.getUint32(1, false);
  const actualLen = frame.byteLength - 5;
  if (declaredLen !== actualLen) {
    throw new Error(
      `Malformed gRPC frame: declared length ${declaredLen} does not match payload length ${actualLen}`,
    );
  }
  const text = textDecoder.decode(frame.subarray(5));
  return JSON.parse(text) as T;
}

/**
 * Formats a timeout in milliseconds using the gRPC `grpc-timeout` header syntax (e.g. "5000m").
 */
export function formatGrpcTimeout(ms: number): string {
  const clamped = Math.max(1, Math.round(ms));
  if (clamped % 1000 === 0 && clamped >= 1000) {
    return `${clamped / 1000}S`;
  }
  return `${clamped}m`;
}

/**
 * Parses a gRPC `grpc-timeout` header string (H, M, S, m, u, n) into milliseconds.
 */
export function parseGrpcTimeout(raw: string | undefined): number | null {
  if (!raw) return null;
  const match = /^(\d+)([HMSmun])$/.exec(raw.trim());
  if (!match) return null;
  const value = Number(match[1]);
  if (!Number.isFinite(value) || value < 0) return null;
  switch (match[2]) {
    case "H":
      return value * 3_600_000;
    case "M":
      return value * 60_000;
    case "S":
      return value * 1_000;
    case "m":
      return value;
    case "u":
      return Math.max(1, Math.ceil(value / 1_000));
    case "n":
      return Math.max(1, Math.ceil(value / 1_000_000));
    default:
      return null;
  }
}

export function isGrpcWireFrame(value: unknown): value is GrpcWireFrame {
  if (!value || typeof value !== "object") return false;
  const candidate = value as { magic?: unknown; kind?: unknown };
  return (
    candidate.magic === GRPC_WIRE_MAGIC &&
    typeof candidate.kind === "string" &&
    (candidate.kind === "HEADERS" ||
      candidate.kind === "DATA" ||
      candidate.kind === "HALF_CLOSE" ||
      candidate.kind === "TRAILERS" ||
      candidate.kind === "CANCEL" ||
      candidate.kind === "PING" ||
      candidate.kind === "PONG")
  );
}
