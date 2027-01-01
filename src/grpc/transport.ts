import { isGrpcWireFrame, type GrpcWireFrame } from "./framing";

export const GRPC_CONNECT_TYPE = "hockeypic:grpc:connect" as const;

export interface GrpcConnectHandshake {
  type: typeof GRPC_CONNECT_TYPE;
  role: "page" | "service_worker" | "metrics_worker" | "compute_worker" | "inference_worker";
  clientId?: string;
  port: MessagePort;
}

export function isGrpcConnectHandshake(data: unknown): data is GrpcConnectHandshake {
  if (!data || typeof data !== "object") return false;
  const candidate = data as Partial<GrpcConnectHandshake>;
  return candidate.type === GRPC_CONNECT_TYPE && Boolean(candidate.port);
}

/**
 * Low-level bidirectional frame transport used by GrpcChannel and GrpcServer.
 */
export interface GrpcTransport {
  readonly closed: boolean;
  send(frame: GrpcWireFrame, transfer?: Transferable[]): void;
  onMessage(listener: (frame: GrpcWireFrame) => void): () => void;
  onClose(listener: (reason?: string) => void): () => void;
  close(reason?: string): void;
}

export interface MessagePortLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
  removeEventListener(type: "message", listener: (event: MessageEvent) => void): void;
  addEventListener(type: "messageerror", listener: () => void): void;
  removeEventListener(type: "messageerror", listener: () => void): void;
  start?: () => void;
  close?: () => void;
}

/**
 * Wraps a browser MessagePort (or Worker/DedicatedWorkerGlobalScope) as a GrpcTransport.
 * Automatically collects Transferable objects (MessagePort, ImageBitmap) from attachments
 * unless an explicit transfer list is supplied.
 */
export class MessagePortGrpcTransport implements GrpcTransport {
  private _closed = false;
  private readonly messageListeners = new Set<(frame: GrpcWireFrame) => void>();
  private readonly closeListeners = new Set<(reason?: string) => void>();
  private readonly handleMessage: (event: MessageEvent) => void;
  private readonly handleMessageError: () => void;

  constructor(private readonly port: MessagePortLike) {
    this.handleMessage = (event: MessageEvent) => {
      if (this._closed) return;
      if (!isGrpcWireFrame(event.data)) return;
      for (const listener of this.messageListeners) {
        try {
          listener(event.data);
        } catch {
          // Listener errors must never tear down the transport loop.
        }
      }
    };
    this.handleMessageError = () => {
      this.close("MessagePort deserialization error");
    };
    this.port.addEventListener("message", this.handleMessage);
    this.port.addEventListener("messageerror", this.handleMessageError);
    this.port.start?.();
  }

  get closed(): boolean {
    return this._closed;
  }

  send(frame: GrpcWireFrame, transfer?: Transferable[]): void {
    if (this._closed) {
      throw new Error("Cannot send on closed gRPC transport");
    }
    const transferList = transfer ?? collectTransferables(frame);
    if (transferList.length > 0) {
      this.port.postMessage(frame, transferList);
    } else {
      this.port.postMessage(frame);
    }
  }

  onMessage(listener: (frame: GrpcWireFrame) => void): () => void {
    this.messageListeners.add(listener);
    return () => {
      this.messageListeners.delete(listener);
    };
  }

  onClose(listener: (reason?: string) => void): () => void {
    this.closeListeners.add(listener);
    return () => {
      this.closeListeners.delete(listener);
    };
  }

  close(reason?: string): void {
    if (this._closed) return;
    this._closed = true;
    this.port.removeEventListener("message", this.handleMessage);
    this.port.removeEventListener("messageerror", this.handleMessageError);
    try {
      this.port.close?.();
    } catch {
      // ignore
    }
    for (const listener of this.closeListeners) {
      try {
        listener(reason);
      } catch {
        // ignore
      }
    }
    this.messageListeners.clear();
    this.closeListeners.clear();
  }
}

function collectTransferables(frame: GrpcWireFrame): Transferable[] {
  if (frame.kind !== "DATA" || !frame.attachments) return [];
  const out: Transferable[] = [];
  for (const value of Object.values(frame.attachments)) {
    if (typeof MessagePort !== "undefined" && value instanceof MessagePort) {
      out.push(value);
    } else if (typeof ImageBitmap !== "undefined" && value instanceof ImageBitmap) {
      out.push(value);
    }
  }
  return out;
}

/**
 * Creates a full-duplex in-memory gRPC transport pair.
 * Used for deterministic unit/resilience tests and graceful fallback when Service Workers
 * are unavailable in the current environment.
 */
export function createInMemoryGrpcPair(): [GrpcTransport, GrpcTransport] {
  const createSide = (): {
    transport: GrpcTransport;
    deliver: (frame: GrpcWireFrame) => void;
    peerClosed: (reason?: string) => void;
    setPeer: (
      deliver: (frame: GrpcWireFrame) => void,
      notifyClose: (reason?: string) => void,
    ) => void;
  } => {
    let closed = false;
    const messageListeners = new Set<(frame: GrpcWireFrame) => void>();
    const closeListeners = new Set<(reason?: string) => void>();
    let peerDeliver: ((frame: GrpcWireFrame) => void) | null = null;
    let peerNotifyClose: ((reason?: string) => void) | null = null;

    const finalizeClose = (reason?: string, notifyPeer = false) => {
      if (closed) return;
      closed = true;
      for (const listener of closeListeners) {
        try {
          listener(reason);
        } catch {
          // ignore
        }
      }
      messageListeners.clear();
      closeListeners.clear();
      if (notifyPeer && peerNotifyClose) {
        const fn = peerNotifyClose;
        queueMicrotask(() => fn(reason));
      }
    };

    const transport: GrpcTransport = {
      get closed() {
        return closed;
      },
      send(frame) {
        if (closed) {
          throw new Error("Cannot send on closed in-memory gRPC transport");
        }
        const deliver = peerDeliver;
        if (!deliver) return;
        // Clone the wire byte slice so sender mutations cannot corrupt in-flight frames.
        const clonedFrame: GrpcWireFrame =
          frame.kind === "DATA"
            ? { ...frame, frame: new Uint8Array(frame.frame) }
            : { ...frame };
        queueMicrotask(() => deliver(clonedFrame));
      },
      onMessage(listener) {
        messageListeners.add(listener);
        return () => {
          messageListeners.delete(listener);
        };
      },
      onClose(listener) {
        closeListeners.add(listener);
        return () => {
          closeListeners.delete(listener);
        };
      },
      close(reason) {
        finalizeClose(reason, true);
      },
    };

    return {
      transport,
      deliver(frame) {
        if (closed) return;
        for (const listener of messageListeners) {
          try {
            listener(frame);
          } catch {
            // isolate listener errors
          }
        }
      },
      peerClosed(reason) {
        finalizeClose(reason, false);
      },
      setPeer(deliver, notifyClose) {
        peerDeliver = deliver;
        peerNotifyClose = notifyClose;
      },
    };
  };

  const a = createSide();
  const b = createSide();
  a.setPeer(b.deliver, b.peerClosed);
  b.setPeer(a.deliver, a.peerClosed);
  return [a.transport, b.transport];
}

/**
 * Establishes a dedicated MessageChannel gRPC transport with a target that accepts
 * `{ type: GRPC_CONNECT_TYPE, role, port }` via postMessage (ServiceWorker or Worker).
 */
export function connectGrpcMessageChannel(
  target: { postMessage(message: unknown, transfer?: Transferable[]): void },
  role: GrpcConnectHandshake["role"],
  clientId?: string,
): MessagePortGrpcTransport {
  const channel = new MessageChannel();
  const handshake: GrpcConnectHandshake = {
    type: GRPC_CONNECT_TYPE,
    role,
    ...(clientId ? { clientId } : {}),
    port: channel.port2,
  };
  target.postMessage(handshake, [channel.port2]);
  return new MessagePortGrpcTransport(channel.port1);
}
