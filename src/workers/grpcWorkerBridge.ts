import {
  GrpcServer,
  isGrpcConnectHandshake,
  MessagePortGrpcTransport,
  registerWorkerExecutionService,
  type WorkerExecutionServiceHandlers,
} from "../grpc";

/**
 * Checks whether an incoming worker `MessageEvent` is a gRPC `MessagePort` handshake.
 * If so, attaches a `GrpcServer` hosting `WorkerExecutionService` to the transferred port
 * and returns `true` so the worker's legacy message handler skips it.
 */
export function tryHandleGrpcWorkerConnect(
  data: unknown,
  handlers: WorkerExecutionServiceHandlers,
): boolean {
  if (!isGrpcConnectHandshake(data)) {
    return false;
  }
  const server = new GrpcServer();
  registerWorkerExecutionService(server, handlers);
  const transport = new MessagePortGrpcTransport(data.port);
  server.attachTransport(transport);
  return true;
}
