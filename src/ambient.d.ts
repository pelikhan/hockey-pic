/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_PUBLISHED_COMMIT_SHA?: string;
}

interface FileSystemPermissionDescriptor {
  mode?: "read" | "readwrite";
}

interface DirectoryPickerOptions {
  id?: string;
  mode?: "read" | "readwrite";
  startIn?:
    | FileSystemHandle
    | "desktop"
    | "documents"
    | "downloads"
    | "music"
    | "pictures"
    | "videos";
}

interface Window {
  showDirectoryPicker?: (
    options?: DirectoryPickerOptions,
  ) => Promise<FileSystemDirectoryHandle>;
}

interface FileSystemHandle {
  queryPermission?: (
    descriptor?: FileSystemPermissionDescriptor,
  ) => Promise<PermissionState>;
  requestPermission?: (
    descriptor?: FileSystemPermissionDescriptor,
  ) => Promise<PermissionState>;
}

interface FileSystemFileHandle {
  move?: {
    (newEntryName: string): Promise<void>;
    (
      destinationDirectory: FileSystemDirectoryHandle,
      newEntryName?: string,
    ): Promise<void>;
  };
}

interface FileSystemDirectoryHandle {
  keys(): AsyncIterableIterator<string>;
  values(): AsyncIterableIterator<
    FileSystemFileHandle | FileSystemDirectoryHandle
  >;
  entries(): AsyncIterableIterator<
    [string, FileSystemFileHandle | FileSystemDirectoryHandle]
  >;
}

interface GPUAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

interface GPUAdapterLike {
  features: ReadonlySet<string>;
  limits: {
    maxBufferSize?: number;
    maxStorageBufferBindingSize?: number;
  };
  info?: GPUAdapterInfoLike;
  requestAdapterInfo?: () => Promise<GPUAdapterInfoLike>;
}

interface GPULike {
  requestAdapter: (options?: {
    powerPreference?: "low-power" | "high-performance";
  }) => Promise<GPUAdapterLike | null>;
}

interface Navigator {
  gpu?: GPULike;
}

interface WorkerNavigator {
  gpu?: GPULike;
}
