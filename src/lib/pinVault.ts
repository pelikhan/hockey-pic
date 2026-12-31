import {
  readScopedLocalStorage,
  removeScopedLocalStorage,
  writeScopedLocalStorage,
} from "./storage";

export const ONEDRIVE_VAULT_STORAGE_KEY = "onedrive-upload-vault";

const VAULT_VERSION = 1;
const VAULT_ALGORITHM = "PBKDF2-SHA256-AES-GCM";
const PBKDF2_ITERATIONS = 150_000;
const SALT_BYTES = 16;
const IV_BYTES = 12;
const PIN_PATTERN = /^\d{4,8}$/;

export interface OneDriveCredentials {
  url: string;
  password: string;
  proxyUrl?: string;
}

export interface EncryptedPinVaultRecord {
  v: 1;
  alg: typeof VAULT_ALGORITHM;
  iter: number;
  saltB64: string;
  ivB64: string;
  ctB64: string;
  /** Hostname only (no path, token, or password) so the locked UI can show what is saved. */
  hintHost: string;
  updatedAt: number;
}

export type PinVaultErrorCode =
  | "invalid_pin"
  | "wrong_pin"
  | "missing_vault"
  | "corrupted"
  | "crypto_unavailable";

export class PinVaultError extends Error {
  readonly code: PinVaultErrorCode;

  constructor(message: string, code: PinVaultErrorCode) {
    super(message);
    this.name = "PinVaultError";
    this.code = code;
  }
}

export function isValidNumericPin(pin: string): boolean {
  return PIN_PATTERN.test(pin.trim());
}

function getSubtleCrypto(): SubtleCrypto {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) {
    throw new PinVaultError(
      "Web Crypto API is unavailable in this browser context.",
      "crypto_unavailable",
    );
  }
  return subtle;
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.byteLength; i += 1) {
    binary += String.fromCharCode(bytes[i]!);
  }
  return btoa(binary);
}

function base64ToBytes(b64: string): Uint8Array {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  if (
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength &&
    bytes.buffer instanceof ArrayBuffer
  ) {
    return bytes.buffer;
  }
  return bytes.slice().buffer;
}

function extractSafeHintHost(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl.trim());
    return parsed.hostname || "onedrive";
  } catch {
    return "onedrive";
  }
}

async function deriveAesKeyFromPin(
  pin: string,
  salt: Uint8Array,
  iterations: number,
  usage: KeyUsage[],
): Promise<CryptoKey> {
  const subtle = getSubtleCrypto();
  const encoder = new TextEncoder();
  const baseKey = await subtle.importKey(
    "raw",
    encoder.encode(pin.trim()),
    "PBKDF2",
    false,
    ["deriveKey"],
  );
  return subtle.deriveKey(
    {
      name: "PBKDF2",
      salt: toArrayBuffer(salt),
      iterations,
      hash: "SHA-256",
    },
    baseKey,
    { name: "AES-GCM", length: 256 },
    false,
    usage,
  );
}

function normalizeCredentials(creds: OneDriveCredentials): OneDriveCredentials {
  const url = creds.url.trim();
  const password = creds.password;
  const proxyUrl = creds.proxyUrl?.trim();
  return proxyUrl ? { url, password, proxyUrl } : { url, password };
}

/**
 * Encrypts OneDrive folder URL + password using a 4–8 digit numeric PIN
 * via PBKDF2-SHA256 + AES-GCM-256. Never includes plaintext URL path or password in the envelope.
 */
export async function encryptOneDriveCredentials(
  creds: OneDriveCredentials,
  pin: string,
): Promise<EncryptedPinVaultRecord> {
  const normalizedPin = pin.trim();
  if (!isValidNumericPin(normalizedPin)) {
    throw new PinVaultError(
      "PIN must be 4 to 8 digits (numbers 0–9 only).",
      "invalid_pin",
    );
  }

  const subtle = getSubtleCrypto();
  const normalized = normalizeCredentials(creds);
  const salt = globalThis.crypto.getRandomValues(new Uint8Array(SALT_BYTES));
  const iv = globalThis.crypto.getRandomValues(new Uint8Array(IV_BYTES));
  const key = await deriveAesKeyFromPin(
    normalizedPin,
    salt,
    PBKDF2_ITERATIONS,
    ["encrypt"],
  );

  const plaintext = new TextEncoder().encode(JSON.stringify(normalized));
  const ciphertext = await subtle.encrypt(
    { name: "AES-GCM", iv: toArrayBuffer(iv) },
    key,
    plaintext,
  );

  return {
    v: VAULT_VERSION,
    alg: VAULT_ALGORITHM,
    iter: PBKDF2_ITERATIONS,
    saltB64: bytesToBase64(salt),
    ivB64: bytesToBase64(iv),
    ctB64: bytesToBase64(new Uint8Array(ciphertext)),
    hintHost: extractSafeHintHost(normalized.url),
    updatedAt: Date.now(),
  };
}

/**
 * Decrypts an encrypted OneDrive credential record using the user's numeric PIN.
 */
export async function decryptOneDriveCredentials(
  record: EncryptedPinVaultRecord,
  pin: string,
): Promise<OneDriveCredentials> {
  const normalizedPin = pin.trim();
  if (!isValidNumericPin(normalizedPin)) {
    throw new PinVaultError(
      "PIN must be 4 to 8 digits (numbers 0–9 only).",
      "invalid_pin",
    );
  }

  let salt: Uint8Array;
  let iv: Uint8Array;
  let ciphertext: Uint8Array;
  try {
    salt = base64ToBytes(record.saltB64);
    iv = base64ToBytes(record.ivB64);
    ciphertext = base64ToBytes(record.ctB64);
  } catch {
    throw new PinVaultError("Saved OneDrive vault is corrupted.", "corrupted");
  }

  const subtle = getSubtleCrypto();
  const iterations =
    Number.isFinite(record.iter) && record.iter >= 10_000
      ? record.iter
      : PBKDF2_ITERATIONS;
  const key = await deriveAesKeyFromPin(normalizedPin, salt, iterations, [
    "decrypt",
  ]);

  let decryptedBuffer: ArrayBuffer;
  try {
    decryptedBuffer = await subtle.decrypt(
      { name: "AES-GCM", iv: toArrayBuffer(iv) },
      key,
      toArrayBuffer(ciphertext),
    );
  } catch {
    throw new PinVaultError(
      "Incorrect PIN. Please check your numbers and try again.",
      "wrong_pin",
    );
  }

  try {
    const parsed = JSON.parse(
      new TextDecoder().decode(decryptedBuffer),
    ) as Partial<OneDriveCredentials>;
    if (
      typeof parsed?.url !== "string" ||
      typeof parsed?.password !== "string"
    ) {
      throw new Error("Invalid vault payload");
    }
    return normalizeCredentials({
      url: parsed.url,
      password: parsed.password,
      proxyUrl:
        typeof parsed.proxyUrl === "string" ? parsed.proxyUrl : undefined,
    });
  } catch {
    throw new PinVaultError("Saved OneDrive vault is corrupted.", "corrupted");
  }
}

export function isEncryptedPinVaultRecord(
  value: unknown,
): value is EncryptedPinVaultRecord {
  if (!value || typeof value !== "object") {
    return false;
  }
  const rec = value as Record<string, unknown>;
  return (
    rec.v === VAULT_VERSION &&
    rec.alg === VAULT_ALGORITHM &&
    typeof rec.iter === "number" &&
    typeof rec.saltB64 === "string" &&
    typeof rec.ivB64 === "string" &&
    typeof rec.ctB64 === "string" &&
    typeof rec.hintHost === "string" &&
    typeof rec.updatedAt === "number"
  );
}

export function loadEncryptedOneDriveVaultRecord(): EncryptedPinVaultRecord | null {
  const raw = readScopedLocalStorage(ONEDRIVE_VAULT_STORAGE_KEY);
  if (!raw) {
    return null;
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    return isEncryptedPinVaultRecord(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

export async function saveEncryptedOneDriveVault(
  creds: OneDriveCredentials,
  pin: string,
): Promise<EncryptedPinVaultRecord> {
  const encrypted = await encryptOneDriveCredentials(creds, pin);
  writeScopedLocalStorage(ONEDRIVE_VAULT_STORAGE_KEY, JSON.stringify(encrypted));
  return encrypted;
}

export async function unlockOneDriveVault(
  pin: string,
): Promise<OneDriveCredentials> {
  const record = loadEncryptedOneDriveVaultRecord();
  if (!record) {
    throw new PinVaultError(
      "No saved OneDrive location found in this browser.",
      "missing_vault",
    );
  }
  return decryptOneDriveCredentials(record, pin);
}

export function clearOneDriveVault(): void {
  removeScopedLocalStorage(ONEDRIVE_VAULT_STORAGE_KEY);
}
