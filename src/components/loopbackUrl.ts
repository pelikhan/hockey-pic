/** Returns an error message, or null when `value` is an allowed loopback URL. */
export function validateLoopbackUrl(value: string): string | null {
  let url: URL;
  try {
    url = new URL(value.trim());
  } catch {
    return "Enter a full URL, for example http://127.0.0.1:8000/v1.";
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    return "The URL must start with http:// or https://.";
  }
  if (url.username || url.password) {
    return "Remove the user name and password. Use the API key field instead.";
  }
  if (url.hostname !== "127.0.0.1" && url.hostname !== "localhost") {
    return "Only 127.0.0.1 and localhost are allowed, so photos stay on this Mac.";
  }
  return null;
}
