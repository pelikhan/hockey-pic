import { lazy, StrictMode, Suspense } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { initBackgroundServiceWorker } from "./background/backgroundClient";
import { clearBrowserData } from "./lib/clearBrowserData";
import { migrateLegacyLocalStorage } from "./lib/storage";

const rootEl = document.getElementById("root");
const params = new URLSearchParams(window.location.search);
if (params.has("rinkrank-update")) {
  const cleanUrl = new URL(window.location.href);
  cleanUrl.searchParams.delete("rinkrank-update");
  history.replaceState(history.state, "", cleanUrl);
}
const doctor = params.get("view") === "doctor";
const emergencyReset = params.get("reset") === "1";
const DoctorPage = lazy(() => import("./components/DoctorPage"));

if (emergencyReset) {
  // Emergency recovery path (`?reset=1`): wipe corrupted SW, caches, and IndexedDB
  // before registering the Service Worker or booting React, then reload cleanly.
  void clearBrowserData(() => {})
    .catch(() => {})
    .finally(() => {
      const cleanUrl = new URL(window.location.href);
      cleanUrl.searchParams.delete("reset");
      window.location.replace(cleanUrl.toString());
    });
} else {
  if (!doctor) {
    initBackgroundServiceWorker();
  }

  // Move old preferences first so the app reads them from IndexedDB, but never wait
  // indefinitely (an older tab can hold the database open during the upgrade).
  const ready = doctor ? Promise.resolve() : Promise.race([
    migrateLegacyLocalStorage().catch(() => {}),
    new Promise((resolve) => setTimeout(resolve, 2000)),
  ]);
  void ready.finally(() => {
    if (rootEl) {
      createRoot(rootEl).render(
        <StrictMode>
          {doctor ? <Suspense fallback={<p>Opening Doctor…</p>}><DoctorPage /></Suspense> : <App />}
        </StrictMode>,
      );
    }
  });
}
