import { lazy, StrictMode, Suspense } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { initBackgroundServiceWorker } from "./background/backgroundClient";
import { migrateLegacyLocalStorage } from "./lib/storage";

const rootEl = document.getElementById("root");
const doctor = new URLSearchParams(window.location.search).get("view") === "doctor";
const DoctorPage = lazy(() => import("./components/DoctorPage"));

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
