import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { migrateLegacyLocalStorage } from "./lib/storage";

const rootEl = document.getElementById("root");
// Move old preferences first so the app reads them from IndexedDB, but never wait
// indefinitely (an older tab can hold the database open during the upgrade).
void Promise.race([
  migrateLegacyLocalStorage().catch(() => {}),
  new Promise((resolve) => setTimeout(resolve, 2000)),
]).finally(() => {
  if (rootEl) {
    createRoot(rootEl).render(
      <StrictMode>
        <App />
      </StrictMode>,
    );
  }
});
