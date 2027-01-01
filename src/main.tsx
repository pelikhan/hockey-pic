import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { migrateLegacyLocalStorage } from "./lib/storage";

const rootEl = document.getElementById("root");
// Move old preferences first so the app reads them from IndexedDB.
void migrateLegacyLocalStorage().finally(() => {
  if (rootEl) {
    createRoot(rootEl).render(
      <StrictMode>
        <App />
      </StrictMode>,
    );
  }
});
