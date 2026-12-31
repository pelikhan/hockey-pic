import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { removeScopedLocalStorage } from "./lib/storage";

removeScopedLocalStorage("onedrive-upload-vault");
const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
