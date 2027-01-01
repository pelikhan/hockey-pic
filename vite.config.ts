import { execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

function resolveBuildVersion(): string {
  if (process.env.VITE_BUILD_VERSION) {
    return process.env.VITE_BUILD_VERSION;
  }
  let pkgVersion = "0.0.0";
  try {
    const pkg = JSON.parse(
      fs.readFileSync(path.resolve(__dirname, "package.json"), "utf8"),
    ) as { version?: string };
    if (pkg.version) pkgVersion = pkg.version;
  } catch {
    // ignore
  }
  let gitSha = "";
  try {
    gitSha = execSync("git rev-parse --short HEAD", {
      cwd: __dirname,
      stdio: ["ignore", "pipe", "ignore"],
    })
      .toString()
      .trim();
  } catch {
    // ignore outside git repo
  }
  const stamp = Date.now().toString(36);
  return gitSha ? `${pkgVersion}-${gitSha}-${stamp}` : `${pkgVersion}-${stamp}`;
}

const SW_BUILD_VERSION = resolveBuildVersion();

export default defineConfig({
  base: "./",
  plugins: [react()],
  define: {
    __SW_BUILD_VERSION__: JSON.stringify(SW_BUILD_VERSION),
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["@huggingface/transformers"],
  },
  build: {
    target: "es2022",
    sourcemap: false,
    rollupOptions: {
      input: {
        main: path.resolve(__dirname, "index.html"),
        sw: path.resolve(__dirname, "src/workers/backgroundServiceWorker.ts"),
      },
      output: {
        entryFileNames: (chunkInfo) =>
          chunkInfo.name === "sw" ? "sw.js" : "assets/[name]-[hash].js",
      },
    },
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
  },
});
