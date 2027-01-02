import { execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

function devServiceWorkerPlugin(): Plugin {
  return {
    name: "hockeypic-dev-service-worker",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const pathname = (req.url ?? "").split("?")[0];
        if (pathname !== "/sw.js" && !pathname.endsWith("/sw.js")) {
          next();
          return;
        }
        try {
          const result = await server.transformRequest(
            "/src/workers/backgroundServiceWorker.ts",
          );
          if (!result) {
            next();
            return;
          }
          res.statusCode = 200;
          res.setHeader("Content-Type", "application/javascript; charset=utf-8");
          res.setHeader("Cache-Control", "no-store");
          res.setHeader("Service-Worker-Allowed", "/");
          res.end(result.code);
        } catch (err) {
          next(err);
        }
      });
    },
  };
}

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

function offlinePlugin(): Plugin {
  return {
    name: "rinkrank-offline",
    apply: "build",
    enforce: "post",
    config() {
      return { define: { __OFFLINE_FILES__: "__RINKRANK_ASSETS__" } };
    },
    generateBundle(_, bundle) {
      const worker = bundle["sw.js"];
      if (worker?.type !== "chunk" || !worker.code.includes("__RINKRANK_ASSETS__")) {
        this.error("Missing offline service worker manifest placeholder");
      }
      const files = [
        ...Object.keys(bundle).filter((file) => file !== "sw.js"),
        "favicon.svg", "privacy.html", "rinkrank-space.mjs", "rinkrank-social.png",
      ];
      worker.code = worker.code.replaceAll("__RINKRANK_ASSETS__", () => JSON.stringify(files));
    },
  };
}

const offline = process.env.VITE_OFFLINE === "true";

export default defineConfig({
  base: "./",
  plugins: [react(), devServiceWorkerPlugin(), offline && offlinePlugin()],
  define: {
    __SW_BUILD_VERSION__: JSON.stringify(SW_BUILD_VERSION),
    __OFFLINE_FILES__: "[]",
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["@huggingface/transformers", "flashraw"],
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
