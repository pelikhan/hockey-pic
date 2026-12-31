import { defineConfig, mergeConfig } from "vitest/config";
import viteConfig from "./vite.config";

export default mergeConfig(
  viteConfig,
  defineConfig({
    test: {
      exclude: [
        "**/node_modules/**",
        "**/dist/**",
        "**/*.integration.test.{ts,tsx}",
        "**/*.full.test.{ts,tsx}",
        "**/*.stress.test.{ts,tsx}",
        "**/*.bench.test.{ts,tsx}",
        "tests/pipelineIntegration.test.ts",
      ],
      env: {
        HOCKEY_PIC_FAST_TESTS: "1",
      },
    },
  }),
);
