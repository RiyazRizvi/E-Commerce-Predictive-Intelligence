/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const API = (globalThis as { process?: { env?: Record<string, string> } }).process?.env?.VITE_API_TARGET ?? "http://127.0.0.1:8765";

export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5273, strictPort: true, proxy: { "/api": API, "/health": API, "/ready": API, "/docs": API, "/openapi.json": API } },
  preview: { host: "127.0.0.1", port: 5273, strictPort: true, proxy: { "/api": API, "/health": API, "/ready": API } },
  test: { environment: "jsdom", globals: true, setupFiles: ["./src/setupTests.ts"], css: false }
});
