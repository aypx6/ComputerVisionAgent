import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "/ui/",
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/ready": "http://127.0.0.1:8000",
      "/models": "http://127.0.0.1:8000",
      "/detect": "http://127.0.0.1:8000",
      "/warmup": "http://127.0.0.1:8000",
      "/camera": {
        target: "ws://127.0.0.1:8000",
        ws: true,
      },
    },
  },
});
