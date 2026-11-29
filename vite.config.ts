import { readFileSync } from "node:fs";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const { version } = JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf-8")) as { version: string };

// Vite only bundles the frontend into `dist`; the desktop app loads it through Tauri's custom protocol.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  define: {
    // The header shows the app version from package.json instead of a hard-coded label.
    __APP_VERSION__: JSON.stringify(version),
  },
});
