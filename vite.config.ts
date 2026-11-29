import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Vite only bundles the frontend into `dist`; the desktop app loads it through Tauri's custom protocol.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
});
