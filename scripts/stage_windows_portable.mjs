import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const release = join(root, "src-tauri", "target", "release");
const appDir = join(release, "FrameForge");
const engineDist = join(root, "engine", "dist");
const executable = join(release, "frameforge.exe");

if (!existsSync(executable)) {
  console.error(`Tauri executable was not found: ${executable}`);
  process.exit(1);
}

rmSync(appDir, { recursive: true, force: true });
mkdirSync(appDir, { recursive: true });
cpSync(executable, join(appDir, "frameforge.exe"));
cpSync(engineDist, join(appDir, "engine-runtime"), { recursive: true });
console.log(`Staged portable app folder: ${appDir}`);
