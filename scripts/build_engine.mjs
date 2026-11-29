import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const engineCrate = join(root, "engine-rs");
const workspaceReleaseDir = join(root, "target", "release");
const crateReleaseDir = join(engineCrate, "target", "release");
const distDir = join(root, "engine", "dist", "frameforge-engine");

if (process.platform !== "win32") {
  console.error("FrameForge Rust engine builds are supported only on Windows.");
  process.exit(1);
}

console.log("Building Rust engine (release)...");
const build = spawnSync("cargo", ["build", "--release", "--manifest-path", join(engineCrate, "Cargo.toml")], {
  cwd: root,
  stdio: "inherit",
});
if (build.error) throw build.error;
if (build.status !== 0) process.exit(build.status ?? 1);

const releaseDir = existsSync(join(workspaceReleaseDir, "frameforge-engine.exe"))
  ? workspaceReleaseDir
  : crateReleaseDir;
const exeSrc = join(releaseDir, "frameforge-engine.exe");
if (!existsSync(exeSrc)) {
  console.error(`Missing built engine executable: ${exeSrc}`);
  process.exit(1);
}

rmSync(distDir, { recursive: true, force: true });
mkdirSync(distDir, { recursive: true });
copyFileSync(exeSrc, join(distDir, "frameforge-engine.exe"));

for (const name of readdirSync(releaseDir)) {
  if (name.toLowerCase().endsWith(".dll")) {
    copyFileSync(join(releaseDir, name), join(distDir, name));
  }
}

// Smoke test staged binary
const stagedExe = join(distDir, "frameforge-engine.exe");
const appData = mkdtempSync(join(tmpdir(), "ff-smoke-"));
try {
  const req = `${JSON.stringify({ id: "smoke-health", command: "health", arguments: {} })}\n`;
  const res = spawnSync(stagedExe, [], {
    input: req,
    encoding: "utf-8",
    env: { ...process.env, FRAMEFORGE_APP_DATA: appData },
  });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    console.error("Engine smoke test failed:", res.stderr);
    process.exit(1);
  }
  const parsed = JSON.parse(res.stdout.trim().split(/\r?\n/).pop() || "{}");
  if (parsed.ok !== true || parsed.data?.status !== "ok" || parsed.data?.runtime !== "rust") {
    console.error("Unexpected smoke response:", res.stdout);
    process.exit(1);
  }
} finally {
  rmSync(appData, { recursive: true, force: true });
}

let totalBytes = 0;
for (const name of readdirSync(distDir)) {
  totalBytes += statSync(join(distDir, name)).size;
}
console.log(`Staged Rust engine: ${distDir} (${(totalBytes / 1024 / 1024).toFixed(1)} MiB)`);
