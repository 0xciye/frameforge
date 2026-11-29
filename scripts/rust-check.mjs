import { mkdirSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// Mirror CI's placeholder `engine/dist` directory so `cargo check` and `cargo test`
// work locally before running `pnpm build:engine`. Release/portable builds still
// build and smoke-test the real packaged engine.
const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(join(root, "engine", "dist"), { recursive: true });

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("Usage: node scripts/rust-check.mjs <cargo-args...>");
  process.exit(1);
}

const result = spawnSync("cargo", args, { cwd: root, stdio: "inherit" });
if (result.error) {
  console.error(`Không chạy được cargo: ${result.error.message}`);
  process.exit(1);
}
process.exit(result.status ?? 1);
