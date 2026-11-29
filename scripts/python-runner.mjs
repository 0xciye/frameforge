import { existsSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { dirname, resolve, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const localPython = join(root, ".venv", "Scripts", "python.exe");
const override = process.env.FRAMEFORGE_PYTHON;
const command = override || (existsSync(localPython) ? localPython : "python");
const result = spawnSync(command, process.argv.slice(2), { cwd: root, stdio: "inherit" });

if (result.error) {
  console.error(`Không chạy được Python (${command}): ${result.error.message}`);
  process.exit(1);
}
process.exit(result.status ?? 1);
