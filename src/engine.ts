import { invoke } from "@tauri-apps/api/core";

export function makeRequestId(prefix = "ff"): string {
  return globalThis.crypto?.randomUUID?.() ?? `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function engineRequest<T>(
  command: string,
  args: Record<string, unknown> = {},
  id: string = makeRequestId(),
): Promise<T> {
  return invoke<T>("engine_request", {
    request: { id, command, arguments: args },
  });
}

export function cancelEngineRequest(requestId: string): Promise<boolean> {
  return invoke<boolean>("cancel_engine_request", { requestId });
}

export function openDirectory(path: string): Promise<void> {
  return invoke<void>("open_directory", { path });
}

export async function copyPathToClipboard(path: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(path);
    return true;
  } catch {
    return false;
  }
}
