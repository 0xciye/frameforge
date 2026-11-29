import { describe, expect, it } from "vitest";
import { SESSION_SAVE_MAX_WAIT_MS, sessionSaveDebounceMs, sessionSaveDelayMs } from "./useSession";

describe("sessionSaveDebounceMs (T10)", () => {
  it("keeps 900 ms for light snapshots regardless of project size", () => {
    expect(sessionSaveDebounceMs(0, true)).toBe(900);
    expect(sessionSaveDebounceMs(50000, true)).toBe(900);
  });

  it("scales debounce interval for large unsaved/dirty snapshots", () => {
    expect(sessionSaveDebounceMs(500, false)).toBe(900);
    expect(sessionSaveDebounceMs(2000, false)).toBe(2500);
    expect(sessionSaveDebounceMs(10000, false)).toBe(5000);
  });
});

describe("sessionSaveDelayMs", () => {
  it("uses the debounce while the first change is recent", () => {
    expect(sessionSaveDelayMs(5000, 1000, 1000)).toBe(5000);
  });

  it("never waits past the cap when changes keep arriving", () => {
    expect(sessionSaveDelayMs(5000, 0, SESSION_SAVE_MAX_WAIT_MS - 2000)).toBe(2000);
    expect(sessionSaveDelayMs(5000, 0, SESSION_SAVE_MAX_WAIT_MS + 3000)).toBe(0);
  });
});
