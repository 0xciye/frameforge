import { describe, expect, it } from "vitest";
import { sessionSaveDebounceMs } from "./useSession";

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
