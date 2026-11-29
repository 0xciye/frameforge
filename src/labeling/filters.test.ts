import { describe, expect, it } from "vitest";
import { classShortcuts, hasPendingAi, liveAnnotations, matchesFilter, type FilterableImage } from "./filters";

describe("classShortcuts", () => {
  it("assigns digits 1–9 and unique non-navigation first letters", () => {
    const shortcuts = classShortcuts(["head", "body", "arm", "drone", "neck", "person"]);
    expect(shortcuts.get("1")).toBe(0);
    expect(shortcuts.get("2")).toBe(1);
    expect(shortcuts.get("b")).toBe(1);
    expect(shortcuts.get("p")).toBe(5);
    // Navigation & tool keys a/d/n/h are never bound to classes.
    expect(shortcuts.has("a")).toBe(false);
    expect(shortcuts.has("d")).toBe(false);
    expect(shortcuts.has("n")).toBe(false);
    expect(shortcuts.has("h")).toBe(false);
  });

  it("omits ambiguous first letters and stops digit bindings at 9", () => {
    const names = ["car", "cat", "bus", "c4", "c5", "c6", "c7", "c8", "c9", "zebra"];
    const shortcuts = classShortcuts(names);
    expect(shortcuts.has("c")).toBe(false);
    expect(shortcuts.get("b")).toBe(2);
    expect(shortcuts.get("z")).toBe(9);
    expect(shortcuts.get("9")).toBe(8);
    expect(shortcuts.has("10")).toBe(false);
  });
});

describe("liveAnnotations, hasPendingAi, and matchesFilter", () => {
  const reviewedWithManual: FilterableImage = {
    status: "reviewed",
    annotations: [
      { class_id: 0, source: "manual", review_status: "reviewed" },
      { class_id: 1, source: "ai", review_status: "rejected" },
    ],
  };
  const pendingAiBox: FilterableImage = {
    status: "ready",
    annotations: [{ class_id: 1, source: "ai", review_status: "needs_review" }],
  };
  const pendingNegative: FilterableImage = {
    status: "ready",
    annotations: [],
    negative_candidates: [{ review_status: "needs_review" }],
  };

  it("filters rejected annotations out of liveAnnotations", () => {
    expect(liveAnnotations(reviewedWithManual)).toHaveLength(1);
    expect(liveAnnotations(reviewedWithManual)[0].class_id).toBe(0);
  });

  it("detects pending AI boxes and pending negative candidates", () => {
    expect(hasPendingAi(reviewedWithManual)).toBe(false);
    expect(hasPendingAi(pendingAiBox)).toBe(true);
    expect(hasPendingAi(pendingNegative)).toBe(true);
  });

  it("evaluates all image filters accurately", () => {
    expect(matchesFilter(reviewedWithManual, "all")).toBe(true);
    expect(matchesFilter(reviewedWithManual, "reviewed")).toBe(true);
    expect(matchesFilter(reviewedWithManual, "todo")).toBe(false);
    expect(matchesFilter(reviewedWithManual, "class:0")).toBe(true);
    expect(matchesFilter(reviewedWithManual, "class:1")).toBe(false);

    expect(matchesFilter(pendingAiBox, "todo")).toBe(true);
    expect(matchesFilter(pendingAiBox, "pending")).toBe(true);
    expect(matchesFilter(pendingAiBox, "class:1")).toBe(true);

    expect(matchesFilter(pendingNegative, "pending")).toBe(true);
    expect(matchesFilter(pendingNegative, "class:0")).toBe(false);
  });
});
