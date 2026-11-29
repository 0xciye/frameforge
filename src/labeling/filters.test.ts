import { describe, expect, it } from "vitest";
import {
  classShortcuts,
  filterImages,
  hasPendingAi,
  hasPendingAiBoxes,
  hasPendingNegative,
  liveAnnotations,
  matchesFilter,
  parseImageJumpIndex,
  type FilterableImage,
} from "./filters";

describe("classShortcuts", () => {
  it("assigns digits 1–9 and unique non-navigation first letters", () => {
    const shortcuts = classShortcuts(["head", "body", "arm", "drone", "neck", "person"]);
    expect(shortcuts.get("1")).toBe(0);
    expect(shortcuts.get("2")).toBe(1);
    expect(shortcuts.get("b")).toBe(1);
    expect(shortcuts.get("p")).toBe(5);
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

  it("separates pending AI boxes from pending negative candidates", () => {
    expect(hasPendingAi(reviewedWithManual)).toBe(false);
    expect(hasPendingAiBoxes(pendingAiBox)).toBe(true);
    expect(hasPendingNegative(pendingAiBox)).toBe(false);
    expect(hasPendingAiBoxes(pendingNegative)).toBe(false);
    expect(hasPendingNegative(pendingNegative)).toBe(true);
    expect(hasPendingAi(pendingNegative)).toBe(true);
  });

  it("evaluates all image filters including empty_pending separately from pending", () => {
    expect(matchesFilter(reviewedWithManual, "all")).toBe(true);
    expect(matchesFilter(reviewedWithManual, "reviewed")).toBe(true);
    expect(matchesFilter(reviewedWithManual, "todo")).toBe(false);
    expect(matchesFilter(reviewedWithManual, "class:0")).toBe(true);
    expect(matchesFilter(reviewedWithManual, "class:1")).toBe(false);

    expect(matchesFilter(pendingAiBox, "todo")).toBe(true);
    expect(matchesFilter(pendingAiBox, "pending")).toBe(true);
    expect(matchesFilter(pendingAiBox, "empty_pending")).toBe(false);
    expect(matchesFilter(pendingAiBox, "class:1")).toBe(true);

    expect(matchesFilter(pendingNegative, "pending")).toBe(false);
    expect(matchesFilter(pendingNegative, "empty_pending")).toBe(true);
    expect(matchesFilter(pendingNegative, "class:0")).toBe(false);
  });
});

describe("filterImages and parseImageJumpIndex", () => {
  it("parses #N jump queries into 0-based indexes", () => {
    expect(parseImageJumpIndex("#1")).toBe(0);
    expect(parseImageJumpIndex(" #123 ")).toBe(122);
    expect(parseImageJumpIndex("#0")).toBeNull();
    expect(parseImageJumpIndex("frame_123")).toBeNull();
  });

  it("handles filename search and #N jump linearly across 100,000 synthetic images", () => {
    const count = 100_000;
    const images = Array.from({ length: count }, (_, index) => ({
      path: `C:\\dataset\\train_crop_20260728_${String(index + 1).padStart(6, "0")}.png`,
      status: index % 2 === 0 ? "reviewed" : "ready",
    }));

    const jumped = filterImages(images, "all", "#98765");
    expect(jumped).toHaveLength(1);
    expect(jumped[0].path).toContain("098765.png");

    // Matches 005432 plus 054320/054322/054324/054326/054328 (6 even 1-based numbers -> status "ready").
    const searched = filterImages(images, "todo", "05432");
    expect(searched.length).toBe(6);
    expect(searched.every((item) => item.status === "ready")).toBe(true);
  });
});
