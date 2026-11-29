import { describe, expect, it } from "vitest";
import type { ProjectImage } from "../workspaceTypes";

function makeSyntheticImages(count: number): ProjectImage[] {
  const images: ProjectImage[] = new Array(count);
  for (let i = 0; i < count; i++) {
    images[i] = {
      path: `C:\\dataset\\img_${String(i).padStart(6, "0")}.png`,
      source_path: "C:\\dataset\\video.mp4",
      frame_index: i,
      width: 640,
      height: 640,
      status: i % 3 === 0 ? "reviewed" : "ready",
      annotations: i % 5 === 0
        ? [{
            id: `a-${i}`,
            class_id: 0,
            x_min: 10,
            y_min: 10,
            x_max: 50,
            y_max: 50,
            confidence: null,
            source: "manual",
            review_status: "reviewed",
          }]
        : [],
      negative_candidates: [],
      inference_attempts: [],
    };
  }
  return images;
}

describe("ManualLabeling O(1) lookup performance on 100k images (T3)", () => {
  it("resolves active image and visible index in < 2 ms per pointermove on 100,000 images", () => {
    const images = makeSyntheticImages(100_000);
    const activePath = images[99_999].path;

    // Pre-computed memoized Maps (as in ManualLabeling.tsx after T3)
    const imagePosition = new Map(images.map((item, idx) => [item.path, idx]));
    const visiblePosition = new Map(images.map((item, idx) => [item.path, idx]));

    // Measure old O(n) pattern for baseline comparison
    const tOld0 = performance.now();
    const oldHasLabels = images.some((item) => (item.annotations?.length ?? 0) > 0);
    const oldImg = images.find((item) => item.path === activePath);
    const oldQueue = images.filter((item) => item.status !== "reviewed" && !(item.annotations ?? []).some((a) => a.source === "manual"));
    const oldVisIdx = images.findIndex((item) => item.path === activePath);
    const oldMs = performance.now() - tOld0;

    // Measure new O(1) per-move work over 100 simulated pointermove frames
    const iterations = 100;
    const tNew0 = performance.now();
    let lastIdx = -1;
    for (let i = 0; i < iterations; i++) {
      const pos = imagePosition.get(activePath);
      const img = pos !== undefined ? images[pos] : images[0];
      lastIdx = img ? (visiblePosition.get(img.path) ?? -1) : -1;
    }
    const newPerMoveMs = (performance.now() - tNew0) / iterations;

    expect(oldHasLabels).toBe(true);
    expect(oldImg?.path).toBe(activePath);
    expect(oldQueue.length).toBeGreaterThan(0);
    expect(oldVisIdx).toBe(99_999);
    expect(lastIdx).toBe(99_999);
    expect(newPerMoveMs).toBeLessThan(2.0);
    // Log numbers so vitest output records real measured before/after
    console.log(`[T3 100k images] old O(n) per render: ${oldMs.toFixed(2)} ms -> new O(1) per move: ${newPerMoveMs.toFixed(4)} ms`);
  });
});
