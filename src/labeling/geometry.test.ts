import { describe, expect, it } from "vitest";
import { boxesAt, clamp, moveBox, resizeBox } from "./geometry";

describe("clamp", () => {
  it("keeps values within bounds", () => {
    expect(clamp(5, 0, 10)).toBe(5);
    expect(clamp(-3, 0, 10)).toBe(0);
    expect(clamp(25, 0, 10)).toBe(10);
  });
});

describe("boxesAt", () => {
  const outer = { id: "body", x_min: 10, y_min: 10, x_max: 110, y_max: 210 };
  const inner = { id: "head", x_min: 40, y_min: 20, x_max: 70, y_max: 50 };
  const outside = { id: "far", x_min: 200, y_min: 200, x_max: 240, y_max: 240 };

  it("orders overlapping hits smallest area first", () => {
    const hits = boxesAt([outer, inner, outside], { x: 50, y: 30 }, 0);
    expect(hits.map((box) => box.id)).toEqual(["head", "body"]);
  });

  it("includes boxes within hit tolerance", () => {
    const hits = boxesAt([inner], { x: 38.5, y: 20 }, 2);
    expect(hits.map((box) => box.id)).toEqual(["head"]);
    expect(boxesAt([inner], { x: 37, y: 20 }, 2)).toEqual([]);
  });
});

describe("moveBox", () => {
  const box = { id: "b1", x_min: 20, y_min: 30, x_max: 70, y_max: 90 };

  it("translates box and clamps to image bounds without shrinking", () => {
    const moved = moveBox(box, { x: 25, y: 35 }, { x: 45, y: 50 }, 200, 200);
    expect(moved).toEqual({ id: "b1", x_min: 40, y_min: 45, x_max: 90, y_max: 105 });

    const clampedRight = moveBox(box, { x: 0, y: 0 }, { x: 500, y: 500 }, 100, 120);
    expect(clampedRight).toEqual({ id: "b1", x_min: 50, y_min: 60, x_max: 100, y_max: 120 });

    const clampedLeft = moveBox(box, { x: 50, y: 50 }, { x: -100, y: -100 }, 100, 120);
    expect(clampedLeft).toEqual({ id: "b1", x_min: 0, y_min: 0, x_max: 50, y_max: 60 });
  });
});

describe("resizeBox", () => {
  const box = { id: "b1", x_min: 20, y_min: 30, x_max: 70, y_max: 90 };

  it("resizes corners and keeps at least 1px size within bounds", () => {
    expect(resizeBox(box, "nw", { x: 10, y: 15 }, 200, 200)).toEqual({
      id: "b1", x_min: 10, y_min: 15, x_max: 70, y_max: 90,
    });
    expect(resizeBox(box, "se", { x: 500, y: 500 }, 100, 120)).toEqual({
      id: "b1", x_min: 20, y_min: 30, x_max: 100, y_max: 120,
    });
    expect(resizeBox(box, "w", { x: 99, y: 50 }, 200, 200).x_min).toBe(69);
    expect(resizeBox(box, "e", { x: 5, y: 50 }, 200, 200).x_max).toBe(21);
    expect(resizeBox(box, "n", { x: 40, y: 99 }, 200, 200).y_min).toBe(89);
    expect(resizeBox(box, "s", { x: 40, y: 10 }, 200, 200).y_max).toBe(31);
  });
});
