import { describe, expect, it } from "vitest";
import { axisStarts, gridCropRects } from "./extractGrid";

describe("axisStarts and gridCropRects", () => {
  it("returns [0] when source fits inside one window", () => {
    expect(axisStarts(320, 640, 0.2)).toEqual([0]);
    expect(axisStarts(640, 640, 0.2)).toEqual([0]);
  });

  it("matches the engine axis_starts stride and final tile alignment", () => {
    // 1920px with 640px tile and 0.2 overlap => stride = int(640 * 0.8) = 512 => starts [0, 512, 1024, 1280]
    expect(axisStarts(1920, 640, 0.2)).toEqual([0, 512, 1024, 1280]);
    // 1080px with 640px tile and 0.2 overlap => stride = 512 => range(0, 441, 512) = [0], append 440
    expect(axisStarts(1080, 640, 0.2)).toEqual([0, 440]);
  });

  it("produces full grid tiles in row-major order", () => {
    const tiles = gridCropRects(1920, 1080, 640, 640, 0.2, 0.2);
    expect(tiles).toHaveLength(8);
    expect(tiles[0]).toEqual({ x: 0, y: 0, width: 640, height: 640 });
    expect(tiles[7]).toEqual({ x: 1280, y: 440, width: 640, height: 640 });
  });
});
