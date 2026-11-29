export type GridTileRect = { x: number; y: number; width: number; height: number };

/** Mirrors engine `media._axis_starts` pixel-for-pixel so the preview grid matches extracted tiles. */
export function axisStarts(source: number, windowSize: number, overlap: number): number[] {
  if (source <= windowSize) return [0];
  const clampedOverlap = Math.min(0.9, Math.max(0, Number.isFinite(overlap) ? overlap : 0));
  const stride = Math.max(1, Math.trunc(windowSize * (1 - clampedOverlap)));
  const starts: number[] = [];
  const limit = source - windowSize;
  for (let pos = 0; pos <= limit; pos += stride) {
    starts.push(pos);
  }
  if (starts[starts.length - 1] !== limit) {
    starts.push(limit);
  }
  return starts;
}

export function gridCropRects(
  sourceWidth: number,
  sourceHeight: number,
  tileWidth: number,
  tileHeight: number,
  overlapX: number,
  overlapY: number,
): GridTileRect[] {
  if (sourceWidth <= 0 || sourceHeight <= 0 || tileWidth <= 0 || tileHeight <= 0) return [];
  const xs = axisStarts(sourceWidth, tileWidth, overlapX);
  const ys = axisStarts(sourceHeight, tileHeight, overlapY);
  const clippedWidth = Math.min(sourceWidth, tileWidth);
  const clippedHeight = Math.min(sourceHeight, tileHeight);
  const rects: GridTileRect[] = [];
  for (const y of ys) {
    for (const x of xs) {
      rects.push({ x, y, width: clippedWidth, height: clippedHeight });
    }
  }
  return rects;
}
