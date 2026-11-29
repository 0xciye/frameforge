export type Point = { x: number; y: number };
export type ResizeHandle = "n" | "ne" | "e" | "se" | "s" | "sw" | "w" | "nw";
export type BoxBounds = { x_min: number; y_min: number; x_max: number; y_max: number };

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Boxes under a point, smallest first, so a head inside a body box or a box under another stays reachable. */
export function boxesAt<T extends BoxBounds>(annotations: T[], point: Point, tolerance: number): T[] {
  return annotations
    .filter((item) => point.x >= item.x_min - tolerance && point.x <= item.x_max + tolerance
      && point.y >= item.y_min - tolerance && point.y <= item.y_max + tolerance)
    .sort((left, right) => (left.x_max - left.x_min) * (left.y_max - left.y_min) - (right.x_max - right.x_min) * (right.y_max - right.y_min));
}

export function moveBox<T extends BoxBounds>(box: T, start: Point, current: Point, width: number, height: number): T {
  const boxWidth = box.x_max - box.x_min;
  const boxHeight = box.y_max - box.y_min;
  const x_min = clamp(box.x_min + current.x - start.x, 0, width - boxWidth);
  const y_min = clamp(box.y_min + current.y - start.y, 0, height - boxHeight);
  return { ...box, x_min, y_min, x_max: x_min + boxWidth, y_max: y_min + boxHeight };
}

export function resizeBox<T extends BoxBounds>(box: T, handle: ResizeHandle, point: Point, width: number, height: number): T {
  const next = { ...box };
  if (handle.includes("w")) next.x_min = clamp(point.x, 0, box.x_max - 1);
  if (handle.includes("e")) next.x_max = clamp(point.x, box.x_min + 1, width);
  if (handle.includes("n")) next.y_min = clamp(point.y, 0, box.y_max - 1);
  if (handle.includes("s")) next.y_max = clamp(point.y, box.y_min + 1, height);
  return next;
}
