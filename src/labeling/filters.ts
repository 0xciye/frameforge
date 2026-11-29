export type FilterableAnnotation = {
  class_id: number;
  source: "manual" | "ai";
  review_status: "unreviewed" | "needs_review" | "reviewed" | "rejected";
};

export type FilterableNegativeCandidate = {
  review_status: "needs_review" | "confirmed_negative" | "rejected";
};

export type FilterableImage<
  A extends FilterableAnnotation = FilterableAnnotation,
  N extends FilterableNegativeCandidate = FilterableNegativeCandidate,
> = {
  path?: string;
  status: string;
  annotations?: A[];
  negative_candidates?: N[];
};

export type ImageFilter = "all" | "todo" | "reviewed" | "pending" | "empty_pending" | `class:${number}`;

export const NAVIGATION_KEYS = new Set(["a", "d", "n", "v", "w", "h", "e"]);

export function liveAnnotations<A extends FilterableAnnotation>(image: FilterableImage<A>): A[] {
  return (image.annotations ?? []).filter((annotation) => annotation.review_status !== "rejected");
}

export function hasPendingAiBoxes(image: FilterableImage): boolean {
  return (image.annotations ?? []).some((annotation) => annotation.source === "ai" && annotation.review_status === "needs_review");
}

export function hasPendingNegative(image: FilterableImage): boolean {
  return (image.negative_candidates ?? []).some((candidate) => candidate.review_status === "needs_review");
}

export function hasPendingAi(image: FilterableImage): boolean {
  return hasPendingAiBoxes(image) || hasPendingNegative(image);
}

export function matchesFilter(image: FilterableImage, filter: ImageFilter): boolean {
  if (filter === "all") return true;
  if (filter === "todo") return image.status !== "reviewed";
  if (filter === "reviewed") return image.status === "reviewed";
  if (filter === "pending") return hasPendingAiBoxes(image);
  if (filter === "empty_pending") return hasPendingNegative(image);
  const classId = Number(filter.slice("class:".length));
  return liveAnnotations(image).some((annotation) => annotation.class_id === classId);
}

/** Parses `#123` jump queries into a 0-based index, or returns null for normal filename searches. */
export function parseImageJumpIndex(query: string): number | null {
  const match = query.trim().match(/^#\s*(\d+)$/);
  if (!match) return null;
  const oneBased = Number(match[1]);
  return Number.isSafeInteger(oneBased) && oneBased >= 1 ? oneBased - 1 : null;
}

function baseName(path: string): string {
  const slash = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
  return slash >= 0 ? path.slice(slash + 1) : path;
}

/** Linear O(n) image filter combining status/class filter and filename or `#N` search query. */
export function filterImages<T extends FilterableImage & { path: string }>(
  images: readonly T[],
  filter: ImageFilter,
  query: string,
): T[] {
  const trimmed = query.trim();
  const jumpIndex = parseImageJumpIndex(trimmed);
  if (jumpIndex !== null) {
    const target = images[jumpIndex];
    return target && matchesFilter(target, filter) ? [target] : [];
  }
  const needle = trimmed.toLocaleLowerCase("vi-VN");
  const result: T[] = [];
  for (let i = 0; i < images.length; i += 1) {
    const item = images[i];
    if (!matchesFilter(item, filter)) continue;
    if (needle && !baseName(item.path).toLocaleLowerCase("vi-VN").includes(needle)) continue;
    result.push(item);
  }
  return result;
}

/** Class keys: 1–9 in class ID order, plus a class name's first letter when no other class starts with it. */
export function classShortcuts(classNames: string[]): Map<string, number> {
  const keys = new Map<string, number>();
  classNames.slice(0, 9).forEach((_, classId) => keys.set(String(classId + 1), classId));
  const byLetter = new Map<string, number[]>();
  classNames.forEach((name, classId) => {
    const letter = name.trim().charAt(0).toLocaleLowerCase("vi-VN");
    if (/^\p{L}$/u.test(letter)) byLetter.set(letter, [...(byLetter.get(letter) ?? []), classId]);
  });
  for (const [letter, ids] of byLetter) if (ids.length === 1 && !NAVIGATION_KEYS.has(letter)) keys.set(letter, ids[0]);
  return keys;
}
