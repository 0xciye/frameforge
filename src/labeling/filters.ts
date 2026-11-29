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
  status: string;
  annotations?: A[];
  negative_candidates?: N[];
};

export type ImageFilter = "all" | "todo" | "reviewed" | "pending" | `class:${number}`;

export const NAVIGATION_KEYS = new Set(["a", "d", "n", "h"]);

export function liveAnnotations<A extends FilterableAnnotation>(image: FilterableImage<A>): A[] {
  return (image.annotations ?? []).filter((annotation) => annotation.review_status !== "rejected");
}

export function hasPendingAi(image: FilterableImage): boolean {
  return (image.annotations ?? []).some((annotation) => annotation.source === "ai" && annotation.review_status === "needs_review")
    || (image.negative_candidates ?? []).some((candidate) => candidate.review_status === "needs_review");
}

export function matchesFilter(image: FilterableImage, filter: ImageFilter): boolean {
  if (filter === "all") return true;
  if (filter === "todo") return image.status !== "reviewed";
  if (filter === "reviewed") return image.status === "reviewed";
  if (filter === "pending") return hasPendingAi(image);
  const classId = Number(filter.slice("class:".length));
  return liveAnnotations(image).some((annotation) => annotation.class_id === classId);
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
