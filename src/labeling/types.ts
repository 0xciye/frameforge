import type { Point, ResizeHandle } from "./geometry";

export type Annotation = {
  id: string;
  class_id: number;
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
  confidence: number | null;
  source: "manual" | "ai";
  review_status: "unreviewed" | "needs_review" | "reviewed" | "rejected";
  source_model_id?: string | null;
  checkpoint_sha256?: string | null;
};

export type InferenceAttempt = {
  source_model_id: string;
  checkpoint_sha256: string;
  image_fingerprint: string;
  skipped_large_objects: number;
  created_at?: string;
};

export type NegativeCandidate = {
  id: string;
  source_model_id: string;
  checkpoint_sha256: string;
  image_fingerprint: string;
  review_status: "needs_review" | "confirmed_negative" | "rejected";
  created_at: string;
  reviewed_at?: string | null;
};

export type LabelImage = {
  path: string;
  width: number;
  height: number;
  status: string;
  annotations?: Annotation[];
  negative_candidates?: NegativeCandidate[];
  inference_attempts?: InferenceAttempt[];
};

export type LabelPreview = {
  data_url: string;
  width: number;
  height: number;
  image_fingerprint?: string;
};

export type RegisteredModel = {
  run_id: string;
  source?: string;
  display_name?: string;
  model?: string;
  architecture?: string;
  checkpoint_path?: string | null;
  checkpoint_usable?: boolean;
  checkpoint_sha256?: string | null;
  class_names?: string[];
  effective_imgsz?: number;
  requested_imgsz?: number;
};

export type Prediction = { class_id: number; confidence: number; bbox_xyxy: number[] };
export type InferenceProgress = { stage: string; completed_images?: number; total_images?: number; eligible_images?: number; saved_images?: number };
export type InferenceResult = { status: string; results: { predictions: Prediction[]; skipped_large_objects?: number }[] };
export type BatchInferenceResult = {
  status: string;
  processed_images: number;
  images_with_detections: number;
  candidate_negative_count: number;
  annotation_count: number;
  skipped_changed: number;
  skipped_large_objects: number;
  skipped_attempted?: number;
};
export type SaveSuggestionsResult = { annotations: Annotation[]; negative_candidate?: NegativeCandidate | null };

export type Tool = { kind: "draw"; classId: number } | { kind: "select" } | { kind: "pan" };
export type Gesture =
  | { kind: "draw"; pointerId: number; start: Point; current: Point; classId: number; clickBoxId?: string; startScreen?: Point }
  | { kind: "move"; pointerId: number; start: Point; current: Point; box: Annotation; startScreen?: Point; cycleId?: string }
  | { kind: "resize"; pointerId: number; start: Point; current: Point; box: Annotation; handle: ResizeHandle }
  | { kind: "pan"; pointerId: number; start: Point; pan: Point };

export type Snapshot = { annotations: Annotation[]; status: "ready" | "reviewed" };
export type History = { past: Snapshot[]; future: Snapshot[] };
export type SaveState = { status: "saving" | "saved" | "error"; message?: string };

export const DEFAULT_CONFIDENCE = 0.35;
export const MIN_ZOOM = 0.25;
export const MAX_ZOOM = 32;
export const ZOOM_STEP = 1.25;

export function imageName(path: string): string {
  return path.split(/[\\/]/).pop() || path;
}

export function classNameFor(classNames: string[], classId: number): string {
  const name = classNames[classId] ?? `Lớp ${classId}`;
  return `${name.charAt(0).toLocaleUpperCase("vi-VN")}${name.slice(1)}`;
}

export function classColor(classId: number): string {
  return `hsl(${(213 + 137.5 * classId) % 360} 75% 70%)`;
}

export function copyAnnotations(annotations: Annotation[]): Annotation[] {
  return annotations.map((annotation) => ({ ...annotation }));
}
