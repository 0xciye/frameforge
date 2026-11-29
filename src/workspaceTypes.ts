import type { Annotation, InferenceAttempt, NegativeCandidate } from "./ManualLabeling";
import { DEFAULT_SHARPNESS_THRESHOLD } from "./sharpness";

export type MediaSource = {
  path: string;
  name: string;
  kind: "video" | "image";
  width: number;
  height: number;
  fps: number | null;
  frame_count: number | null;
  duration_seconds: number | null;
  size_bytes: number;
};

export type CropRect = { x: number; y: number; width: number; height: number };

export type ExtractionOptions = {
  interval: number;
  interval_unit: "frames" | "seconds";
  start_seconds: number;
  end_seconds: number | null;
  max_frames: number;
  filter_duplicates: boolean;
  similarity_threshold: number;
  filter_blurry: boolean;
  blur_threshold: number;
  crop_mode: "center" | "letterbox" | "grid";
  output_width: number;
  output_height: number;
  overlap_x: number;
  overlap_y: number;
  padding_color: string;
  image_format: "jpg" | "png";
  jpeg_quality: number;
  existing_file_behavior: "skip" | "overwrite" | "rename";
};

export type ProjectImage = {
  path: string;
  source_path?: string;
  source_id?: string;
  frame_index?: number;
  timestamp_seconds?: number;
  crop_rect?: CropRect;
  sharpness_score?: number;
  extraction_settings?: ExtractionOptions;
  width: number;
  height: number;
  status: string;
  annotations?: Annotation[];
  negative_candidates?: NegativeCandidate[];
  inference_attempts?: InferenceAttempt[];
};

export type ProjectState = {
  id?: string;
  name: string;
  settings_version: number;
  settings_migrated?: boolean;
  sources: MediaSource[];
  settings: ExtractionOptions;
  images: ProjectImage[];
  class_names: string[];
};

export type WorkspaceTab = "extract" | "clean" | "label" | "dataset";
export type EngineStatus = "checking" | "ready" | "error";

export type ImageImportResult = {
  found_images: number;
  imported_images: number;
  json_images: number;
  labeled_images: number;
  unlabeled_images: number;
  reviewed_images: number;
  box_count: number;
  skipped_existing: number;
  unsupported_shapes: number;
  unknown_labels: number;
  clipped_boxes: number;
  degenerate_boxes: number;
  errors: { path: string; message: string }[];
  error_count: number;
};

export type ImageImportPreview = {
  found_images: number;
  new_images: number;
  json_images: number;
  skipped_existing: number;
};

export type SessionSnapshot = {
  available: boolean;
  project?: ProjectState;
  session?: Record<string, unknown>;
  original_project_exists?: boolean;
  original_project_unchanged?: boolean;
};

export type FramePreview = {
  data_url: string;
  width: number;
  height: number;
  source_width?: number;
  source_height?: number;
  frame_index: number;
};

export type EngineProgress = {
  source_index: number;
  source_total: number;
  source_name: string;
  frame_index: number;
  frame_start?: number;
  frame_end?: number | null;
  elapsed_seconds: number;
  candidate_frames: number;
  accepted_frames: number;
  candidate_crops: number;
  accepted_crops: number;
  duplicate_crops: number;
  blurry_crops: number;
  exported_images: number;
  skipped_files: number;
  failed_sources: number;
};

export type ExtractionFile = ProjectImage & {
  name: string;
  thumbnail_data_url?: string;
};

export type ExtractedImage = Omit<
  ProjectImage,
  "status" | "annotations" | "negative_candidates" | "inference_attempts" | "extraction_settings"
> & {
  overwritten: boolean;
};

export type ExtractionResult = EngineProgress & {
  files: ExtractionFile[];
  file_list_truncated: boolean;
  images: ExtractedImage[];
  extraction_settings: ExtractionOptions;
  errors: { path: string; message: string }[];
};

export const UHD_WIDTH = 3840;
export const UHD_HEIGHT = 2160;
export const PROJECT_SETTINGS_VERSION = 1;

export const DEFAULT_OPTIONS: ExtractionOptions = {
  interval: 10,
  interval_unit: "frames",
  start_seconds: 0,
  end_seconds: null,
  max_frames: 0,
  filter_duplicates: true,
  similarity_threshold: 5,
  filter_blurry: true,
  blur_threshold: DEFAULT_SHARPNESS_THRESHOLD,
  crop_mode: "center",
  output_width: 320,
  output_height: 320,
  overlap_x: 0.2,
  overlap_y: 0.2,
  padding_color: "#000000",
  image_format: "png",
  jpeg_quality: 92,
  existing_file_behavior: "skip",
};

export const MEDIA_FILTERS = [
  { name: "Video và ảnh", extensions: ["mp4", "mov", "mkv", "avi", "webm", "jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"] },
];

export function formatTime(seconds: number | null | undefined) {
  if (seconds == null || !Number.isFinite(seconds)) return "--:--";
  const safe = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(safe / 3600);
  const minutes = Math.floor((safe % 3600) / 60);
  const rest = safe % 60;
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`
    : `${minutes}:${String(rest).padStart(2, "0")}`;
}

export function formatBytes(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

const LAST_PROJECT_KEY = "frameforge.last-project.v1";
const RECENT_PROJECTS_KEY = "frameforge.recent-projects.v1";
const MAX_RECENT_PROJECTS = 8;

export function readRecentProjects(): string[] {
  try {
    const raw = JSON.parse(localStorage.getItem(RECENT_PROJECTS_KEY) ?? "null") as unknown;
    const list = Array.isArray(raw) ? raw.filter((item): item is string => typeof item === "string" && item.length > 0) : [];
    const last = localStorage.getItem(LAST_PROJECT_KEY);
    if (last && !list.includes(last)) return [last, ...list].slice(0, MAX_RECENT_PROJECTS);
    return list.slice(0, MAX_RECENT_PROJECTS);
  } catch {
    return [];
  }
}

function writeRecentProjects(paths: string[]) {
  try {
    const next = paths.slice(0, MAX_RECENT_PROJECTS);
    localStorage.setItem(RECENT_PROJECTS_KEY, JSON.stringify(next));
    if (next[0]) localStorage.setItem(LAST_PROJECT_KEY, next[0]);
    else localStorage.removeItem(LAST_PROJECT_KEY);
  } catch { /* per-device convenience only */ }
}

export function rememberProject(path: string): string[] {
  const next = [path, ...readRecentProjects().filter((item) => item !== path)].slice(0, MAX_RECENT_PROJECTS);
  writeRecentProjects(next);
  return next;
}

export function forgetProject(path: string): string[] {
  const next = readRecentProjects().filter((item) => item !== path);
  writeRecentProjects(next);
  return next;
}

export function lastProject() {
  return readRecentProjects()[0] ?? null;
}

export function projectNameFromPath(path: string) {
  return path.split(/[\\/]/).pop()?.replace(/\.ffproj$/i, "") || "Dự án FrameForge";
}
