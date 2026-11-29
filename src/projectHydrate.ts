import type { Annotation, InferenceAttempt, NegativeCandidate } from "./ManualLabeling";
import type { CropRect, ExtractionOptions, MediaSource, ProjectImage, ProjectState } from "./workspaceTypes";

type CompactWireAnnotation = Omit<Annotation, "confidence"> & {
  confidence?: number | null;
};

type CompactWireImage = {
  path?: string;
  d?: number;
  f?: string;
  source_path?: string | null;
  sp?: number;
  source_id?: string | null;
  sid?: number;
  frame_index?: number | null;
  timestamp_seconds?: number | null;
  crop_rect?: CropRect;
  sharpness_score?: number | null;
  extraction_settings?: ExtractionOptions;
  w?: number;
  h?: number;
  width?: number;
  height?: number;
  status?: string;
  annotations?: CompactWireAnnotation[];
  negative_candidates?: NegativeCandidate[];
  inference_attempts?: InferenceAttempt[];
};

type CompactWireProject = Omit<ProjectState, "images" | "sources"> & {
  wire_format?: string;
  path_prefixes?: string[];
  source_ids?: string[];
  source_paths?: string[];
  images: (ProjectImage | CompactWireImage)[];
  sources: (MediaSource | [number, number])[];
};

function basenameOf(filePath: string): string {
  const slash = Math.max(filePath.lastIndexOf("\\"), filePath.lastIndexOf("/"));
  return slash >= 0 ? filePath.slice(slash + 1) : filePath;
}

export function hydrateLoadedProject(raw: ProjectState | CompactWireProject): ProjectState {
  if (!("wire_format" in raw) || raw.wire_format !== "compact-v1") {
    return raw as ProjectState;
  }

  const prefixes = raw.path_prefixes ?? [];
  const sourceIds = raw.source_ids ?? [];
  const sourcePaths = raw.source_paths ?? [];

  const images: ProjectImage[] = (raw.images as CompactWireImage[]).map((item) => {
    const path = typeof item.d === "number" && typeof item.f === "string"
      ? `${prefixes[item.d] ?? ""}${item.f}`
      : (item.path ?? "");

    let sourcePath: string | undefined;
    if ("source_path" in item) {
      sourcePath = item.source_path ?? undefined;
    } else if (typeof item.sp === "number") {
      sourcePath = sourcePaths[item.sp];
    } else {
      sourcePath = path;
    }

    const sourceId = typeof item.sid === "number"
      ? sourceIds[item.sid]
      : (item.source_id ?? undefined);

    const img: ProjectImage = {
      path,
      source_path: sourcePath,
      source_id: sourceId,
      width: item.w ?? item.width ?? 0,
      height: item.h ?? item.height ?? 0,
      status: item.status ?? "ready",
      annotations: item.annotations
        ? item.annotations.map((ann) => (
          "confidence" in ann ? (ann as Annotation) : { ...ann, confidence: null }
        ))
        : [],
      negative_candidates: item.negative_candidates ?? [],
      inference_attempts: item.inference_attempts ?? [],
    };
    if (typeof item.frame_index === "number") img.frame_index = item.frame_index;
    if (typeof item.timestamp_seconds === "number") img.timestamp_seconds = item.timestamp_seconds;
    if (typeof item.sharpness_score === "number") img.sharpness_score = item.sharpness_score;
    if (item.crop_rect) img.crop_rect = item.crop_rect;
    if (item.extraction_settings) img.extraction_settings = item.extraction_settings;
    return img;
  });

  const sources: MediaSource[] = raw.sources.map((entry) => {
    if (Array.isArray(entry)) {
      const [imgIdx, sizeBytes] = entry;
      const img = images[imgIdx];
      const imgPath = img?.path ?? "";
      return {
        path: imgPath,
        name: basenameOf(imgPath),
        kind: "image",
        width: img?.width ?? 0,
        height: img?.height ?? 0,
        fps: null,
        frame_count: 1,
        duration_seconds: 0,
        size_bytes: sizeBytes,
      };
    }
    return entry;
  });

  const {
    wire_format: _wf,
    path_prefixes: _pp,
    source_ids: _sids,
    source_paths: _sps,
    ...rest
  } = raw;
  return {
    ...rest,
    images,
    sources,
  };
}
