import { useCallback, useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { confirm, open } from "@tauri-apps/plugin-dialog";
import { cancelEngineRequest, engineRequest, makeRequestId } from "../engine";
import { gridCropRects } from "../extractGrid";
import {
  MEDIA_FILTERS,
  UHD_HEIGHT,
  UHD_WIDTH,
  projectNameFromPath,
  type EngineProgress,
  type EngineStatus,
  type ExtractionOptions,
  type ExtractionResult,
  type FramePreview,
  type MediaSource,
  type ProjectImage,
  type ProjectState,
  type WorkspaceTab,
} from "../workspaceTypes";

type UseExtractionArgs = {
  activeTab: WorkspaceTab;
  engineStatus: EngineStatus;
  project: ProjectState;
  setProject: Dispatch<SetStateAction<ProjectState>>;
  projectPath: string | null;
  setDirty: Dispatch<SetStateAction<boolean>>;
  options: ExtractionOptions;
  updateOptions: (patch: Partial<ExtractionOptions>) => void;
  setError: (value: string | null) => void;
  mayReplaceCurrentProject: () => Promise<boolean>;
  openProjectPath: (path: string) => Promise<void>;
  importImages: (givenPaths?: string[]) => Promise<void>;
};

export function useExtraction({
  activeTab,
  engineStatus,
  project,
  setProject,
  projectPath,
  setDirty,
  options,
  updateOptions,
  setError,
  mayReplaceCurrentProject,
  openProjectPath,
  importImages,
}: UseExtractionArgs) {
  const [selectedPaths, setSelectedPaths] = useState<string[]>([]);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [preview, setPreview] = useState<FramePreview | null>(null);
  const [previewStageSize, setPreviewStageSize] = useState({ width: 0, height: 0 });
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [outputDirectory, setOutputDirectory] = useState("");
  const [galleryThumbnails, setGalleryThumbnails] = useState<Record<string, string>>({});
  const [progress, setProgress] = useState<EngineProgress | null>(null);
  const [extracting, setExtracting] = useState(false);

  const previewSequence = useRef(0);
  const activeExtractionId = useRef<string | null>(null);
  const progressSubscription = useRef<Promise<void>>(Promise.resolve());
  const previewStageRef = useRef<HTMLDivElement | null>(null);

  const selectedSource = useMemo(
    () => project.sources.find((source) => source.path === selectedPath) ?? null,
    [project.sources, selectedPath],
  );
  const selectedSources = useMemo(
    () => project.sources.filter((source) => selectedPaths.includes(source.path)),
    [project.sources, selectedPaths],
  );
  const sourceFrameCount = selectedSource?.frame_count ?? (selectedSource?.kind === "image" ? 1 : null);
  const lastFrame = sourceFrameCount ? Math.max(0, sourceFrameCount - 1) : 0;
  const currentTime = selectedSource?.kind === "image"
    ? 0
    : selectedSource?.fps
      ? frameIndex / selectedSource.fps
      : null;
  const duration = selectedSource?.duration_seconds ?? null;
  const minimumOutputSize = options.crop_mode === "center" ? 1 : 16;
  const cropSizeValid = Number.isInteger(options.output_width) && Number.isInteger(options.output_height)
    && options.output_width >= minimumOutputSize && options.output_width <= UHD_WIDTH
    && options.output_height >= minimumOutputSize && options.output_height <= UHD_HEIGHT;
  const cropFitsPreview = Boolean(cropSizeValid && preview && options.output_width <= preview.width && options.output_height <= preview.height);
  const canStartExtraction = engineStatus === "ready"
    && selectedSources.length > 0
    && cropSizeValid
    && (options.crop_mode !== "center" || !preview || cropFitsPreview);

  const gridTiles = useMemo(() => (
    options.crop_mode === "grid" && preview && cropSizeValid
      ? gridCropRects(preview.width, preview.height, options.output_width, options.output_height, options.overlap_x, options.overlap_y)
      : []
  ), [options.crop_mode, preview, cropSizeValid, options.output_width, options.output_height, options.overlap_x, options.overlap_y]);

  const cropRect = preview
    ? {
        x: Math.floor((preview.width - options.output_width) / 2),
        y: Math.floor((preview.height - options.output_height) / 2),
        width: options.output_width,
        height: options.output_height,
      }
    : null;

  const previewFrameBox = useMemo(() => {
    if (!preview || !previewStageSize.width || !previewStageSize.height) return null;
    const scale = Math.min(1, previewStageSize.width / preview.width, previewStageSize.height / preview.height);
    return { width: preview.width * scale, height: preview.height * scale };
  }, [preview, previewStageSize]);

  const extractionPercent = useMemo(() => {
    if (!progress?.source_total) return 0;
    const completedSources = Math.max(0, progress.source_index - 1);
    let sourceFraction = 0;
    if (progress.frame_index < 0) {
      sourceFraction = 1;
    } else if (progress.frame_end != null) {
      const start = progress.frame_start ?? 0;
      const span = progress.frame_end - start;
      if (span > 0) sourceFraction = Math.min(1, Math.max(0, (progress.frame_index - start) / span));
    }
    return Math.min(100, Math.round(((completedSources + sourceFraction) / progress.source_total) * 100));
  }, [progress]);

  useEffect(() => {
    const element = previewStageRef.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0 && entry.contentRect.height > 0) {
        setPreviewStageSize({ width: entry.contentRect.width, height: entry.contentRect.height });
      }
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let active = true;
    if (!isTauri()) return () => { active = false; };
    progressSubscription.current = listen<{ id: string; progress: EngineProgress }>("engine-progress", (event) => {
      if (event.payload.id === activeExtractionId.current) setProgress(event.payload.progress);
    }).then((dispose) => {
      if (active) unlisten = dispose;
      else dispose();
    }).catch(() => undefined);
    return () => { active = false; unlisten?.(); };
  }, []);

  useEffect(() => {
    if (!selectedSource) {
      setPreview(null);
      setPreviewError(null);
      return;
    }
    const sequence = ++previewSequence.current;
    const path = selectedSource.path;
    const index = selectedSource.kind === "image" ? 0 : frameIndex;
    setPreviewError(null);
    const timer = window.setTimeout(() => {
      void engineRequest<FramePreview>("preview_frame", { path, frame_index: index })
        .then((result) => {
          if (sequence === previewSequence.current) setPreview(result);
        })
        .catch((reason) => {
          if (sequence === previewSequence.current) {
            setPreview(null);
            setPreviewError(String(reason));
          }
        });
    }, 90);
    return () => window.clearTimeout(timer);
  }, [selectedSource?.path, selectedSource?.kind, frameIndex]);

  useEffect(() => {
    if (!playing || !selectedSource || selectedSource.kind !== "video") return;
    if (sourceFrameCount && frameIndex >= sourceFrameCount - 1) {
      setPlaying(false);
      return;
    }
    const interval = Math.max(120, 1000 / (selectedSource.fps || 24));
    const timer = window.setTimeout(() => setFrameIndex((index) => index + 1), interval);
    return () => window.clearTimeout(timer);
  }, [playing, selectedSource?.path, selectedSource?.fps, selectedSource?.kind, sourceFrameCount, frameIndex]);

  const updateFrame = useCallback((next: number) => {
    setFrameIndex(Math.max(0, sourceFrameCount ? Math.min(sourceFrameCount - 1, next) : next));
  }, [sourceFrameCount]);

  const extractShortcutRef = useRef({
    active: activeTab === "extract",
    isVideo: selectedSource?.kind === "video",
    togglePlay: () => setPlaying((current) => !current),
    stepFrame: (delta: number) => updateFrame(frameIndex + delta),
  });
  extractShortcutRef.current = {
    active: activeTab === "extract",
    isVideo: selectedSource?.kind === "video",
    togglePlay: () => setPlaying((current) => !current),
    stepFrame: (delta: number) => updateFrame(frameIndex + delta),
  };

  useEffect(() => {
    const onExtractKeyDown = (event: globalThis.KeyboardEvent) => {
      if (!extractShortcutRef.current.active || !extractShortcutRef.current.isVideo) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const target = (event.target instanceof Element ? event.target : document.body) as HTMLElement;
      if (target.closest("input, textarea, select, [contenteditable='true'], [role='dialog']")) return;
      if (event.code === "Space") {
        event.preventDefault();
        extractShortcutRef.current.togglePlay();
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        extractShortcutRef.current.stepFrame(event.shiftKey ? -10 : -1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        extractShortcutRef.current.stepFrame(event.shiftKey ? 10 : 1);
      }
    };
    window.addEventListener("keydown", onExtractKeyDown);
    return () => window.removeEventListener("keydown", onExtractKeyDown);
  }, []);

  async function importMedia(paths: string[]) {
    setError(null);
    try {
      if (!paths.length) return;
      const projectFile = paths.find((path) => /\.ffproj$/i.test(path));
      if (projectFile) {
        // A project dropped or chosen here is opened, not treated as media.
        if (await mayReplaceCurrentProject()) await openProjectPath(projectFile);
        return;
      }
      const result = await engineRequest<{
        sources: MediaSource[];
        unsupported_count: number;
        errors: { path: string; message: string }[];
      }>("inspect_sources", { paths });
      if (!result.sources.length) {
        setError(result.errors[0]?.message || "Không tìm thấy video hoặc ảnh được hỗ trợ trong lựa chọn.");
        return;
      }
      if (result.sources.every((source) => source.kind === "image")) {
        const direct = await confirm(
          `Đã chọn ${result.sources.length} ảnh. Thêm thẳng vào dự án để gán nhãn (ảnh dùng tại chỗ, nhãn lưu JSON cạnh ảnh)?

`
            + "Chọn \"Nguồn cắt frame\" nếu muốn cắt crop từ các ảnh này ở tab Trích xuất.",
          { title: "Thêm ảnh", kind: "info", okLabel: "Thêm để gán nhãn", cancelLabel: "Nguồn cắt frame" },
        );
        if (direct) {
          await importImages(paths);
          return;
        }
      }
      const existing = new Set(project.sources.map((source) => source.path));
      const added = result.sources.filter((source) => !existing.has(source.path));
      setProject((current) => ({ ...current, sources: [...current.sources, ...added] }));
      setSelectedPaths((selected) => [...new Set([...selected, ...result.sources.map((source) => source.path)])]);
      if (!selectedPath && added[0]) setSelectedPath(added[0].path);
      setDirty(true);
      const importNotices = [
        result.unsupported_count
          ? `${result.unsupported_count} tệp không thuộc định dạng media được hỗ trợ đã bị bỏ qua.`
          : "",
        result.errors.length
          ? `${result.errors.length} tệp bị từ chối hoặc không đọc được. ${result.errors[0]?.message ?? ""}`
          : "",
      ].filter(Boolean);
      if (importNotices.length) {
        setError(importNotices.join(" "));
      }
    } catch (reason) {
      setError(String(reason));
    }
  }

  async function chooseMedia(directory: boolean) {
    try {
      const chosen = await open({
        title: directory ? "Chọn thư mục media" : "Thêm video và ảnh",
        multiple: true,
        directory,
        ...(directory ? {} : { filters: MEDIA_FILTERS }),
      });
      const paths = Array.isArray(chosen) ? chosen : chosen ? [chosen] : [];
      await importMedia(paths);
    } catch (reason) {
      setError(String(reason));
    }
  }

  function removeSource(path: string) {
    setProject((current) => ({ ...current, sources: current.sources.filter((source) => source.path !== path) }));
    setSelectedPaths((current) => current.filter((selected) => selected !== path));
    if (selectedPath === path) {
      const next = project.sources.find((source) => source.path !== path);
      setSelectedPath(next?.path ?? null);
      setFrameIndex(0);
    }
    setDirty(true);
  }

  async function chooseOutputDirectory() {
    try {
      const chosen = await open({ title: "Chọn thư mục lưu frame", directory: true, multiple: false });
      if (typeof chosen === "string") setOutputDirectory(chosen);
    } catch (reason) {
      setError(String(reason));
    }
  }

  async function startExtraction() {
    if (!selectedSources.length) {
      setError("Hãy chọn ít nhất một nguồn ở danh sách bên trái.");
      return;
    }
    if (!options.interval || options.interval <= 0) {
      setError("Khoảng lấy mẫu phải lớn hơn 0.");
      return;
    }
    const minSize = options.crop_mode === "center" ? 1 : 16;
    if (!Number.isInteger(options.output_width) || !Number.isInteger(options.output_height)
      || options.output_width < minSize || options.output_width > UHD_WIDTH
      || options.output_height < minSize || options.output_height > UHD_HEIGHT) {
      setError(`Kích thước tối đa là ${UHD_WIDTH} × ${UHD_HEIGHT} px (4K UHD).`);
      return;
    }
    let destination = outputDirectory;
    if (!destination && projectPath) {
      // Default: a frames folder next to the project file, so extraction needs no folder dialog.
      const separator = projectPath.includes("\\") ? "\\" : "/";
      const parent = projectPath.slice(0, projectPath.lastIndexOf(separator));
      destination = `${parent}${separator}${projectNameFromPath(projectPath)}_frames`;
      setOutputDirectory(destination);
    }
    if (!destination) {
      try {
        const chosen = await open({ title: "Chọn thư mục lưu frame", directory: true, multiple: false });
        if (typeof chosen !== "string") return;
        destination = chosen;
        setOutputDirectory(chosen);
      } catch (reason) {
        setError(String(reason));
        return;
      }
    }
    if (options.existing_file_behavior === "overwrite") {
      const approved = await confirm(`Các frame trùng tên trong thư mục này sẽ bị thay thế:\n${destination}`, {
        title: "Xác nhận ghi đè",
        kind: "warning",
        okLabel: "Ghi đè file trùng",
        cancelLabel: "Hủy",
      });
      if (!approved) return;
    }

    const id = makeRequestId();
    await progressSubscription.current;
    activeExtractionId.current = id;
    setProgress(null);
    setExtracting(true);
    setError(null);
    try {
      const result = await engineRequest<ExtractionResult>(
        "extract_frames",
        {
          paths: selectedSources.map((source) => source.path),
          output_dir: destination,
          options,
        },
        id,
      );
      setProgress(result);
      setGalleryThumbnails(Object.fromEntries(result.files
        .filter((file) => file.thumbnail_data_url)
        .map((file) => [file.path, file.thumbnail_data_url as string])));
      setProject((current) => {
        const imagesByPath = new Map<string, ProjectImage>(current.images.map((image) => [image.path, image]));
        for (const written of result.images) {
          const { overwritten, ...image } = written;
          // An overwritten file has new pixels, so labels, AI candidates and attempts made on the old bytes no longer apply.
          const existing = overwritten ? undefined : imagesByPath.get(image.path);
          imagesByPath.set(image.path, {
            ...image,
            extraction_settings: result.extraction_settings,
            status: existing?.status ?? "ready",
            annotations: existing?.annotations ?? [],
            negative_candidates: existing?.negative_candidates ?? [],
            inference_attempts: existing?.inference_attempts ?? [],
          });
        }
        return { ...current, images: [...imagesByPath.values()] };
      });
      setDirty(true);
      const overwrittenLabeled = result.images.filter((image) => image.overwritten && project.images.some((existing) => (
        existing.path === image.path
        && ((existing.annotations?.length ?? 0) > 0 || (existing.negative_candidates?.length ?? 0) > 0 || existing.status === "reviewed")
      ))).length;
      if (overwrittenLabeled) {
        setError(`${overwrittenLabeled} ảnh bị ghi đè đã được xóa nhãn và gợi ý AI cũ vì nội dung ảnh đã thay đổi.`);
      }
      if (result.errors.length) {
        const firstFailure = result.errors[0];
        setError(`Đã trích ${result.exported_images} ảnh; lỗi ở ${firstFailure.path}: ${firstFailure.message}`);
      }
    } catch (reason) {
      const message = String(reason);
      setError(message.includes("Đã hủy tác vụ") ? "Đã dừng trích xuất. Các ảnh đã ghi vẫn được giữ lại." : message);
    } finally {
      activeExtractionId.current = null;
      setExtracting(false);
    }
  }

  const cancelExtraction = useCallback(async () => {
    const requestId = activeExtractionId.current;
    if (!requestId) return;
    try {
      await cancelEngineRequest(requestId);
    } catch (reason) {
      setError(String(reason));
    }
  }, [setError]);

  function toggleSource(path: string) {
    setSelectedPaths((current) => current.includes(path)
      ? current.filter((value) => value !== path)
      : [...current, path]);
  }

  function toggleAllSources() {
    if (selectedSources.length === project.sources.length) setSelectedPaths([]);
    else setSelectedPaths(project.sources.map((source) => source.path));
  }

  function setRangeFromCurrentFrame(bound: "start" | "end") {
    if (currentTime == null) return;
    const rounded = Math.round(currentTime * 10) / 10;
    if (bound === "start") {
      updateOptions({
        start_seconds: rounded,
        ...(options.end_seconds != null && options.end_seconds < rounded ? { end_seconds: rounded } : {}),
      });
    } else {
      updateOptions({
        end_seconds: rounded,
        ...(rounded < options.start_seconds ? { start_seconds: rounded } : {}),
      });
    }
  }

  const loadGalleryThumbnails = useCallback((paths: string[]) => (
    engineRequest<{ thumbnails: Record<string, string | null> }>("image_thumbnails", { paths })
      .then((result) => result.thumbnails)
  ), []);

  return {
    selectedPaths,
    setSelectedPaths,
    selectedPath,
    setSelectedPath,
    selectedSource,
    selectedSources,
    frameIndex,
    setFrameIndex,
    updateFrame,
    playing,
    setPlaying,
    preview,
    previewError,
    previewStageRef,
    previewFrameBox,
    sourceFrameCount,
    lastFrame,
    currentTime,
    duration,
    minimumOutputSize,
    cropSizeValid,
    cropFitsPreview,
    canStartExtraction,
    gridTiles,
    cropRect,
    outputDirectory,
    setOutputDirectory,
    galleryThumbnails,
    setGalleryThumbnails,
    progress,
    extracting,
    extractionPercent,
    importMedia,
    chooseMedia,
    removeSource,
    chooseOutputDirectory,
    startExtraction,
    cancelExtraction,
    toggleSource,
    toggleAllSources,
    setRangeFromCurrentFrame,
    loadGalleryThumbnails,
  };
}
