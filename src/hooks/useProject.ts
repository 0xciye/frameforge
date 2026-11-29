import { useCallback, useEffect, useRef, useState, type MutableRefObject } from "react";
import { confirm, message, open, save } from "@tauri-apps/plugin-dialog";
import { engineRequest } from "../engine";
import { hydrateLoadedProject } from "../projectHydrate";
import type { Annotation, InferenceAttempt, NegativeCandidate } from "../ManualLabeling";
import {
  DEFAULT_OPTIONS,
  PROJECT_SETTINGS_VERSION,
  forgetProject,
  projectNameFromPath,
  readRecentProjects,
  rememberProject,
  type ExtractionOptions,
  type ImageImportPreview,
  type ImageImportResult,
  type ProjectImage,
  type ProjectState,
  type WorkspaceTab,
} from "../workspaceTypes";

type UseProjectArgs = {
  activeTab: WorkspaceTab;
  backgroundTaskRef: MutableRefObject<boolean>;
  cancelExtractionRef: MutableRefObject<() => Promise<void>>;
  setError: (value: string | null) => void;
  resetMountedTabs: (tab: WorkspaceTab) => void;
  onProjectReplaced: (sources: ProjectState["sources"]) => void;
};

export function useProject({
  activeTab,
  backgroundTaskRef,
  cancelExtractionRef,
  setError,
  resetMountedTabs,
  onProjectReplaced,
}: UseProjectArgs) {
  const [project, setProject] = useState<ProjectState>({
    name: "Dự án chưa lưu",
    settings_version: PROJECT_SETTINGS_VERSION,
    settings_migrated: false,
    sources: [],
    settings: DEFAULT_OPTIONS,
    images: [],
    class_names: [],
  });
  const [projectPath, setProjectPath] = useState<string | null>(null);
  const projectPathRef = useRef(projectPath);
  useEffect(() => { projectPathRef.current = projectPath; }, [projectPath]);
  const [dirty, setDirty] = useState(false);
  const [options, setOptions] = useState(DEFAULT_OPTIONS);
  const [recentProjects, setRecentProjects] = useState<string[]>(readRecentProjects);
  const [savedNotice, setSavedNotice] = useState(false);
  const [importingLabels, setImportingLabels] = useState(false);
  const savedNoticeTimer = useRef<number | null>(null);
  const projectWriteQueue = useRef<Promise<void>>(Promise.resolve());
  const classUpdatePending = useRef(false);
  const annotationSaveFailed = useRef(false);

  const serializeProjectWrite = useCallback(<T,>(operation: () => Promise<T>): Promise<T> => {
    const queued = projectWriteQueue.current.then(operation, operation);
    projectWriteQueue.current = queued.then(() => undefined, () => undefined);
    return queued;
  }, []);

  const updateOptions = useCallback((patch: Partial<ExtractionOptions>) => {
    setOptions((current) => ({ ...current, ...patch }));
    setProject((current) => ({ ...current, settings: { ...current.settings, ...patch } }));
    setDirty(true);
  }, []);

  const loadLabelPreview = useCallback((path: string) => (
    engineRequest<{ data_url: string; width: number; height: number; image_fingerprint?: string }>(
      "preview_frame",
      { path, frame_index: 0, lossless: true },
    )
  ), []);

  const reloadLabels = useCallback(async (path: string) => {
    const loaded = hydrateLoadedProject(await serializeProjectWrite(() => engineRequest<ProjectState>("load_project", { path, compact: true })));
    if (projectPathRef.current !== path) return;
    const savedImages = new Map(loaded.images.map((image) => [image.path, image]));
    setProject((current) => ({
      ...current,
      images: current.images.map((image) => {
        const saved = savedImages.get(image.path);
        return saved ? {
          ...image,
          annotations: saved.annotations,
          negative_candidates: saved.negative_candidates,
          inference_attempts: saved.inference_attempts,
          status: saved.status,
        } : image;
      }),
    }));
  }, [serializeProjectWrite]);

  const saveLabelImage = useCallback(async (
    imagePath: string,
    annotations: Annotation[],
    status: "ready" | "reviewed",
    fingerprint: string,
  ): Promise<Annotation[]> => {
    const path = projectPath;
    if (!path) throw new Error("Hãy lưu dự án trước khi chỉnh sửa nhãn.");
    setProject((current) => ({
      ...current,
      images: current.images.map((image) => image.path === imagePath
        ? { ...image, annotations: annotations.map((annotation) => ({ ...annotation })), status }
        : image),
    }));
    try {
      const saved = await serializeProjectWrite(() => engineRequest<{ annotations: Annotation[]; json_errors?: { path: string; message: string }[] }>("save_annotations", {
        path,
        image_path: imagePath,
        annotations,
        status,
        image_fingerprint: fingerprint,
      }));
      setProject((current) => ({
        ...current,
        images: current.images.map((image) => image.path === imagePath
          ? { ...image, annotations: saved.annotations, status }
          : image),
      }));
      annotationSaveFailed.current = false;
      if (saved.json_errors?.length) {
        setError(`Nhãn đã lưu trong dự án nhưng chưa ghi được file JSON: ${saved.json_errors[0].message} (${saved.json_errors[0].path})`);
      }
      return saved.annotations;
    } catch (reason) {
      annotationSaveFailed.current = true;
      setDirty(true);
      throw reason;
    }
  }, [projectPath, serializeProjectWrite, setError]);

  const saveLabelSuggestions = useCallback(async (
    imagePath: string,
    predictions: { class_id: number; confidence: number; bbox_xyxy: number[] }[],
    checkpoint: string,
    fingerprint: string,
    skippedLargeObjects: number,
    replace: boolean,
  ): Promise<{ annotations: Annotation[]; negative_candidate?: NegativeCandidate | null }> => {
    const path = projectPath;
    if (!path) throw new Error("Hãy lưu dự án trước khi tạo gợi ý AI.");
    const saved = await serializeProjectWrite(() => engineRequest<{
      annotations: Annotation[];
      negative_candidate?: NegativeCandidate | null;
      status?: string;
      source_model_id?: string;
      checkpoint_sha256?: string;
    }>("save_ai_suggestions", {
      path,
      image_path: imagePath,
      predictions,
      checkpoint,
      image_fingerprint: fingerprint,
      skipped_large_objects: skippedLargeObjects,
      replace,
    }));
    const attempt: InferenceAttempt | null = !saved.annotations.length && !saved.negative_candidate && saved.source_model_id && saved.checkpoint_sha256
      ? { source_model_id: saved.source_model_id, checkpoint_sha256: saved.checkpoint_sha256, image_fingerprint: fingerprint, skipped_large_objects: skippedLargeObjects }
      : null;
    setProject((current) => ({
      ...current,
      images: current.images.map((image) => image.path === imagePath
        ? {
            ...image,
            inference_attempts: attempt
              ? [...(replace ? [] : (image.inference_attempts ?? []).filter((item) => item.checkpoint_sha256 !== attempt.checkpoint_sha256)), attempt]
              : replace ? [] : image.inference_attempts,
            annotations: [...(replace ? [] : image.annotations ?? []), ...saved.annotations],
            negative_candidates: saved.negative_candidate
              ? [...(replace ? [] : image.negative_candidates ?? []), saved.negative_candidate]
              : replace ? [] : image.negative_candidates,
            status: saved.status ?? image.status,
          }
        : image),
    }));
    return saved;
  }, [projectPath, serializeProjectWrite]);

  /** Asks, then removes the image from the project and moves the image file and its JSON to the trash. */
  const deleteLabelImage = useCallback(async (imagePath: string, boxCount: number): Promise<boolean> => {
    const path = projectPath;
    if (!path) throw new Error("Hãy lưu dự án trước khi xóa ảnh.");
    const name = imagePath.split(/[\\/]/).pop() ?? imagePath;
    const approved = await confirm(
      `Xóa ảnh "${name}"${boxCount ? ` và ${boxCount} box` : ""}?\n\nẢnh và file .json của nó được chuyển vào Thùng rác (khôi phục được từ đó) và gỡ khỏi dự án.`,
      { title: "Xóa ảnh", kind: "warning", okLabel: "Xóa ảnh", cancelLabel: "Hủy" },
    );
    if (!approved) return false;
    await serializeProjectWrite(() => engineRequest("delete_images", { path, image_paths: [imagePath] }));
    setProject((current) => ({ ...current, images: current.images.filter((image) => image.path !== imagePath) }));
    return true;
  }, [projectPath, serializeProjectWrite]);

  const reviewLabelNegativeCandidate = useCallback(async (
    candidateId: string,
    action: "confirmed_negative" | "rejected",
    fingerprint?: string,
  ): Promise<void> => {
    const path = projectPath;
    if (!path) throw new Error("Hãy lưu dự án trước khi review candidate.");
    const saved = await serializeProjectWrite(() => engineRequest<{
      image_path: string;
      status: string;
      negative_candidate: NegativeCandidate;
    }>("review_ai_negative_candidate", {
      path,
      candidate_id: candidateId,
      action,
      ...(fingerprint ? { image_fingerprint: fingerprint } : {}),
    }));
    setProject((current) => ({
      ...current,
      images: current.images.map((image) => image.path === saved.image_path
        ? {
            ...image,
            status: saved.status,
            negative_candidates: (image.negative_candidates ?? []).map((candidate) => (
              candidate.id === candidateId ? saved.negative_candidate : candidate
            )),
          }
        : image),
    }));
  }, [projectPath, serializeProjectWrite]);

  const applyProjectClasses = useCallback(async (classNames: string[]) => {
    const path = projectPath;
    let applied = classNames;
    let updatedImages: ProjectImage[] | undefined;
    let preservedIds = project.class_names.every((name, index) => classNames[index] === name);
    if (path) {
      classUpdatePending.current = true;
      try {
        const saved = await serializeProjectWrite(() => engineRequest<{
          class_names: string[];
          preserved_class_ids: boolean;
          images?: ProjectImage[];
          json_errors?: { path: string; message: string }[];
        }>("set_project_classes", {
          path,
          class_names: classNames,
        }));
        if (projectPathRef.current !== path) return;
        applied = saved.class_names;
        updatedImages = saved.images;
        preservedIds = saved.preserved_class_ids;
        if (saved.json_errors?.length) setError(`${saved.json_errors[0].message} (${saved.json_errors[0].path})`);
      } finally {
        classUpdatePending.current = false;
      }
    } else {
      setDirty(true);
    }
    setProject((current) => ({
      ...current,
      class_names: applied,
      images: updatedImages ?? (preservedIds ? current.images : current.images.map((image) => ({
        ...image,
        status: image.status === "reviewed" ? "ready" : image.status,
        inference_attempts: [],
      }))),
    }));
  }, [project.class_names, projectPath, serializeProjectWrite, setError]);

  /** Accepts the pending AI boxes of these images and marks every image that has boxes reviewed. */
  const reviewLabelImages = useCallback(async (imagePaths: string[]): Promise<string | null> => {
    const path = projectPath;
    if (!path) throw new Error("Hãy lưu dự án trước khi duyệt ảnh.");
    const approved = await confirm(
      `Duyệt ${imagePaths.length} ảnh đang hiện trong danh sách?\n\nMọi box AI đang chờ duyệt của các ảnh này thành nhãn thật (ghi vào JSON) và ảnh có box được đánh dấu đã review. Ảnh không có box giữ nguyên, không thành ảnh negative.`,
      { title: "Duyệt toàn bộ ảnh", kind: "warning", okLabel: "Duyệt", cancelLabel: "Hủy" },
    );
    if (!approved) return null;
    try {
      const result = await serializeProjectWrite(() => engineRequest<{
        accepted_suggestion_count: number;
        reviewed_image_count: number;
        skipped_empty_count: number;
        skipped_pending_negative_count: number;
      }>("review_images", { path, image_paths: imagePaths }));
      const skipped = [
        result.skipped_empty_count ? `${result.skipped_empty_count} ảnh không có box` : "",
        result.skipped_pending_negative_count ? `${result.skipped_pending_negative_count} ảnh có candidate negative chờ xác nhận` : "",
      ].filter(Boolean).join(", ");
      return `Đã duyệt ${result.accepted_suggestion_count} box AI · ${result.reviewed_image_count} ảnh thành đã review${skipped ? ` · bỏ qua ${skipped}` : ""}.`;
    } finally {
      await reloadLabels(path);
    }
  }, [projectPath, reloadLabels, serializeProjectWrite]);

  const runProjectInference = useCallback(async (checkpoint: string, requestId: string, confidence: number, replace: boolean) => {
    const path = projectPath;
    if (!path) throw new Error("Hãy lưu dự án trước khi chạy inference hàng loạt.");
    try {
      return await serializeProjectWrite(() => engineRequest<{
        status: string;
        processed_images: number;
        images_with_detections: number;
        candidate_negative_count: number;
        annotation_count: number;
        skipped_changed: number;
        skipped_large_objects: number;
        skipped_attempted: number;
      }>("auto_label_project", { path, checkpoint, confidence_threshold: confidence, replace }, requestId));
    } finally {
      await reloadLabels(path);
    }
  }, [projectPath, reloadLabels, serializeProjectWrite]);

  const removeImagesFromState = useCallback((paths: string[]) => {
    const removed = new Set(paths);
    setProject((current) => ({ ...current, images: current.images.filter((image) => !removed.has(image.path)) }));
  }, []);

  async function mayReplaceCurrentProject() {
    if (backgroundTaskRef.current) {
      const approved = await confirm(
        dirty
          ? "Tác vụ nền đang chạy sẽ bị dừng và thay đổi chưa lưu sẽ mất. Bạn muốn tiếp tục?"
          : "Tác vụ nền đang chạy sẽ bị dừng. Bạn muốn đổi dự án?",
        { title: "Thay dự án hiện tại", kind: "warning", okLabel: "Tiếp tục", cancelLabel: "Ở lại" },
      );
      if (!approved) return false;
      await cancelExtractionRef.current();
      return true;
    }
    if (!dirty) return true;
    return confirm("Thay đổi chưa được lưu sẽ mất. Bạn muốn tiếp tục?", {
      title: "Thay dự án hiện tại",
      kind: "warning",
      okLabel: "Tiếp tục",
      cancelLabel: "Ở lại",
    });
  }

  /** Finds images again when the project (with its images) came from another folder or computer. */
  async function relocateProjectImages(path: string) {
    type Relocation = { image_count: number; missing_count: number; relocated_count: number; still_missing_count: number; ambiguous_count: number };
    let result = await engineRequest<Relocation>("relocate_images", { path });
    const relocated = result.relocated_count;
    let total = relocated;
    if (result.still_missing_count > 0) {
      const pick = await confirm(
        `${result.still_missing_count}/${result.image_count} ảnh của dự án không còn ở đường dẫn cũ (dự án chép từ máy hoặc thư mục khác?).${relocated ? `

Đã tự tìm lại ${relocated} ảnh cạnh file dự án.` : ""}

Chọn thư mục chứa ảnh để FrameForge tìm lại theo tên file? Nhãn đi theo file JSON cạnh ảnh.`,
        { title: "Không tìm thấy ảnh", kind: "warning", okLabel: "Chọn thư mục ảnh", cancelLabel: "Mở luôn" },
      );
      if (pick) {
        const root = await open({ title: "Chọn thư mục chứa ảnh của dự án", directory: true, multiple: false });
        if (typeof root === "string") {
          result = await engineRequest<Relocation>("relocate_images", { path, root });
          total += result.relocated_count;
        }
      }
    }
    if (result.still_missing_count > 0) {
      setError(`${result.still_missing_count} ảnh vẫn không tìm thấy${result.ambiguous_count ? ` (${result.ambiguous_count} ảnh trùng tên ở nhiều nơi)` : ""}. Mở lại dự án để chọn thư mục ảnh khác.`);
    } else if (total > 0) {
      await message(`Đã tìm lại ${total} ảnh ở vị trí mới và cập nhật dự án.`, { title: "Dự án đã chuyển chỗ" });
    }
  }

  async function openProjectPath(path: string) {
    await relocateProjectImages(path);
    const loaded = hydrateLoadedProject(await engineRequest<ProjectState>("load_project", { path, compact: true }));
    const nextOptions = { ...DEFAULT_OPTIONS, ...(loaded.settings as Partial<ExtractionOptions>) };
    const settingsMigrated = loaded.settings_migrated === true;
    setProject({
      ...loaded,
      settings_version: PROJECT_SETTINGS_VERSION,
      settings_migrated: false,
      settings: nextOptions,
    });
    setOptions(nextOptions);
    setProjectPath(path);
    resetMountedTabs(activeTab);
    onProjectReplaced(loaded.sources);
    setDirty(settingsMigrated);
    setError(null);
    setRecentProjects(rememberProject(path));
  }

  async function createProject() {
    if (!(await mayReplaceCurrentProject())) return;
    try {
      const path = await save({
        title: "Tạo dự án FrameForge",
        defaultPath: "FrameForge.ffproj",
        filters: [{ name: "Dự án FrameForge", extensions: ["ffproj"] }],
      });
      if (!path) return;
      await startNewProject(path);
    } catch (reason) {
      setError(String(reason));
    }
  }

  async function startNewProject(path: string) {
    const created = await engineRequest<{ id: string; name: string }>("create_project", {
      path,
      name: projectNameFromPath(path),
    });
    const empty: ProjectState = {
      id: created.id,
      name: created.name,
      settings_version: PROJECT_SETTINGS_VERSION,
      settings_migrated: false,
      sources: [],
      settings: DEFAULT_OPTIONS,
      images: [],
      class_names: [],
    };
    setProject(empty);
    projectPathRef.current = path;
    setProjectPath(path);
    setRecentProjects(rememberProject(path));
    resetMountedTabs(activeTab);
    setOptions(DEFAULT_OPTIONS);
    onProjectReplaced([]);
    setDirty(false);
    setError(null);
  }

  /** A blank workspace gets its project next to the chosen images; an existing one is reopened. */
  async function projectForImageFolder(folder: string): Promise<string> {
    const trimmed = folder.replace(/[\\/]+$/, "");
    const name = trimmed.slice(Math.max(trimmed.lastIndexOf("\\"), trimmed.lastIndexOf("/")) + 1) || "FrameForge";
    const path = `${trimmed}\\${name.replace(/[/\\:*?"<>|]/g, "-")}.ffproj`;
    try {
      await startNewProject(path);
    } catch (createError) {
      try {
        await openProjectPath(path);
      } catch {
        throw createError;
      }
    }
    return path;
  }

  async function openProject() {
    if (!(await mayReplaceCurrentProject())) return;
    try {
      const path = await open({
        title: "Mở dự án FrameForge",
        multiple: false,
        filters: [{ name: "Dự án FrameForge", extensions: ["ffproj"] }],
      });
      if (typeof path !== "string") return;
      await openProjectPath(path);
    } catch (reason) {
      setError(String(reason));
    }
  }

  async function openRecentProject(path: string, closeMenu: () => void) {
    closeMenu();
    if (path === projectPath) return;
    if (!(await mayReplaceCurrentProject())) return;
    try {
      await openProjectPath(path);
    } catch (reason) {
      setRecentProjects(forgetProject(path));
      setError(`Không mở được dự án "${projectNameFromPath(path)}": ${String(reason)}`);
    }
  }

  async function saveProject(): Promise<string | null> {
    if (classUpdatePending.current) {
      setError("Đang lưu danh sách lớp. Hãy thử lưu dự án khi thao tác hoàn tất.");
      return null;
    }
    if (annotationSaveFailed.current) {
      setError("Một số nhãn chưa được tự lưu. Quay lại Gán nhãn, tải lại ảnh và thử lưu nhãn trước.");
      return null;
    }
    try {
      let path = projectPath;
      if (!path) {
        path = await save({
          title: "Lưu dự án FrameForge",
          defaultPath: `${project.name.replace(/[/\\:*?"<>|]/g, "-") || "FrameForge"}.ffproj`,
          filters: [{ name: "Dự án FrameForge", extensions: ["ffproj"] }],
        });
      }
      if (!path) return null;
      const saved = await serializeProjectWrite(() => engineRequest<{ id: string; name: string; modified_at: string }>("save_project", {
        path,
        project: { ...project, settings: options },
      }));
      setProject((current) => ({
        ...current,
        id: saved.id,
        name: saved.name,
        settings_version: PROJECT_SETTINGS_VERSION,
        settings_migrated: false,
        settings: options,
      }));
      setProjectPath(path);
      setRecentProjects(rememberProject(path));
      setDirty(false);
      setError(null);
      setSavedNotice(true);
      if (savedNoticeTimer.current !== null) window.clearTimeout(savedNoticeTimer.current);
      savedNoticeTimer.current = window.setTimeout(() => setSavedNotice(false), 2000);
      return path;
    } catch (reason) {
      setError(String(reason));
      return null;
    }
  }

  async function importImages(givenPaths?: string[]) {
    setError(null);
    try {
      let path = projectPath;
      const blankWorkspace = !path && !project.images.length && !project.sources.length;
      if (!blankWorkspace && (!path || dirty)) {
        path = await saveProject();
        if (!path) return;
      }
      let paths = givenPaths ?? [];
      if (!givenPaths) {
        const chosen = await open({ title: "Chọn thư mục ảnh", directory: true, multiple: true });
        paths = Array.isArray(chosen) ? chosen : chosen ? [chosen] : [];
      }
      if (!paths.length) return;
      if (blankWorkspace) {
        if (!givenPaths) {
          path = await projectForImageFolder(paths[0]);
        } else {
          path = await saveProject();
          if (!path) return;
        }
      }
      if (!path) return;
      const projectFile = path;
      setImportingLabels(true);
      const preview = await engineRequest<ImageImportPreview>("import_images", { path: projectFile, paths, dry_run: true });
      if (!preview.new_images) {
        await message(`${preview.found_images} ảnh đều đã có trong dự án.`, { title: "Nhập ảnh", kind: "info" });
        return;
      }
      // Only JSON from other tools (LabelMe/X-AnyLabeling) lacks FrameForge's review status.
      const markReviewed = preview.json_images > 0 && await confirm(
        `${preview.json_images} ảnh đã có file JSON nhãn. Đánh dấu các ảnh có box là đã review để xuất thẳng vào dataset?\n\n`
          + "Chọn \"Chưa review\" nếu muốn duyệt lại từng ảnh. JSON do FrameForge ghi giữ nguyên trạng thái review của nó.",
        { title: "Nhập ảnh", kind: "info", okLabel: "Đã review", cancelLabel: "Chưa review" },
      );
      const result = await serializeProjectWrite(() => engineRequest<ImageImportResult>("import_images", {
        path: projectFile,
        paths,
        mark_reviewed: markReviewed,
      }));
      const loaded = hydrateLoadedProject(await serializeProjectWrite(() => engineRequest<ProjectState>("load_project", { path: projectFile, compact: true })));
      if (projectPathRef.current === projectFile || projectPath === projectFile) {
        setProject((current) => ({ ...current, images: loaded.images, class_names: loaded.class_names }));
      }
      const lines = [
        `Đã thêm ${result.imported_images}/${result.found_images} ảnh: ${result.labeled_images} ảnh có ${result.box_count} box`
          + `${result.reviewed_images ? ` (${result.reviewed_images} ảnh đã review)` : ""}, ${result.unlabeled_images} ảnh chưa gán.`,
        "Nhãn được lưu vào file .json cạnh mỗi ảnh.",
        result.skipped_existing ? `${result.skipped_existing} ảnh đã có trong dự án nên giữ nguyên.` : "",
        result.unknown_labels ? `${result.unknown_labels} box có nhãn ngoài class dự án được giữ nguyên trong JSON nhưng không hiện trong FrameForge.` : "",
        result.unsupported_shapes ? `${result.unsupported_shapes} shape không phải rectangle/polygon được giữ nguyên trong JSON.` : "",
        result.clipped_boxes ? `${result.clipped_boxes} box vượt biên ảnh đã được cắt vào trong ảnh.` : "",
        result.degenerate_boxes ? `${result.degenerate_boxes} box nhỏ hơn 1 px bị bỏ qua.` : "",
        result.error_count ? `${result.error_count} tệp lỗi, ví dụ: ${result.errors[0]?.message ?? ""}` : "",
      ].filter(Boolean);
      await message(lines.join("\n"), { title: "Nhập ảnh", kind: result.error_count ? "warning" : "info" });
    } catch (reason) {
      setError(String(reason));
    } finally {
      setImportingLabels(false);
    }
  }

  useEffect(() => () => {
    if (savedNoticeTimer.current !== null) window.clearTimeout(savedNoticeTimer.current);
  }, []);

  return {
    project,
    setProject,
    projectPath,
    setProjectPath,
    dirty,
    setDirty,
    options,
    setOptions,
    updateOptions,
    recentProjects,
    setRecentProjects,
    savedNotice,
    importingLabels,
    annotationSaveFailed,
    serializeProjectWrite,
    mayReplaceCurrentProject,
    createProject,
    openProject,
    openProjectPath,
    openRecentProject,
    saveProject,
    importImages,
    removeImagesFromState,
    loadLabelPreview,
    saveLabelImage,
    saveLabelSuggestions,
    deleteLabelImage,
    reviewLabelNegativeCandidate,
    applyProjectClasses,
    reviewLabelImages,
    runProjectInference,
  };
}
