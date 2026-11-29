import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { listen } from "@tauri-apps/api/event";
import { confirm, open } from "@tauri-apps/plugin-dialog";
import {
  Ban,
  Check,
  FileImage,
  Hand,
  MousePointer2,
  Redo2,
  Trash2,
  Undo2,
} from "lucide-react";
import "./ManualLabeling.css";
import { cancelEngineRequest, engineRequest, makeRequestId } from "./engine";
import { classShortcuts, filterImages, type ImageFilter } from "./labeling/filters";
import { boxesAt, clamp, moveBox, resizeBox, type Point, type ResizeHandle } from "./labeling/geometry";
import { ImageList } from "./labeling/ImageList";
import { LabelCanvas } from "./labeling/LabelCanvas";
import { ModelPanel } from "./labeling/ModelPanel";
import {
  classColor,
  classNameFor,
  DEFAULT_CONFIDENCE,
  MAX_ZOOM,
  MIN_ZOOM,
  ZOOM_STEP,
  type Annotation,
  type BatchInferenceResult,
  type Gesture,
  type InferenceAttempt,
  type InferenceProgress,
  type InferenceResult,
  type LabelImage,
  type LabelPreview,
  type NegativeCandidate,
  type Prediction,
  type RegisteredModel,
  type SaveState,
  type SaveSuggestionsResult,
  type Tool,
} from "./labeling/types";
import { useAnnotationHistory } from "./labeling/useAnnotationHistory";
import { useLabelShortcuts } from "./labeling/useLabelShortcuts";

export type { Annotation, InferenceAttempt, NegativeCandidate };

type SaveImage = (path: string, annotations: Annotation[], status: "ready" | "reviewed", fingerprint: string) => Promise<Annotation[]>;
type LoadPreview = (path: string) => Promise<LabelPreview>;
type SaveSuggestions = (path: string, predictions: Prediction[], checkpoint: string, fingerprint: string, skippedLargeObjects: number, replace: boolean) => Promise<SaveSuggestionsResult>;
type ReviewNegativeCandidate = (candidateId: string, action: "confirmed_negative" | "rejected", fingerprint?: string) => Promise<void>;
type RunBatchInference = (checkpoint: string, requestId: string, confidence: number, replace: boolean) => Promise<BatchInferenceResult>;
type ApplyProjectClasses = (classNames: string[]) => Promise<void>;

type Props = {
  images: LabelImage[];
  classNames: string[];
  loadPreview: LoadPreview;
  saveImage: SaveImage;
  saveSuggestions: SaveSuggestions;
  reviewNegativeCandidate: ReviewNegativeCandidate;
  runBatchInference: RunBatchInference;
  applyProjectClasses: ApplyProjectClasses;
  /** Saved project path; the last image opened is remembered per project. */
  projectKey?: string | null;
  /** Whether the labeling tab is currently visible; inactive tabs pause shortcuts and preview fetches. */
  active?: boolean;
  /** External request to switch the active filter (e.g. from Dataset tab). */
  filterRequest?: { filter: ImageFilter; token: number } | null;
  /** External request to open a specific image (e.g. from Extract gallery). */
  imageRequest?: { path: string; token: number } | null;
  onImportImages?: () => void;
  onGoExtract?: () => void;
  /** Reports whether an inference job is running in this tab. */
  onBusyChange?: (busy: boolean) => void;
  /** Asks and deletes an image with its JSON; resolves false when the user cancels. */
  deleteImage?: (path: string, boxCount: number) => Promise<boolean>;
  reviewImages?: (paths: string[]) => Promise<string | null>;
};

function pointFromPointer(event: PointerEvent<SVGSVGElement>, width: number, height: number): Point {
  const bounds = event.currentTarget.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return { x: 0, y: 0 };
  return {
    x: clamp((event.clientX - bounds.left) / bounds.width * width, 0, width),
    y: clamp((event.clientY - bounds.top) / bounds.height * height, 0, height),
  };
}

const LABEL_LIST_WIDTH_KEY = "frameforge.label-list-width.v1";
const MIN_LIST_WIDTH = 170;
const MAX_LIST_WIDTH = 420;
const DEFAULT_LIST_WIDTH = 220;

function readListWidth(): number {
  try {
    const raw = Number(localStorage.getItem(LABEL_LIST_WIDTH_KEY));
    return Number.isFinite(raw) ? clamp(raw, MIN_LIST_WIDTH, MAX_LIST_WIDTH) : DEFAULT_LIST_WIDTH;
  } catch {
    return DEFAULT_LIST_WIDTH;
  }
}

function lastImageKey(projectKey?: string | null) {
  return projectKey ? `frameforge.last-image.v1:${projectKey}` : null;
}

function readLastImage(projectKey?: string | null) {
  const key = lastImageKey(projectKey);
  try { return key ? localStorage.getItem(key) : null; } catch { return null; }
}

export default function ManualLabeling({ projectKey, active = true, filterRequest, imageRequest, onImportImages, onGoExtract, onBusyChange, deleteImage, reviewImages, images, classNames, loadPreview, saveImage, saveSuggestions, reviewNegativeCandidate, runBatchInference, applyProjectClasses }: Props) {
  const classes = classNames;
  const shortcuts = useMemo(() => classShortcuts(classes), [classes]);
  const shortcutLabel = (classId: number) => [...shortcuts].filter(([, id]) => id === classId).map(([key]) => key.toLocaleUpperCase("vi-VN")).join(" / ");
  const [activePath, setActivePath] = useState(() => {
    const saved = readLastImage(projectKey);
    return saved && images.some((item) => item.path === saved) ? saved : images[0]?.path ?? "";
  });
  const [imageFilter, setImageFilter] = useState<ImageFilter>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [listWidth, setListWidth] = useState(readListWidth);
  const listResizeDrag = useRef<{ startX: number; initialWidth: number } | null>(null);
  const [resuggestLabeled, setResuggestLabeled] = useState(false);
  const [bulkReviewing, setBulkReviewing] = useState(false);
  const [bulkReviewMessage, setBulkReviewMessage] = useState<string | null>(null);
  const [selectedAnnotationId, setSelectedAnnotationId] = useState<string | null>(null);
  const [tool, setTool] = useState<Tool>({ kind: "select" });
  const [lastDrawClassId, setLastDrawClassId] = useState(0);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [preview, setPreview] = useState<LabelPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [stageSize, setStageSize] = useState({ width: 0, height: 0 });
  const [zoom, setZoom] = useState(1);
  const [zoomLocked, setZoomLocked] = useState(false);
  const [showBoxLabels, setShowBoxLabels] = useState(true);
  const [showCrosshair, setShowCrosshair] = useState(true);
  const [pan, setPan] = useState<Point>({ x: 0, y: 0 });
  const [spaceHeld, setSpaceHeld] = useState(false);
  const view = useRef({ zoom: 1, pan: { x: 0, y: 0 } });
  view.current = { zoom, pan };
  const [gesture, setGesture] = useState<Gesture | null>(null);
  const [saveStates, setSaveStates] = useState<Record<string, SaveState>>({});
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelImportBusy, setModelImportBusy] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [confidencePercent, setConfidencePercent] = useState(Math.round(DEFAULT_CONFIDENCE * 100));
  const [applyingClasses, setApplyingClasses] = useState(false);
  const [classDraft, setClassDraft] = useState<string | null>(null);
  const [classError, setClassError] = useState<string | null>(null);
  const [inferenceBusy, setInferenceBusy] = useState(false);
  const [inferenceCancelling, setInferenceCancelling] = useState(false);
  const [inferenceProgress, setInferenceProgress] = useState<InferenceProgress | null>(null);
  const [inferenceMessage, setInferenceMessage] = useState<string | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);
  const [reviewingCandidateId, setReviewingCandidateId] = useState<string | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const gestureRef = useRef<Gesture | null>(null);
  const moveRafRef = useRef<number | null>(null);
  const pendingMoveRef = useRef<{ pan?: Point; gesture?: Gesture } | null>(null);
  const previewSequence = useRef(0);
  const loadedPreviewPath = useRef<string | null>(null);
  const activeInferenceId = useRef<string | null>(null);
  const annotationHistory = useAnnotationHistory();
  const saveRevisions = useRef(new Map<string, number>());

  const availableModels = useMemo(() => models.filter((model) => (
    model.checkpoint_usable && typeof model.checkpoint_path === "string" && (model.class_names?.length ?? 0) > 0
  )), [models]);
  const usableModels = useMemo(() => availableModels.filter((model) => (
    model.class_names?.length === classes.length
    && model.class_names.every((name, index) => name === classes[index])
  )), [availableModels, classes]);
  const selectedEntry = availableModels.find((model) => model.run_id === selectedModelId) ?? null;
  const selectedModel = usableModels.find((model) => model.run_id === selectedModelId) ?? null;
  const projectHasLabels = useMemo(
    () => images.some((item) => (item.annotations?.length ?? 0) > 0 || (item.negative_candidates?.length ?? 0) > 0),
    [images],
  );
  const confidenceValid = Number.isFinite(confidencePercent) && confidencePercent >= 1 && confidencePercent <= 99;
  const confidence = confidenceValid ? confidencePercent / 100 : DEFAULT_CONFIDENCE;
  const imagePosition = useMemo(() => new Map(images.map((item, index) => [item.path, index])), [images]);
  const activePos = imagePosition.get(activePath);
  const image = (activePos !== undefined ? images[activePos] : images[0]) ?? null;
  const visibleImages = useMemo(() => filterImages(images, imageFilter, searchQuery), [images, imageFilter, searchQuery]);
  const visiblePosition = useMemo(() => new Map(visibleImages.map((item, index) => [item.path, index])), [visibleImages]);
  const reviewedCount = useMemo(() => images.filter((item) => item.status === "reviewed").length, [images]);
  const annotations = image?.annotations ?? [];
  const activeAnnotations = useMemo(() => annotations.filter((item) => item.review_status !== "rejected"), [annotations]);
  const pendingSuggestions = annotations.filter((item) => item.source === "ai" && item.review_status === "needs_review");
  const negativeCandidates = image?.negative_candidates ?? [];
  const pendingNegativeCandidates = negativeCandidates.filter((item) => item.review_status === "needs_review");
  const inferenceQueue = useMemo(() => images.filter((item) => (
    item.status !== "reviewed"
    && !(item.annotations ?? []).some((annotation) => annotation.source === "manual" || annotation.review_status !== "rejected")
    && !(item.negative_candidates ?? []).some((candidate) => candidate.review_status !== "rejected")
    && !(selectedModel && (item.inference_attempts ?? []).some((attempt) => attempt.checkpoint_sha256 === selectedModel.checkpoint_sha256))
  )), [images, selectedModel]);
  const batchCount = resuggestLabeled ? images.length : inferenceQueue.length;
  const imageHasSuggestionState = Boolean(image && (activeAnnotations.length > 0
    || negativeCandidates.some((item) => item.review_status !== "rejected") || (image.inference_attempts ?? []).length > 0));
  const visibleIndex = image ? (visiblePosition.get(image.path) ?? -1) : -1;
  const canStepVisible = !inferenceBusy && visibleImages.length > 0 && !(visibleImages.length === 1 && visibleIndex === 0);
  const selectedAnnotation = activeAnnotations.find((item) => item.id === selectedAnnotationId) ?? null;
  const saveState = image ? saveStates[image.path] ?? { status: "saved" as const } : { status: "saved" as const };
  const sizeMismatch = Boolean(preview && image && (preview.width !== image.width || preview.height !== image.height));
  const canEdit = Boolean(image && preview && preview.image_fingerprint && !sizeMismatch && !inferenceBusy && !applyingClasses);
  const fitSize = useMemo(() => {
    if (!preview || !stageSize.width || !stageSize.height) return null;
    const scale = Math.min(stageSize.width / preview.width, stageSize.height / preview.height);
    return { width: preview.width * scale, height: preview.height * scale, scale: scale * zoom };
  }, [preview, stageSize, zoom]);
  const handleSize = fitSize ? 12 / fitSize.scale : 12;
  const strokeWidth = fitSize ? 2 / fitSize.scale : 2;
  const modelBusy = modelsLoading || inferenceBusy || modelImportBusy || applyingClasses;

  const refreshModels = useCallback(async () => {
    setModelsLoading(true);
    setModelError(null);
    try {
      const result = await engineRequest<{ runs: RegisteredModel[] }>("list_models");
      setModels(result.runs ?? []);
    } catch (reason) {
      setModelError(String(reason));
    } finally {
      setModelsLoading(false);
    }
  }, []);

  async function deleteSelectedModel() {
    const model = selectedEntry;
    if (!model || modelBusy) return;
    const approved = await confirm(
      `Xóa model "${model.model ?? "YOLO"} · ${model.display_name ?? model.run_id.slice(0, 8)}" khỏi FrameForge?\n\nBox đã gán bằng model này vẫn giữ nguyên. File .onnx gốc của bạn không bị xóa.`,
      { title: "Xóa model", kind: "warning", okLabel: "Xóa model", cancelLabel: "Hủy" },
    );
    if (!approved) return;
    setModelError(null);
    try {
      await engineRequest("delete_model", { run_id: model.run_id });
      setSelectedModelId("");
      await refreshModels();
    } catch (reason) {
      setModelError(String(reason));
    }
  }

  async function importModelCheckpoint() {
    setModelError(null);
    setModelImportBusy(true);
    try {
      const selected = await open({
        title: "Chọn model YOLO",
        multiple: false,
        filters: [{ name: "YOLO ONNX", extensions: ["onnx"] }],
      });
      if (typeof selected !== "string") return;
      setInferenceError(null);
      setInferenceMessage(null);
      const imported = await engineRequest<{
        run_id: string;
        checkpoint_path: string;
        class_names: string[];
        architecture: string;
        model?: string;
        display_name: string;
      }>("import_yolo_checkpoint", { path: selected, trust_source: true });
      await refreshModels();
      setSelectedModelId(imported.run_id);
      const matchesProject = imported.class_names.length === classes.length
        && imported.class_names.every((name, index) => name === classes[index]);
      if (matchesProject) {
        setInferenceMessage(`Đã nhập ${imported.model ?? imported.architecture} với class ${imported.class_names.join(", ")}. Model sẵn sàng để gợi ý box.`);
      } else if (!projectHasLabels && await confirm(
        `Model dùng class: ${imported.class_names.join(", ")}.\nDự án đang dùng: ${classes.join(", ")}.\n\nDự án chưa có nhãn nào. Đổi class của dự án theo model để dùng model này?`,
        { title: "Dùng class của model", kind: "info", okLabel: "Dùng class của model", cancelLabel: "Giữ class hiện tại" },
      )) {
        await applyProjectClasses(imported.class_names);
        setInferenceMessage(`Đã nhập ${imported.model ?? imported.architecture}; dự án dùng class ${imported.class_names.join(", ")}. Model sẵn sàng để gợi ý box.`);
      } else {
        setInferenceMessage(`Đã nhập ${imported.model ?? imported.architecture} · lớp không khớp dự án`);
      }
    } catch (reason) {
      setModelError(String(reason));
    } finally {
      setModelImportBusy(false);
    }
  }

  useEffect(() => { void refreshModels(); }, [refreshModels]);

  useEffect(() => {
    if (availableModels.some((model) => model.run_id === selectedModelId)) return;
    setSelectedModelId(usableModels[0]?.run_id ?? availableModels[0]?.run_id ?? "");
  }, [availableModels, usableModels, selectedModelId]);

  async function adoptModelClasses(model: RegisteredModel) {
    const names = model.class_names ?? [];
    if (!names.length || projectHasLabels || applyingClasses) return;
    setApplyingClasses(true);
    setModelError(null);
    try {
      await applyProjectClasses(names);
      setSelectedModelId(model.run_id);
      setInferenceMessage(`Dự án dùng class của model: ${names.join(", ")}. Model sẵn sàng để gợi ý box.`);
    } catch (reason) {
      setModelError(String(reason));
    } finally {
      setApplyingClasses(false);
    }
  }

  async function saveClasses() {
    if (classDraft === null || applyingClasses || inferenceBusy || modelImportBusy) return;
    const names = classDraft.split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
    if (!names.length) {
      setClassError("Hãy nhập ít nhất một tên lớp.");
      return;
    }
    const next = projectHasLabels ? [...classes, ...names] : names;
    if (next.length > 1000 || next.some((name) => [...name].length > 200)) {
      setClassError("Tối đa 1000 lớp, mỗi tên tối đa 200 ký tự.");
      return;
    }
    if (new Set(next.map((name) => name.toLowerCase())).size !== next.length) {
      setClassError("Tên lớp bị trùng nhau.");
      return;
    }
    setApplyingClasses(true);
    setClassError(null);
    try {
      await applyProjectClasses(next);
      setTool({ kind: "select" });
      setClassDraft(null);
    } catch (reason) {
      setClassError(String(reason));
    } finally {
      setApplyingClasses(false);
    }
  }

  useEffect(() => {
    if (images.some((item) => item.path === activePath)) return;
    const saved = readLastImage(projectKey);
    setActivePath(saved && images.some((item) => item.path === saved) ? saved : images[0]?.path ?? "");
  }, [activePath, images, projectKey]);

  useEffect(() => {
    try { localStorage.setItem(LABEL_LIST_WIDTH_KEY, String(Math.round(listWidth))); } catch { /* per-device convenience only */ }
  }, [listWidth]);

  const lastFilterToken = useRef(0);
  useEffect(() => {
    if (!filterRequest || filterRequest.token === lastFilterToken.current) return;
    lastFilterToken.current = filterRequest.token;
    setImageFilter(filterRequest.filter);
    setSearchQuery("");
    const matching = filterImages(images, filterRequest.filter, "");
    if (matching.length > 0 && !matching.some((item) => item.path === activePath)) {
      setActivePath(matching[0].path);
      setSelectedAnnotationId(null);
      if (!zoomLocked) fitView();
    }
  }, [filterRequest, images, activePath, zoomLocked]);

  const lastImageToken = useRef(0);
  useEffect(() => {
    if (!imageRequest || imageRequest.token === lastImageToken.current) return;
    if (!images.some((item) => item.path === imageRequest.path)) return;
    lastImageToken.current = imageRequest.token;
    setImageFilter("all");
    setSearchQuery("");
    setActivePath(imageRequest.path);
    setSelectedAnnotationId(null);
    if (!zoomLocked) fitView();
  }, [imageRequest, images, zoomLocked]);

  useEffect(() => {
    const key = lastImageKey(projectKey);
    if (!key || !activePath) return;
    try { localStorage.setItem(key, activePath); } catch { /* per-device convenience only */ }
  }, [activePath, projectKey]);

  useEffect(() => {
    onBusyChange?.(inferenceBusy);
    return () => { onBusyChange?.(false); };
  }, [inferenceBusy, onBusyChange]);

  // The canvas stage only mounts once there is an image; a project that starts empty must attach
  // the observer after images are imported, otherwise the stage stays 0×0 and nothing is drawn.
  const stageMounted = Boolean(image);
  useEffect(() => {
    const node = stageRef.current;
    if (!stageMounted || !node) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0 && entry.contentRect.height > 0) {
        setStageSize({ width: entry.contentRect.width, height: entry.contentRect.height });
      }
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [stageMounted]);

  useEffect(() => {
    if (!image) {
      loadedPreviewPath.current = null;
      setPreview(null);
      setPreviewLoading(false);
      return;
    }
    if (!active) return;
    if (loadedPreviewPath.current === image.path) return;
    const sequence = ++previewSequence.current;
    loadedPreviewPath.current = image.path;
    let settled = false;
    setPreview(null);
    setPreviewError(null);
    setPreviewLoading(true);
    loadPreview(image.path)
      .then((value) => {
        if (previewSequence.current === sequence) {
          settled = true;
          setPreview(value);
        }
      })
      .catch((reason) => {
        if (previewSequence.current === sequence) {
          loadedPreviewPath.current = null;
          setPreviewError(String(reason));
        }
      })
      .finally(() => {
        if (previewSequence.current === sequence) setPreviewLoading(false);
      });
    return () => {
      if (!settled && previewSequence.current === sequence) {
        previewSequence.current += 1;
        loadedPreviewPath.current = null;
      }
    };
  }, [active, image?.path, loadPreview]);

  useEffect(() => () => {
    const id = activeInferenceId.current;
    if (id) {
      activeInferenceId.current = null;
      void cancelEngineRequest(id).catch(() => undefined);
    }
  }, []);

  function setCurrentGesture(next: Gesture | null) {
    // A frame-queued move from the previous gesture must not bring it back after Esc/V/W/class keys.
    cancelScheduledMove();
    gestureRef.current = next;
    setGesture(next);
  }

  function persist(path: string, nextAnnotations: Annotation[], status: "ready" | "reviewed", fingerprint: string | undefined) {
    if (!fingerprint) {
      setSaveStates((current) => ({ ...current, [path]: { status: "error", message: "Không có fingerprint của ảnh preview nên chưa thể lưu nhãn." } }));
      return;
    }
    const revision = (saveRevisions.current.get(path) ?? 0) + 1;
    saveRevisions.current.set(path, revision);
    setSaveStates((current) => ({ ...current, [path]: { status: "saving" } }));
    void saveImage(path, nextAnnotations, status, fingerprint).then(() => {
      if (saveRevisions.current.get(path) !== revision) return;
      setSaveStates((current) => ({ ...current, [path]: { status: "saved" } }));
    }).catch((reason) => {
      if (saveRevisions.current.get(path) !== revision) return;
      setSaveStates((current) => ({ ...current, [path]: { status: "error", message: String(reason) } }));
    });
  }

  async function startInference() {
    if (!image || !preview?.image_fingerprint || !selectedModel?.checkpoint_path || inferenceBusy) return;
    const replace = activeAnnotations.length > 0 || negativeCandidates.some((item) => item.review_status !== "rejected")
      || (image.inference_attempts ?? []).length > 0;
    if (replace && activeAnnotations.length > 0 && !(await confirm(
      `Gợi ý lại sẽ xóa ${activeAnnotations.length} box hiện có của ảnh này.`,
      { title: "Gợi ý lại", kind: "warning", okLabel: "Gợi ý lại", cancelLabel: "Hủy" },
    ))) return;
    setInferenceBusy(true);
    setInferenceCancelling(false);
    setInferenceProgress(null);
    setInferenceMessage(null);
    setInferenceError(null);
    const id = makeRequestId("label");
    activeInferenceId.current = id;
    let dispose: (() => void) | undefined;
    try {
      dispose = await listen<{ id: string; progress: InferenceProgress }>("engine-progress", (event) => {
        if (event.payload.id === id) setInferenceProgress(event.payload.progress);
      });
      const result = await engineRequest<InferenceResult>(
        "predict_crops",
        { checkpoint: selectedModel.checkpoint_path, images: [image.path], confidence_threshold: confidence },
        id,
      );
      if (activeInferenceId.current !== id) return;
      if (result.status === "cancelled") {
        setInferenceMessage("Đã dừng inference; không lưu gợi ý.");
        return;
      }
      const predictions = result.results[0]?.predictions ?? [];
      const skippedLargeObjects = result.results[0]?.skipped_large_objects ?? 0;
      const saved = await saveSuggestions(image.path, predictions, selectedModel.checkpoint_path, preview.image_fingerprint, skippedLargeObjects, replace);
      if (replace) annotationHistory.deleteForPath(image.path);
      if (skippedLargeObjects > 0 && predictions.length === 0) {
        setInferenceMessage(`Bỏ qua ${skippedLargeObjects} box chạm biên crop.`);
        return;
      }
      const resultMessage = saved.negative_candidate ? "Không phát hiện box." : `${saved.annotations.length} gợi ý.`;
      setInferenceMessage(skippedLargeObjects > 0 ? `${resultMessage} Bỏ qua ${skippedLargeObjects} box chạm biên crop.` : resultMessage);
    } catch (reason) {
      setInferenceError(String(reason));
    } finally {
      dispose?.();
      activeInferenceId.current = null;
      setInferenceBusy(false);
      setInferenceCancelling(false);
    }
  }

  async function startBatchInference() {
    if (!selectedModel?.checkpoint_path || inferenceBusy || batchCount === 0) return;
    if (resuggestLabeled && !(await confirm(
      `Gợi ý lại ${images.length} ảnh sẽ xóa mọi box hiện có (kể cả box đã duyệt hoặc tự vẽ) của các ảnh đó.`,
      { title: "Gợi ý lại tất cả", kind: "warning", okLabel: "Gợi ý lại", cancelLabel: "Hủy" },
    ))) return;
    if (resuggestLabeled) annotationHistory.clearAll();
    setInferenceBusy(true);
    setInferenceCancelling(false);
    setInferenceProgress(null);
    setInferenceMessage(null);
    setInferenceError(null);
    const id = makeRequestId("label");
    activeInferenceId.current = id;
    let dispose: (() => void) | undefined;
    try {
      dispose = await listen<{ id: string; progress: InferenceProgress }>("engine-progress", (event) => {
        if (event.payload.id === id) setInferenceProgress(event.payload.progress);
      });
      const result = await runBatchInference(selectedModel.checkpoint_path, id, confidence, resuggestLabeled);
      if (activeInferenceId.current !== id) return;
      setInferenceMessage(`${result.status === "cancelled" ? "Đã dừng" : "Xong"}: ${result.processed_images} ảnh · ${result.images_with_detections} có box · ${result.candidate_negative_count} không phát hiện${result.skipped_changed ? ` · ${result.skipped_changed} ảnh lỗi` : ""}.`);
    } catch (reason) {
      setInferenceError(String(reason));
    } finally {
      dispose?.();
      activeInferenceId.current = null;
      setInferenceBusy(false);
      setInferenceCancelling(false);
    }
  }

  async function reviewCandidate(candidate: NegativeCandidate, action: "confirmed_negative" | "rejected") {
    if (!preview?.image_fingerprint || reviewingCandidateId) return;
    if (action === "confirmed_negative" && (
      preview.image_fingerprint !== candidate.image_fingerprint
      || activeAnnotations.length > 0
      || pendingNegativeCandidates.length > 1
    )) return;
    setReviewingCandidateId(candidate.id);
    setInferenceError(null);
    try {
      await reviewNegativeCandidate(
        candidate.id,
        action,
        action === "confirmed_negative" ? preview.image_fingerprint : undefined,
      );
      setInferenceMessage(action === "confirmed_negative"
        ? "Đã xác nhận ảnh âm tính. Ảnh trống này có thể được đưa vào dataset."
        : "Đã loại candidate âm tính. Ảnh cần được gán nhãn trước khi xuất dataset.");
    } catch (reason) {
      setInferenceError(String(reason));
    } finally {
      setReviewingCandidateId(null);
    }
  }

  async function cancelInference() {
    const id = activeInferenceId.current;
    if (!id || inferenceCancelling) return;
    setInferenceCancelling(true);
    try {
      await cancelEngineRequest(id);
    } catch (reason) {
      setInferenceError(String(reason));
      setInferenceCancelling(false);
    }
  }

  /**
   * Saves the image's boxes. Boxes a person draws or edits need no review (user rule): they are stored
   * as reviewed. Only AI suggestions wait for review, so without an explicit ``requestedStatus`` an image
   * is reviewed once it has boxes and no AI suggestion or empty-image candidate is pending.
   */
  function commit(nextAnnotations: Annotation[], requestedStatus?: "ready" | "reviewed") {
    if (!image || !canEdit || !preview) return;
    annotationHistory.push(image.path, annotations, image.status === "reviewed" ? "reviewed" : "ready");
    const previousById = new Map(annotations.map((annotation) => [annotation.id, annotation]));
    const next = nextAnnotations.map((annotation) => {
      const previous = previousById.get(annotation.id);
      if (!previous) {
        return {
          ...annotation,
          source: "manual" as const,
          confidence: null,
          review_status: "reviewed" as const,
          source_model_id: null,
          checkpoint_sha256: null,
        };
      }
      const changed = previous.class_id !== annotation.class_id
        || previous.x_min !== annotation.x_min || previous.y_min !== annotation.y_min
        || previous.x_max !== annotation.x_max || previous.y_max !== annotation.y_max;
      let reviewStatus = annotation.review_status;
      if (previous.source === "manual") reviewStatus = "reviewed";
      else if (changed && previous.review_status === "needs_review") reviewStatus = "reviewed";
      return {
        ...annotation,
        source: previous.source,
        confidence: previous.confidence,
        source_model_id: previous.source_model_id,
        checkpoint_sha256: previous.checkpoint_sha256,
        review_status: reviewStatus,
      };
    });
    const pendingAi = next.some((annotation) => annotation.source === "ai" && annotation.review_status === "needs_review")
      || pendingNegativeCandidates.length > 0;
    const hasBoxes = next.some((annotation) => annotation.review_status !== "rejected");
    const status = pendingAi ? "ready" : requestedStatus ?? (hasBoxes ? "reviewed" : "ready");
    persist(image.path, next, status, preview.image_fingerprint);
  }

  function undo() {
    if (!image || !canEdit || !preview) return;
    const snapshot = annotationHistory.popUndo(image.path, annotations, image.status === "reviewed" ? "reviewed" : "ready");
    if (!snapshot) return;
    persist(image.path, snapshot.annotations, snapshot.status, preview.image_fingerprint);
  }

  function redo() {
    if (!image || !canEdit || !preview) return;
    const snapshot = annotationHistory.popRedo(image.path, annotations, image.status === "reviewed" ? "reviewed" : "ready");
    if (!snapshot) return;
    persist(image.path, snapshot.annotations, snapshot.status, preview.image_fingerprint);
  }

  function deleteSelected() {
    if (!selectedAnnotation) return;
    commit(selectedAnnotation.source === "ai"
      ? annotations.map((annotation) => annotation.id === selectedAnnotation.id ? { ...annotation, review_status: "rejected" } : annotation)
      : annotations.filter((annotation) => annotation.id !== selectedAnnotation.id));
    setSelectedAnnotationId(null);
  }

  /** Moves through the filtered list; ``onlyTodo`` skips images already reviewed. */
  function stepImage(direction: 1 | -1, onlyTodo = false) {
    const list = visibleImages;
    if (!list.length) return;
    const start = list.findIndex((item) => item.path === image?.path);
    for (let offset = 1; offset <= list.length; offset += 1) {
      const index = start < 0
        ? (direction > 0 ? offset - 1 : list.length - offset)
        : (start + direction * offset + list.length) % list.length;
      const candidate = list[index];
      if (!onlyTodo || candidate.status !== "reviewed") {
        if (candidate.path !== image?.path) selectImage(candidate.path);
        return;
      }
    }
  }

  async function reviewVisibleImages() {
    if (!reviewImages || bulkReviewing || inferenceBusy || visibleImages.length === 0) return;
    setBulkReviewing(true);
    setBulkReviewMessage(null);
    try {
      const summary = await reviewImages(visibleImages.map((item) => item.path));
      if (summary) setBulkReviewMessage(summary);
    } catch (reason) {
      setBulkReviewMessage(String(reason));
    } finally {
      setBulkReviewing(false);
    }
  }

  async function deleteCurrentImage() {
    if (!image || !deleteImage || inferenceBusy) return;
    const list = visibleImages.length ? visibleImages : images;
    const index = list.findIndex((item) => item.path === image.path);
    const next = list[index + 1] ?? list[index - 1] ?? null;
    try {
      if (await deleteImage(image.path, activeAnnotations.length) && next) selectImage(next.path);
    } catch (reason) {
      setPreviewError(String(reason));
    }
  }

  function selectImage(path: string) {
    if (inferenceBusy) return;
    setActivePath(path);
    setSelectedAnnotationId(null);
    if (!zoomLocked) fitView();
    setPreviewError(null);
  }

  function refreshPreview() {
    if (!image) return;
    const sequence = ++previewSequence.current;
    const path = image.path;
    loadedPreviewPath.current = path;
    setPreview(null);
    setPreviewError(null);
    setPreviewLoading(true);
    void loadPreview(path)
      .then((value) => {
        if (previewSequence.current === sequence) setPreview(value);
      })
      .catch((reason) => {
        if (previewSequence.current === sequence) {
          loadedPreviewPath.current = null;
          setPreviewError(String(reason));
        }
      })
      .finally(() => {
        if (previewSequence.current === sequence) setPreviewLoading(false);
      });
  }

  function zoomAt(nextZoom: number, clientX?: number, clientY?: number) {
    const target = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, nextZoom));
    const { zoom: current, pan: currentPan } = view.current;
    if (target === current) return;
    const bounds = stageRef.current?.getBoundingClientRect();
    const mx = bounds && clientX !== undefined ? clientX - (bounds.left + bounds.width / 2) : 0;
    const my = bounds && clientY !== undefined ? clientY - (bounds.top + bounds.height / 2) : 0;
    const ratio = target / current;
    const next = { x: mx - (mx - currentPan.x) * ratio, y: my - (my - currentPan.y) * ratio };
    view.current = { zoom: target, pan: next };
    setZoom(target);
    setPan(next);
  }

  function fitView() {
    view.current = { zoom: 1, pan: { x: 0, y: 0 } };
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const steps = Math.max(-4, Math.min(4, -event.deltaY / (event.deltaMode === 1 ? 3 : 100)));
      zoomAt(view.current.zoom * Math.pow(ZOOM_STEP, steps), event.clientX, event.clientY);
    };
    stage.addEventListener("wheel", onWheel, { passive: false });
    return () => stage.removeEventListener("wheel", onWheel);
  });

  function retrySave() {
    if (!image || !preview) return;
    persist(image.path, annotations, image.status === "reviewed" ? "reviewed" : "ready", preview.image_fingerprint);
  }

  function onPointerDown(event: PointerEvent<SVGSVGElement>) {
    if (!image || !preview) return;
    if (event.button === 2 || event.button === 1 || (event.button === 0 && spaceHeld)) {
      event.preventDefault();
      event.currentTarget.setPointerCapture(event.pointerId);
      setCurrentGesture({ kind: "pan", pointerId: event.pointerId, start: { x: event.clientX, y: event.clientY }, pan });
      return;
    }
    if (!canEdit || event.button !== 0) return;
    const point = pointFromPointer(event, preview.width, preview.height);
    const target = event.target as Element;
    const handleElement = target.closest("[data-handle]") as SVGElement | null;
    const handleBoxId = (target.closest("[data-annotation-id]") as SVGElement | null)?.dataset.annotationId;
    const handleBox = handleElement ? annotations.find((annotation) => annotation.id === handleBoxId) : undefined;
    const bounds = event.currentTarget.getBoundingClientRect();
    const tolerance = 2 * preview.width / Math.max(1, bounds.width);
    const candidates = boxesAt(activeAnnotations, point, tolerance);
    const selectedHit = candidates.find((annotation) => annotation.id === selectedAnnotationId);
    const box = selectedHit ?? candidates[0];
    const cycleId = selectedHit && candidates.length > 1
      ? candidates[(candidates.indexOf(selectedHit) + 1) % candidates.length].id
      : undefined;
    const startScreen = { x: event.clientX, y: event.clientY };
    event.currentTarget.focus();
    event.currentTarget.setPointerCapture(event.pointerId);

    if (handleBox && handleElement?.dataset.handle) {
      setSelectedAnnotationId(handleBox.id);
      setCurrentGesture({ kind: "resize", pointerId: event.pointerId, start: point, current: point, box: handleBox, handle: handleElement.dataset.handle as ResizeHandle });
    } else if (selectedHit) {
      setCurrentGesture({ kind: "move", pointerId: event.pointerId, start: point, current: point, box: selectedHit, startScreen, cycleId });
    } else if (tool.kind === "draw" && classes[tool.classId] !== undefined) {
      setSelectedAnnotationId(null);
      setCurrentGesture({
        kind: "draw", pointerId: event.pointerId, start: point, current: point, classId: tool.classId,
        clickBoxId: box?.id, startScreen,
      });
    } else if (tool.kind === "pan") {
      setCurrentGesture({ kind: "pan", pointerId: event.pointerId, start: { x: event.clientX, y: event.clientY }, pan });
    } else if (box) {
      setSelectedAnnotationId(box.id);
      setCurrentGesture({ kind: "move", pointerId: event.pointerId, start: point, current: point, box, startScreen });
    } else {
      setSelectedAnnotationId(null);
      setCurrentGesture(null);
    }
  }

  function flushScheduledMove() {
    moveRafRef.current = null;
    const pending = pendingMoveRef.current;
    pendingMoveRef.current = null;
    if (!pending) return;
    if (pending.pan) {
      setPan(pending.pan);
    }
    if (pending.gesture) {
      setCurrentGesture(pending.gesture);
    }
  }

  function cancelScheduledMove() {
    if (moveRafRef.current !== null) {
      cancelAnimationFrame(moveRafRef.current);
      moveRafRef.current = null;
    }
    pendingMoveRef.current = null;
  }

  useEffect(() => () => cancelScheduledMove(), []);

  function onPointerMove(event: PointerEvent<SVGSVGElement>) {
    const current = gestureRef.current;
    if (!current || current.pointerId !== event.pointerId) return;
    if (current.kind === "pan") {
      const next = {
        x: current.pan.x + event.clientX - current.start.x,
        y: current.pan.y + event.clientY - current.start.y,
      };
      view.current = { zoom: view.current.zoom, pan: next };
      pendingMoveRef.current = { pan: next };
      if (moveRafRef.current === null) {
        moveRafRef.current = requestAnimationFrame(flushScheduledMove);
      }
      return;
    }
    const point = pointFromPointer(event, preview?.width ?? 0, preview?.height ?? 0);
    const nextGesture = { ...current, current: point };
    gestureRef.current = nextGesture;
    pendingMoveRef.current = { gesture: nextGesture };
    if (moveRafRef.current === null) {
      moveRafRef.current = requestAnimationFrame(flushScheduledMove);
    }
  }

  function onPointerUp(event: PointerEvent<SVGSVGElement>) {
    cancelScheduledMove();
    const current = gestureRef.current;
    if (!current || current.pointerId !== event.pointerId || !image || !preview) return;
    const clicked = (current.kind === "draw" || current.kind === "move") && current.startScreen
      && Math.hypot(event.clientX - current.startScreen.x, event.clientY - current.startScreen.y) < 4;
    if (current.kind === "move" && clicked) {
      if (current.cycleId) setSelectedAnnotationId(current.cycleId);
    } else if (current.kind === "draw" && clicked && current.clickBoxId) {
      setSelectedAnnotationId(current.clickBoxId);
    } else if (current.kind === "draw" && !clicked) {
      const point = pointFromPointer(event, preview.width, preview.height);
      const box: Annotation = {
        id: globalThis.crypto?.randomUUID?.() ?? `box-${Date.now()}-${Math.random().toString(16).slice(2)}`,
        class_id: current.classId,
        x_min: Math.min(current.start.x, point.x),
        y_min: Math.min(current.start.y, point.y),
        x_max: Math.max(current.start.x, point.x),
        y_max: Math.max(current.start.y, point.y),
        confidence: null,
        source: "manual",
        review_status: "unreviewed",
      };
      if (box.x_max - box.x_min >= 1 && box.y_max - box.y_min >= 1) {
        commit([...annotations, box]);
        setSelectedAnnotationId(box.id);
      }
    } else if (current.kind === "move" || current.kind === "resize") {
      const point = pointFromPointer(event, preview.width, preview.height);
      const updated = current.kind === "move"
        ? moveBox(current.box, current.start, point, preview.width, preview.height)
        : resizeBox(current.box, current.handle, point, preview.width, preview.height);
      if (updated.x_min !== current.box.x_min || updated.y_min !== current.box.y_min
        || updated.x_max !== current.box.x_max || updated.y_max !== current.box.y_max) {
        commit(annotations.map((annotation) => annotation.id === updated.id ? updated : annotation));
      }
    }
    setCurrentGesture(null);
  }

  function onKeyDown(event: globalThis.KeyboardEvent) {
    if (!active) return;
    if (event.defaultPrevented) return;
    const target = (event.target instanceof Element ? event.target : document.body) as HTMLElement;
    if (showShortcuts && event.key === "Escape") {
      event.preventDefault();
      setShowShortcuts(false);
      return;
    }
    if (target.closest("input, textarea, select, [contenteditable='true'], [role='dialog']")) return;
    const command = event.metaKey || event.ctrlKey;
    const key = event.key.toLocaleLowerCase("vi-VN");
    if (!command && !event.altKey && event.key === "?") {
      event.preventDefault();
      setShowShortcuts((current) => !current);
      return;
    }
    if (!command && !gesture && selectedAnnotation && preview && canEdit && event.key.startsWith("Arrow")) {
      const delta = event.shiftKey ? 10 : 1;
      const dx = event.key === "ArrowLeft" ? -delta : event.key === "ArrowRight" ? delta : 0;
      const dy = event.key === "ArrowUp" ? -delta : event.key === "ArrowDown" ? delta : 0;
      if (dx || dy) {
        event.preventDefault();
        const updated = event.altKey
          ? resizeBox(selectedAnnotation, dx < 0 ? "w" : dx > 0 ? "e" : dy < 0 ? "n" : "s", {
            x: dx < 0 ? selectedAnnotation.x_min + dx : selectedAnnotation.x_max + dx,
            y: dy < 0 ? selectedAnnotation.y_min + dy : selectedAnnotation.y_max + dy,
          }, preview.width, preview.height)
          : moveBox(selectedAnnotation, { x: 0, y: 0 }, { x: dx, y: dy }, preview.width, preview.height);
        commit(annotations.map((annotation) => annotation.id === updated.id ? updated : annotation));
        return;
      }
    }
    if (!command && !event.altKey && !gesture && (key === "d" || event.key === "PageDown")) {
      event.preventDefault();
      stepImage(1);
      return;
    }
    if (!command && !event.altKey && !gesture && (key === "a" || event.key === "PageUp")) {
      event.preventDefault();
      stepImage(-1);
      return;
    }
    if (!command && !event.altKey && (event.key === "+" || event.key === "=")) {
      event.preventDefault();
      zoomAt(view.current.zoom * ZOOM_STEP);
      return;
    }
    if (!command && !event.altKey && (event.key === "-" || event.key === "_")) {
      event.preventDefault();
      zoomAt(view.current.zoom / ZOOM_STEP);
      return;
    }
    if (!command && !event.altKey && event.key === "0") {
      event.preventDefault();
      fitView();
      return;
    }
    if (!command && !event.altKey && !gesture && key === "n") {
      event.preventDefault();
      stepImage(1, true);
      return;
    }
    if (!command && !event.altKey && !gesture && key === "h") {
      event.preventDefault();
      setShowBoxLabels((current) => !current);
      return;
    }
    if (!command && !event.altKey && !gesture && key === "v") {
      event.preventDefault();
      setCurrentGesture(null);
      setTool({ kind: "select" });
      return;
    }
    if (!command && !event.altKey && !gesture && key === "w") {
      if (!canEdit || classes.length === 0) return;
      event.preventDefault();
      const classId = lastDrawClassId < classes.length ? lastDrawClassId : 0;
      setSelectedAnnotationId(null);
      setCurrentGesture(null);
      setLastDrawClassId(classId);
      setTool({ kind: "draw", classId });
      return;
    }
    if (!command && !event.altKey && !gesture && key === "e") {
      // Confirm pending empty-image candidate only when preview is loaded and fingerprint matches.
      if (!canEdit || !preview?.image_fingerprint || pendingNegativeCandidates.length !== 1 || activeAnnotations.length > 0 || reviewingCandidateId !== null) return;
      const candidate = pendingNegativeCandidates[0];
      if (preview.image_fingerprint !== candidate.image_fingerprint) return;
      event.preventDefault();
      void reviewCandidate(candidate, "confirmed_negative");
      return;
    }
    if (!command && !event.altKey && !gesture && event.key === "Enter") {
      event.preventDefault();
      if (image && image.status !== "reviewed") {
        if (!canEdit || pendingNegativeCandidates.length > 0) return;
        commit(annotations.map((item) => (
          item.source === "ai" && item.review_status === "needs_review" ? { ...item, review_status: "reviewed" as const } : item
        )), "reviewed");
      }
      stepImage(1, true);
      return;
    }
    if (command && event.key.toLowerCase() === "z") {
      event.preventDefault();
      if (event.shiftKey) redo(); else undo();
    } else if (command && event.key.toLowerCase() === "y") {
      event.preventDefault();
      redo();
    } else if (event.key === "Delete" && event.shiftKey) {
      event.preventDefault();
      void deleteCurrentImage();
    } else if (event.key === "Delete" || event.key === "Backspace") {
      if (!selectedAnnotation) return;
      event.preventDefault();
      deleteSelected();
    } else if (event.key === "Escape") {
      setCurrentGesture(null);
      setTool({ kind: "select" });
    } else if (!command && !event.altKey && shortcuts.has(event.key.toLocaleLowerCase("vi-VN"))) {
      const classId = shortcuts.get(event.key.toLocaleLowerCase("vi-VN"))!;
      if (!canEdit || event.repeat) return;
      event.preventDefault();
      if (selectedAnnotation) {
        if (selectedAnnotation.class_id !== classId) changeClass(selectedAnnotation, classId);
      } else {
        setCurrentGesture(null);
        setLastDrawClassId(classId);
        setTool({ kind: "draw", classId });
      }
    }
  }

  useLabelShortcuts({ active, onKeyDown, onSpaceHeldChange: setSpaceHeld });

  function markReviewed() {
    if (!image || !canEdit || (image.status !== "reviewed" && (pendingSuggestions.length > 0 || pendingNegativeCandidates.length > 0))) return;
    const status = image.status === "reviewed" ? "ready" : "reviewed";
    commit(annotations, status);
  }

  function changeClass(annotation: Annotation, classId: number) {
    commit(annotations.map((item) => item.id === annotation.id ? { ...item, class_id: classId } : item));
  }

  function reviewSuggestion(annotation: Annotation, review_status: "reviewed" | "rejected") {
    if (annotation.source !== "ai" || annotation.review_status !== "needs_review") return;
    commit(annotations.map((item) => item.id === annotation.id ? { ...item, review_status } : item));
  }

  function reviewAllSuggestions(review_status: "reviewed" | "rejected") {
    if (!pendingSuggestions.length) return;
    commit(annotations.map((item) => (
      item.source === "ai" && item.review_status === "needs_review" ? { ...item, review_status } : item
    )));
  }

  const history = annotationHistory.get(image?.path);
  const visibleAnnotations = useMemo(() => {
    if (!gesture || gesture.kind === "draw" || gesture.kind === "pan") return activeAnnotations;
    const updated = gesture.kind === "move"
      ? moveBox(gesture.box, gesture.start, gesture.current, preview?.width ?? image?.width ?? 1, preview?.height ?? image?.height ?? 1)
      : resizeBox(gesture.box, gesture.handle, gesture.current, preview?.width ?? image?.width ?? 1, preview?.height ?? image?.height ?? 1);
    return activeAnnotations.map((annotation) => annotation.id === updated.id ? updated : annotation);
  }, [activeAnnotations, gesture, image?.height, image?.width, preview?.height, preview?.width]);
  const draft = gesture?.kind === "draw" ? {
    x_min: Math.min(gesture.start.x, gesture.current.x),
    y_min: Math.min(gesture.start.y, gesture.current.y),
    x_max: Math.max(gesture.start.x, gesture.current.x),
    y_max: Math.max(gesture.start.y, gesture.current.y),
    class_id: gesture.classId,
  } : null;

  const classControls = (
    <>
      {classDraft === null ? (
        <button type="button" className="subtle-button label-class-action" disabled={inferenceBusy || modelImportBusy || applyingClasses}
          onClick={() => { setClassError(null); setClassDraft(projectHasLabels ? "" : classes.join("\n")); }}>
          {projectHasLabels ? "Thêm lớp" : classes.length ? "Chỉnh sửa lớp" : "Khai báo lớp"}
        </button>
      ) : (
        <form className="label-class-editor" onSubmit={(event) => { event.preventDefault(); void saveClasses(); }}>
          <label className="label-ai-model">
            {projectHasLabels ? "Lớp mới, mỗi dòng một lớp" : "Mỗi dòng một lớp"}
            <textarea rows={4} value={classDraft} onChange={(event) => setClassDraft(event.target.value)} disabled={applyingClasses} />
          </label>
          <div className="label-edit-tools">
            <button type="submit" className="subtle-button" disabled={inferenceBusy || modelImportBusy || applyingClasses}>Lưu danh sách</button>
            <button type="button" className="subtle-button" disabled={applyingClasses} onClick={() => setClassDraft(null)}>Hủy</button>
          </div>
          {classError && <small className="label-ai-error" role="alert">{classError}</small>}
        </form>
      )}
    </>
  );

  const modelPanelProps = {
    availableModels,
    usableModels,
    selectedModelId,
    selectedEntry,
    selectedModel,
    classes,
    projectHasLabels,
    confidencePercent,
    confidenceValid,
    modelsLoading,
    modelImportBusy,
    applyingClasses,
    modelError,
    inferenceBusy,
    inferenceCancelling,
    inferenceProgress,
    inferenceMessage,
    inferenceError,
    resuggestLabeled,
    batchCount,
    imageHasSuggestionState,
    canEdit,
    onSelectModelId: setSelectedModelId,
    onConfidenceChange: setConfidencePercent,
    onImportModel: () => { void importModelCheckpoint(); },
    onDeleteModel: () => { void deleteSelectedModel(); },
    onAdoptModelClasses: (model: RegisteredModel) => { void adoptModelClasses(model); },
    onRefreshModels: () => { void refreshModels(); },
    onStartInference: () => { void startInference(); },
    onStartBatchInference: () => { void startBatchInference(); },
    onCancelInference: () => { void cancelInference(); },
    onResuggestLabeledChange: setResuggestLabeled,
  };

  if (!image) {
    return (
      <section className="label-workspace" aria-label="Không gian gán nhãn">
        <div className="panel label-empty-workspace with-model-panel">
          <FileImage size={28} aria-hidden="true" />
          <h1>Chưa có ảnh để gán nhãn</h1>
          <div className="label-empty-actions">
            {onImportImages && <button type="button" className="label-empty-primary" onClick={onImportImages}>Nhập thư mục ảnh</button>}
            {onGoExtract && <button type="button" className="subtle-button" onClick={onGoExtract}>Trích từ video</button>}
          </div>
        </div>
        <aside className="panel label-inspector-panel">
          <div className="settings-header"><h2>Model</h2><span>{availableModels.length} model</span></div>
          <div className="label-inspector-scroll">
            <section className="label-tool-section" aria-label="Danh sách lớp của dự án">
              <h3>Lớp{classes.length ? ` · ${classes.length}` : ""}</h3>
              {classControls}
            </section>
            <ModelPanel {...modelPanelProps} hasImage={false} />
          </div>
        </aside>
      </section>
    );
  }

  return (
    <section
      className="label-workspace"
      aria-label="Không gian gán nhãn"
      style={{ "--label-list-width": `${listWidth}px` } as CSSProperties}
    >
      <ImageList
        images={images}
        visibleImages={visibleImages}
        reviewedCount={reviewedCount}
        imagePosition={imagePosition}
        activePath={image.path}
        classes={classes}
        imageFilter={imageFilter}
        onImageFilterChange={setImageFilter}
        searchQuery={searchQuery}
        onSearchQueryChange={setSearchQuery}
        listWidth={listWidth}
        inferenceBusy={inferenceBusy}
        onSelectImage={selectImage}
        canBulkReview={Boolean(reviewImages)}
        bulkReviewing={bulkReviewing}
        bulkReviewMessage={bulkReviewMessage}
        onBulkReview={() => { void reviewVisibleImages(); }}
      />

      <div
        className="split-handle split-handle-vertical label-list-splitter"
        role="separator"
        aria-orientation="vertical"
        aria-label="Điều chỉnh chiều rộng danh sách ảnh"
        aria-valuemin={MIN_LIST_WIDTH}
        aria-valuemax={MAX_LIST_WIDTH}
        aria-valuenow={Math.round(listWidth)}
        tabIndex={0}
        title="Kéo hoặc dùng phím mũi tên để chỉnh độ rộng danh sách ảnh"
        onPointerDown={(event) => {
          event.preventDefault();
          listResizeDrag.current = { startX: event.clientX, initialWidth: listWidth };
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          const drag = listResizeDrag.current;
          if (!drag) return;
          setListWidth(clamp(drag.initialWidth + event.clientX - drag.startX, MIN_LIST_WIDTH, MAX_LIST_WIDTH));
        }}
        onPointerUp={() => { listResizeDrag.current = null; }}
        onPointerCancel={() => { listResizeDrag.current = null; }}
        onKeyDown={(event) => {
          if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
          event.preventDefault();
          const step = event.shiftKey ? 32 : 12;
          setListWidth((current) => clamp(current + (event.key === "ArrowRight" ? step : -step), MIN_LIST_WIDTH, MAX_LIST_WIDTH));
        }}
      />

      <LabelCanvas
        image={image}
        visibleIndex={visibleIndex}
        visibleCount={visibleImages.length}
        canStepVisible={canStepVisible}
        onStepImage={stepImage}
        canDeleteImage={Boolean(deleteImage)}
        inferenceBusy={inferenceBusy}
        onDeleteImage={() => { void deleteCurrentImage(); }}
        canEdit={canEdit}
        onMarkReviewed={markReviewed}
        onReviewAllSuggestions={reviewAllSuggestions}
        zoom={zoom}
        zoomLocked={zoomLocked}
        onToggleZoomLock={() => setZoomLocked((current) => !current)}
        showBoxLabels={showBoxLabels}
        onToggleBoxLabels={() => setShowBoxLabels((current) => !current)}
        showCrosshair={showCrosshair}
        onToggleCrosshair={() => setShowCrosshair((current) => !current)}
        showShortcuts={showShortcuts}
        onToggleShortcuts={() => setShowShortcuts((current) => !current)}
        pan={pan}
        onZoomAt={(nextZoom) => zoomAt(nextZoom)}
        onFitView={fitView}
        stageRef={stageRef}
        spaceHeld={spaceHeld}
        tool={tool}
        gesture={gesture}
        previewLoading={previewLoading}
        previewError={previewError}
        preview={preview}
        fitSize={fitSize}
        sizeMismatch={sizeMismatch}
        classes={classes}
        visibleAnnotations={visibleAnnotations}
        selectedAnnotationId={selectedAnnotationId}
        handleSize={handleSize}
        strokeWidth={strokeWidth}
        draft={draft}
        activeAnnotationCount={activeAnnotations.length}
        pendingSuggestionCount={pendingSuggestions.length}
        pendingNegativeCount={pendingNegativeCandidates.length}
        saveState={saveState}
        onRefreshPreview={refreshPreview}
        onRetrySave={retrySave}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={() => { cancelScheduledMove(); setCurrentGesture(null); }}
      />

      <aside className="panel label-inspector-panel">
        <div className="settings-header"><h2>Công cụ gán nhãn</h2><span>{activeAnnotations.length} box</span></div>
        <div className="label-inspector-scroll">
          <ModelPanel {...modelPanelProps} hasImage />

          <section className="label-tool-section" aria-label="Chọn class để vẽ box">
            <h3>Lớp cần vẽ</h3>
            {classControls}
            <div className="label-class-tools">
              {classes.map((name, classId) => <button
                key={`${classId}-${name}`}
                type="button"
                className={`label-class-tool${tool.kind === "draw" && tool.classId === classId ? " active" : ""}`}
                aria-pressed={tool.kind === "draw" && tool.classId === classId}
                disabled={!canEdit}
                onClick={() => { setSelectedAnnotationId(null); setLastDrawClassId(classId); setTool({ kind: "draw", classId }); }}
              >
                <span className="label-class-swatch" style={{ backgroundColor: classColor(classId) }} />
                <span><strong>{classNameFor(classes, classId)}</strong>{shortcutLabel(classId) && <small>Phím {shortcutLabel(classId)}</small>}</span>
              </button>)}
            </div>
          </section>

          <section className="label-tool-section">
            <h3>Chọn và sửa</h3>
            <div className="label-edit-tools">
              <button type="button" className={`subtle-button${tool.kind === "select" ? " active" : ""}`} aria-pressed={tool.kind === "select"} onClick={() => setTool({ kind: "select" })}><MousePointer2 size={13} /> Chọn / sửa</button>
              <button type="button" className={`subtle-button${tool.kind === "pan" ? " active" : ""}`} aria-pressed={tool.kind === "pan"} onClick={() => setTool({ kind: "pan" })}><Hand size={13} /> Di chuyển ảnh</button>
              <button type="button" className="subtle-button danger" disabled={!selectedAnnotation || !canEdit} onClick={deleteSelected}><Trash2 size={13} /> Xóa box</button>
            </div>
            <div className="label-history-tools">
              <button type="button" className="subtle-button" disabled={!history?.past.length || !canEdit} onClick={undo}><Undo2 size={13} /> Hoàn tác</button>
              <button type="button" className="subtle-button" disabled={!history?.future.length || !canEdit} onClick={redo}><Redo2 size={13} /> Làm lại</button>
            </div>
          </section>

          <section className="label-tool-section">
            <div className="label-review-heading"><h3>Danh sách box</h3></div>
            <div className="label-box-list" role="list" aria-label="Box trên ảnh">
              {activeAnnotations.map((annotation, index) => (
                <div className={`label-box-row${annotation.id === selectedAnnotationId ? " selected" : ""}`} role="listitem" key={annotation.id}>
                  <button type="button" className="label-box-select" aria-pressed={annotation.id === selectedAnnotationId} onClick={() => { setSelectedAnnotationId(annotation.id); setTool({ kind: "select" }); }}>
                    <span className="label-class-swatch" style={{ backgroundColor: classColor(annotation.class_id) }} />
                    <span><strong>{index + 1}. {classNameFor(classes, annotation.class_id)}</strong><small>{Math.round(annotation.x_max - annotation.x_min)} × {Math.round(annotation.y_max - annotation.y_min)} px</small></span>
                  </button>
                  <select aria-label={`Đổi class cho box ${index + 1}`} value={annotation.class_id} disabled={!canEdit} onChange={(event) => changeClass(annotation, Number(event.target.value))}>
                    {classes.map((name, classId) => <option key={`${classId}-${name}`} value={classId}>{classNameFor(classes, classId)}</option>)}
                  </select>
                  <button type="button" className="label-icon-button danger" aria-label={`Xóa box ${index + 1}`} title="Xóa box" disabled={!canEdit} onClick={() => {
                    if (annotation.id === selectedAnnotationId) setSelectedAnnotationId(null);
                    commit(annotation.source === "ai"
                      ? annotations.map((item) => item.id === annotation.id ? { ...item, review_status: "rejected" } : item)
                      : annotations.filter((item) => item.id !== annotation.id));
                  }}><Trash2 size={13} /></button>
                  {annotation.source === "ai" && <div className="label-box-ai-meta">
                    <span className={`label-ai-badge${annotation.review_status === "needs_review" ? " pending" : " accepted"}`}>
                      AI · {annotation.review_status === "needs_review" ? "Cần duyệt" : "Đã duyệt"} · {annotation.confidence == null ? "—" : `${Math.round(annotation.confidence * 100)}%`}
                    </span>
                    {annotation.review_status === "needs_review" && <div className="label-ai-review-actions">
                      <button type="button" className="label-ai-accept" disabled={!canEdit} onClick={() => reviewSuggestion(annotation, "reviewed")}><Check size={11} /> Duyệt</button>
                      <button type="button" className="label-ai-reject" disabled={!canEdit} onClick={() => reviewSuggestion(annotation, "rejected")}><Ban size={11} /> Loại</button>
                    </div>}
                  </div>}
                </div>
              ))}
              {activeAnnotations.length === 0 && <p className="label-box-empty">Chưa có box</p>}
            </div>
          </section>

          {pendingNegativeCandidates.length > 0 && <section className="label-tool-section" aria-label="Review candidate âm tính">
            <h3>Ảnh trống?</h3>
            {pendingNegativeCandidates.map((candidate) => {
              const stale = preview?.image_fingerprint !== candidate.image_fingerprint;
              const canConfirmNegative = canEdit && !stale && activeAnnotations.length === 0 && pendingNegativeCandidates.length === 1;
              return <div className="label-negative-candidate" key={candidate.id}>
                <small>Model không thấy box nào</small>
                {stale && <small className="label-negative-stale">Ảnh đã đổi, chạy lại gợi ý</small>}
                {pendingNegativeCandidates.length > 1 && <small className="label-negative-stale">Xử lý các gợi ý khác trước</small>}
                {activeAnnotations.length > 0 && <small className="label-negative-stale">Ảnh đang có box</small>}
                <div className="label-ai-review-actions">
                  <button type="button" className="label-ai-accept" disabled={!canConfirmNegative || reviewingCandidateId !== null} onClick={() => void reviewCandidate(candidate, "confirmed_negative")}>
                    <Check size={11} /> Xác nhận ảnh trống
                  </button>
                  <button type="button" className="label-ai-reject" disabled={!canEdit || reviewingCandidateId !== null} onClick={() => void reviewCandidate(candidate, "rejected")}>
                    <Ban size={11} /> Bỏ qua
                  </button>
                </div>
              </div>;
            })}
          </section>}

          {selectedAnnotation && <p className="label-coordinate-help">Box #{activeAnnotations.findIndex((item) => item.id === selectedAnnotation.id) + 1}: x {Math.round(selectedAnnotation.x_min)}, y {Math.round(selectedAnnotation.y_min)} → {Math.round(selectedAnnotation.x_max)}, {Math.round(selectedAnnotation.y_max)} px</p>}
        </div>
      </aside>
    </section>
  );
}
