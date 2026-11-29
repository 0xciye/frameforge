import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Copy,
  Database,
  Download,
  FileImage,
  FileJson,
  FileVideo2,
  FolderOpen,
  FolderPlus,
  ImagePlus,
  Layers,
  LoaderCircle,
  Pause,
  Play,
  Plus,
  Save as SaveIcon,
  Scissors,
  Settings2,
  Sparkles,
  X,
} from "lucide-react";
import "./App.css";
import DatasetManager from "./DatasetManager";
import { copyPathToClipboard, openDirectory } from "./engine";
import { useExtraction } from "./hooks/useExtraction";
import { usePanelLayout } from "./hooks/usePanelLayout";
import { useProject } from "./hooks/useProject";
import { useSession } from "./hooks/useSession";
import { ImageCleanup } from "./ImageCleanup";
import type { ImageFilter } from "./labeling/filters";
import ManualLabeling from "./ManualLabeling";
import { shortenMiddlePath } from "./paths";
import ProjectGallery, { type GalleryImage } from "./ProjectGallery";
import { SHARPNESS_MAX, SHARPNESS_MIN, SHARPNESS_STEP } from "./sharpness";
import {
  UHD_HEIGHT,
  UHD_WIDTH,
  formatBytes,
  formatTime,
  projectNameFromPath,
  type EngineStatus,
  type ExtractionOptions,
  type MediaSource,
  type WorkspaceTab,
} from "./workspaceTypes";

function App() {
  const [engineStatus, setEngineStatus] = useState<EngineStatus>("checking");
  const [error, setError] = useState<string | null>(null);
  const [dropActive, setDropActive] = useState(false);
  const [copiedOutputDir, setCopiedOutputDir] = useState(false);
  const [recentMenuOpen, setRecentMenuOpen] = useState(false);
  const recentMenuRef = useRef<HTMLDivElement | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("extract");
  const [mountedTabs, setMountedTabs] = useState<{ label: boolean; clean: boolean }>({ label: false, clean: false });
  const [labelFilterRequest, setLabelFilterRequest] = useState<{ filter: ImageFilter; token: number } | null>(null);
  const [labelImageRequest, setLabelImageRequest] = useState<{ path: string; token: number } | null>(null);
  const [labelBusy, setLabelBusy] = useState(false);
  const [cleanupBusy, setCleanupBusy] = useState(false);

  const backgroundTaskRef = useRef(false);
  const cancelExtractionRef = useRef<() => Promise<void>>(async () => undefined);
  const onProjectReplacedRef = useRef<(sources: MediaSource[]) => void>(() => undefined);

  const resetMountedTabs = useCallback((tab: WorkspaceTab) => {
    setMountedTabs({ label: tab === "label", clean: tab === "clean" });
  }, []);

  const { panelLayout, sourcePanelRef, settingsPanelRef, galleryPanelRef, splitterProps } = usePanelLayout();

  const {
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
  } = useProject({
    activeTab,
    backgroundTaskRef,
    cancelExtractionRef,
    setError,
    resetMountedTabs,
    onProjectReplaced: (sources) => onProjectReplacedRef.current(sources),
  });

  const extraction = useExtraction({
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
  });

  cancelExtractionRef.current = extraction.cancelExtraction;
  onProjectReplacedRef.current = (sources) => {
    extraction.setSelectedPaths(sources.map((source) => source.path));
    extraction.setSelectedPath(sources[0]?.path ?? null);
    extraction.setGalleryThumbnails({});
    extraction.setFrameIndex(0);
  };
  backgroundTaskRef.current = extraction.extracting || labelBusy || cleanupBusy;

  useSession({
    setEngineStatus,
    project,
    setProject,
    projectPath,
    setProjectPath,
    dirty,
    setDirty,
    options,
    setOptions,
    selectedPaths: extraction.selectedPaths,
    setSelectedPaths: extraction.setSelectedPaths,
    selectedPath: extraction.selectedPath,
    setSelectedPath: extraction.setSelectedPath,
    frameIndex: extraction.frameIndex,
    setFrameIndex: extraction.setFrameIndex,
    outputDirectory: extraction.outputDirectory,
    setOutputDirectory: extraction.setOutputDirectory,
    activeTab,
    setActiveTab,
    setRecentProjects,
    setGalleryThumbnails: extraction.setGalleryThumbnails,
    annotationSaveFailed,
    backgroundTaskRef,
    serializeProjectWrite,
    openProjectPath,
    setError,
  });

  const importMediaRef = useRef(extraction.importMedia);
  importMediaRef.current = extraction.importMedia;

  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | undefined;
    if (!isTauri()) return () => { active = false; };
    void getCurrentWebview().onDragDropEvent((event) => {
      if (event.payload.type === "enter") setDropActive(true);
      if (event.payload.type === "leave") setDropActive(false);
      if (event.payload.type === "drop") {
        setDropActive(false);
        void importMediaRef.current(event.payload.paths);
      }
    }).then((dispose) => {
      if (active) unlisten = dispose;
      else dispose();
    }).catch(() => undefined);
    return () => { active = false; unlisten?.(); };
  }, []);

  async function openLabelWorkspace() {
    setError(null);
    if (project.images.length > 0 && (!projectPath || dirty)) {
      if (!(await saveProject())) return;
    }
    setMountedTabs((current) => current.label ? current : { ...current, label: true });
    setActiveTab("label");
  }

  async function openLabelWithFilter(filter: ImageFilter) {
    setLabelFilterRequest((current) => ({ filter, token: (current?.token ?? 0) + 1 }));
    await openLabelWorkspace();
  }

  async function openLabelWithImage(imagePath: string) {
    setLabelImageRequest((current) => ({ path: imagePath, token: (current?.token ?? 0) + 1 }));
    await openLabelWorkspace();
  }

  async function openCleanupWorkspace() {
    setError(null);
    if (project.images.length > 0 && (!projectPath || dirty)) {
      if (!(await saveProject())) return;
    }
    setMountedTabs((current) => current.clean ? current : { ...current, clean: true });
    setActiveTab("clean");
  }

  async function openDatasetWorkspace() {
    setError(null);
    if (project.images.length > 0 && (!projectPath || dirty)) {
      if (!(await saveProject())) return;
    }
    setActiveTab("dataset");
  }

  function selectGalleryImage(image: GalleryImage) {
    if (image.source_path && project.sources.some((source) => source.path === image.source_path)) {
      extraction.setSelectedPath(image.source_path);
      extraction.setFrameIndex(image.frame_index ?? 0);
    } else {
      void openLabelWithImage(image.path);
    }
  }

  const reviewedImageCount = useMemo(() => project.images.filter((image) => image.status === "reviewed").length, [project.images]);
  const todoImageCount = project.images.length - reviewedImageCount;

  const appShortcutRef = useRef({
    saveProject: () => { void saveProject(); },
    openProject: () => { void openProject(); },
    createProject: () => { void createProject(); },
  });
  appShortcutRef.current = {
    saveProject: () => { void saveProject(); },
    openProject: () => { void openProject(); },
    createProject: () => { void createProject(); },
  };

  useEffect(() => {
    const onGlobalKeyDown = (event: globalThis.KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey) return;
      const target = (event.target instanceof Element ? event.target : document.body) as HTMLElement;
      if (target.closest("input, textarea, select, [contenteditable='true'], [role='dialog']")) return;
      const key = event.key.toLowerCase();
      if (key === "s") {
        event.preventDefault();
        appShortcutRef.current.saveProject();
      } else if (key === "o") {
        event.preventDefault();
        appShortcutRef.current.openProject();
      } else if (key === "n") {
        event.preventDefault();
        appShortcutRef.current.createProject();
      }
    };
    window.addEventListener("keydown", onGlobalKeyDown);
    return () => window.removeEventListener("keydown", onGlobalKeyDown);
  }, []);

  useEffect(() => {
    if (!recentMenuOpen) return;
    const onPointerDown = (event: globalThis.PointerEvent) => {
      if (!recentMenuRef.current?.contains(event.target as Node)) setRecentMenuOpen(false);
    };
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") setRecentMenuOpen(false);
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [recentMenuOpen]);

  const {
    selectedPaths,
    selectedPath,
    selectedSource,
    selectedSources,
    frameIndex,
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
    galleryThumbnails,
    progress,
    extracting,
    extractionPercent,
    chooseMedia,
    removeSource,
    chooseOutputDirectory,
    startExtraction,
    cancelExtraction,
    toggleSource,
    toggleAllSources,
    setRangeFromCurrentFrame,
    loadGalleryThumbnails,
  } = extraction;

  return (
    <main className={`app-shell${dropActive ? " drop-active" : ""}`}>
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true"><span /><span /><span /></div>
          <span className="brand-name">FrameForge</span>
          <span className="brand-version">{__APP_VERSION__}</span>
        </div>
        <div className="project-name-block">
          <span className="project-name">{project.name}{dirty ? <i aria-label="Chưa lưu"> •</i> : null}</span>
          <span className="project-location">{projectPath ?? "Dự án cục bộ · chưa lưu"}</span>
        </div>
        <div className="toolbar-actions">
          <button className="tool-button" type="button" onClick={() => void createProject()} title="Tạo dự án mới">
            <Plus size={15} /><span>Mới</span>
          </button>
          <div className="open-project-group" ref={recentMenuRef}>
            <button className="tool-button" type="button" onClick={() => void openProject()} title="Mở dự án (Ctrl+O)">
              <FolderOpen size={15} /><span>Mở</span>
            </button>
            {recentProjects.length > 0 && (
              <button
                className="tool-button tool-button-chevron"
                type="button"
                aria-label="Dự án gần đây"
                aria-expanded={recentMenuOpen}
                title="Dự án gần đây"
                onClick={() => setRecentMenuOpen((current) => !current)}
              >
                <ChevronDown size={13} />
              </button>
            )}
            {recentMenuOpen && recentProjects.length > 0 && (
              <div className="recent-projects-menu" role="menu" aria-label="Dự án gần đây">
                {recentProjects.map((path) => (
                  <button
                    key={path}
                    type="button"
                    role="menuitem"
                    className={`recent-project-item${path === projectPath ? " current" : ""}`}
                    title={path}
                    onClick={() => { void openRecentProject(path, () => setRecentMenuOpen(false)); }}
                  >
                    <strong>{projectNameFromPath(path)}</strong>
                    <small>{shortenMiddlePath(path, 44)}</small>
                  </button>
                ))}
              </div>
            )}
          </div>
          <button className="tool-button" type="button" onClick={() => void saveProject()} title="Lưu dự án">
            <SaveIcon size={15} /><span>Lưu</span>
          </button>
          <span className="toolbar-divider" />
          <button className="tool-button" type="button" onClick={() => void importImages()} disabled={engineStatus !== "ready" || importingLabels} title="Nhập thư mục ảnh">
            {importingLabels ? <LoaderCircle size={15} className="spin" /> : <FileJson size={15} />}<span>Nhập ảnh</span>
          </button>
          <button className="tool-button" type="button" onClick={() => void openLabelWorkspace()} title="Auto label">
            <Sparkles size={15} /><span>Auto label</span>
          </button>
          <button className="tool-button" type="button" onClick={() => void openDatasetWorkspace()} disabled={engineStatus !== "ready"} title="Xuất dataset YOLO">
            <Download size={15} /><span>Xuất YOLO</span>
          </button>
        </div>
        <div className={`engine-badge engine-${engineStatus}`} title={engineStatus === "error" ? "Không kết nối được engine" : "Trạng thái engine"}>
          <span className="engine-dot" />
          <span>{engineStatus === "ready" ? "Engine sẵn sàng" : engineStatus === "checking" ? "Đang kết nối" : "Engine lỗi"}</span>
        </div>
      </header>

      <nav className="workflow-tabs" aria-label="Các giai đoạn">
        <button className={activeTab === "extract" ? "workflow-tab active" : "workflow-tab"} onClick={() => setActiveTab("extract")} type="button">
          <b className="step-index" aria-hidden="true">1</b><Scissors size={15} /><span>Trích xuất</span>
        </button>
        <span className="step-separator" aria-hidden="true" />
        <button className={activeTab === "clean" ? "workflow-tab active" : "workflow-tab"} type="button" onClick={() => void openCleanupWorkspace()}>
          <b className="step-index" aria-hidden="true">2</b><Layers size={15} /><span>Lọc ảnh</span>
          {project.images.length > 0 && <small className="step-count">{project.images.length.toLocaleString("vi-VN")}</small>}
        </button>
        <span className="step-separator" aria-hidden="true" />
        <button className={activeTab === "label" ? "workflow-tab active" : "workflow-tab"} type="button" onClick={() => void openLabelWorkspace()}>
          <b className="step-index" aria-hidden="true">3</b><Settings2 size={15} /><span>Gán nhãn</span>
          {project.images.length > 0 && <small className="step-count">{todoImageCount > 0 ? `còn ${todoImageCount.toLocaleString("vi-VN")}` : project.images.length.toLocaleString("vi-VN")}</small>}
        </button>
        <span className="step-separator" aria-hidden="true" />
        <button className={activeTab === "dataset" ? "workflow-tab active" : "workflow-tab"} type="button" onClick={() => void openDatasetWorkspace()}>
          <b className="step-index" aria-hidden="true">4</b><Database size={15} /><span>Dataset</span>
          {reviewedImageCount > 0 && <small className="step-count">{reviewedImageCount.toLocaleString("vi-VN")}</small>}
        </button>
        <div className="tab-spacer" />
      </nav>

      {error ? (
        <div className="error-banner" role="alert">
          <AlertCircle size={15} /><span>{error}</span>
          <button type="button" className="icon-button" onClick={() => setError(null)} aria-label="Đóng thông báo"><X size={14} /></button>
        </div>
      ) : null}

      {mountedTabs.label && (
        <div className="tab-pane" hidden={activeTab !== "label"}>
          <ManualLabeling
            key={projectPath ?? "unsaved"}
            projectKey={projectPath}
            active={activeTab === "label"}
            filterRequest={labelFilterRequest}
            imageRequest={labelImageRequest}
            onImportImages={() => { void importImages(); }}
            onGoExtract={() => setActiveTab("extract")}
            onBusyChange={setLabelBusy}
            deleteImage={deleteLabelImage}
            reviewImages={reviewLabelImages}
            images={project.images}
            classNames={project.class_names}
            loadPreview={loadLabelPreview}
            saveImage={saveLabelImage}
            saveSuggestions={saveLabelSuggestions}
            reviewNegativeCandidate={reviewLabelNegativeCandidate}
            runBatchInference={runProjectInference}
            applyProjectClasses={applyProjectClasses}
          />
        </div>
      )}
      {mountedTabs.clean && (
        <div className="tab-pane" hidden={activeTab !== "clean"}>
          <ImageCleanup
            key={projectPath ?? "unsaved"}
            projectPath={projectPath}
            imageCount={project.images.length}
            active={activeTab === "clean"}
            onBusyChange={setCleanupBusy}
            onSaveProject={() => { void saveProject(); }}
            loadThumbnails={loadGalleryThumbnails}
            onRemoved={removeImagesFromState}
          />
        </div>
      )}
      {activeTab === "dataset" && (
        <DatasetManager
          key={projectPath ?? "unsaved"}
          projectPath={projectPath}
          imageCount={project.images.length}
          classNames={project.class_names}
          onOpenLabelFilter={(filter) => { void openLabelWithFilter(filter); }}
          onSaveProject={() => { void saveProject(); }}
          onImportImages={() => { void importImages(); }}
          onGoExtract={() => setActiveTab("extract")}
        />
      )}
      <div className="tab-pane" hidden={activeTab !== "extract"}>
        <section
          className={`workspace-layout ${dropActive ? "drop-active" : ""}`}
          aria-label="Không gian trích xuất frame"
          style={{ "--source-width": `${panelLayout.sourceWidth}px`, "--settings-width": `${panelLayout.settingsWidth}px`, "--gallery-height": `${panelLayout.galleryHeight}px` } as CSSProperties}
        >
          <aside className="source-panel panel" ref={sourcePanelRef}>
            <div className="panel-heading source-heading">
              <div>
                <h1>Nguồn media</h1>
                <span>{project.sources.length} tệp · {selectedSources.length} đã chọn</span>
              </div>
              <button className="icon-button" type="button" onClick={() => void chooseMedia(false)} aria-label="Thêm media" title="Thêm video hoặc ảnh">
                <Plus size={16} />
              </button>
            </div>
            <div className="source-actions">
              <button type="button" className="subtle-button" onClick={() => void chooseMedia(false)}><ImagePlus size={14} /> Thêm tệp</button>
              <button type="button" className="subtle-button" onClick={() => void chooseMedia(true)}><FolderPlus size={14} /> Thư mục</button>
              {project.sources.length > 0 && (
                <button type="button" className="subtle-button source-select-all" onClick={toggleAllSources} title={selectedSources.length === project.sources.length ? "Bỏ chọn tất cả" : "Chọn tất cả"}>
                  {selectedSources.length === project.sources.length ? "Bỏ hết" : "Tất cả"}
                </button>
              )}
            </div>
            <div className="source-list" role="list" aria-label="Danh sách nguồn">
              {project.sources.map((source) => {
                const selected = source.path === selectedPath;
                const checked = selectedPaths.includes(source.path);
                const Icon = source.kind === "video" ? FileVideo2 : FileImage;
                return (
                  <div className={`source-row ${selected ? "selected" : ""}`} key={source.path} role="listitem">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleSource(source.path)}
                      aria-label={`Chọn ${source.name} để trích xuất`}
                    />
                    <button type="button" className="source-select" onClick={() => { extraction.setSelectedPath(source.path); extraction.setFrameIndex(0); setPlaying(false); }}>
                      <Icon size={16} />
                      <span className="source-details">
                        <strong title={source.name}>{source.name}</strong>
                        <small>
                          {source.width} × {source.height}
                          {` · ${source.kind === "video" ? formatTime(source.duration_seconds) : "Ảnh"} · ${formatBytes(source.size_bytes)}`}
                        </small>
                      </span>
                    </button>
                    <button type="button" className="source-remove icon-button" onClick={() => removeSource(source.path)} aria-label={`Gỡ ${source.name}`} title="Gỡ khỏi dự án"><X size={13} /></button>
                  </div>
                );
              })}
              {project.sources.length === 0 ? (
                <div className="source-empty">
                  <FolderOpen size={22} />
                  <p>Thêm video hoặc ảnh để bắt đầu.</p>
                </div>
              ) : null}
            </div>
          </aside>

          <div className="split-handle split-handle-vertical split-source" {...splitterProps("source", "Điều chỉnh chiều rộng danh sách nguồn")} />

          <section className="preview-panel panel" aria-label="Preview nguồn media">
            <div className="preview-header">
              <div className="preview-title">
                <span className="live-indicator" />
                <strong>{selectedSource?.name ?? "Preview"}</strong>
              </div>
              <div className="preview-tools">
                <span className="preview-resolution">
                  {preview
                    ? preview.source_width && preview.source_height
                      && (preview.source_width !== preview.width || preview.source_height !== preview.height)
                      ? `${preview.source_width} × ${preview.source_height} → ${preview.width} × ${preview.height}`
                      : `${preview.width} × ${preview.height}`
                    : selectedSource ? `${selectedSource.width} × ${selectedSource.height}` : "Chưa có nguồn"}
                </span>
              </div>
            </div>
            <div className="preview-stage" ref={previewStageRef}>
              {preview && previewFrameBox ? (
                <div className="preview-frame" style={{ width: previewFrameBox.width, height: previewFrameBox.height }}>
                  <img
                    className="preview-image"
                    src={preview.data_url}
                    alt={`Frame ${frameIndex + 1} từ ${selectedSource?.name ?? "nguồn"}`}
                  />
                  {options.crop_mode === "center" && cropRect && <div
                    className={`crop-overlay${cropFitsPreview ? "" : " invalid"}`}
                    style={{
                      left: `${cropRect.x / preview.width * 100}%`,
                      top: `${cropRect.y / preview.height * 100}%`,
                      width: `${cropRect.width / preview.width * 100}%`,
                      height: `${cropRect.height / preview.height * 100}%`,
                    }}
                    aria-hidden="true"
                  ><span>Vùng crop · {options.output_width} × {options.output_height} px</span></div>}
                  {options.crop_mode === "grid" && gridTiles.length > 0 && (
                    <svg className="grid-overlay" viewBox={`0 0 ${preview.width} ${preview.height}`} preserveAspectRatio="none" aria-hidden="true">
                      {gridTiles.map((tile, index) => (
                        <rect
                          key={`${tile.x}-${tile.y}-${index}`}
                          x={tile.x}
                          y={tile.y}
                          width={tile.width}
                          height={tile.height}
                        />
                      ))}
                    </svg>
                  )}
                </div>
              ) : previewError ? (
                <div className="preview-empty preview-error"><AlertCircle size={26} /><p>Không tải được frame</p><small>{previewError}</small></div>
              ) : (
                <div className="preview-empty">
                  {selectedSource ? <LoaderCircle className="spin" size={25} /> : <FilmGlyph />}
                  <p>{selectedSource ? "Đang đọc frame…" : "Thêm video hoặc ảnh"}</p>
                  {!selectedSource && <button type="button" className="primary-button" onClick={() => void chooseMedia(false)}><Plus size={15} /> Thêm media</button>}
                </div>
              )}
            </div>
            <div className="player-controls">
              <div className="transport-controls">
                <button type="button" className="icon-button" disabled={!selectedSource || selectedSource.kind === "image"} onClick={() => updateFrame(0)} aria-label="Frame đầu" title="Frame đầu"><ChevronsLeft size={16} /></button>
                <button type="button" className="icon-button" disabled={!selectedSource || selectedSource.kind === "image"} onClick={() => updateFrame(frameIndex - 1)} aria-label="Frame trước" title="Frame trước"><ChevronLeft size={16} /></button>
                <button type="button" className="play-button" disabled={!selectedSource || selectedSource.kind === "image"} onClick={() => setPlaying((current) => !current)} aria-label={playing ? "Tạm dừng" : "Phát"} title={playing ? "Tạm dừng" : "Phát"}>
                  {playing ? <Pause size={15} fill="currentColor" /> : <Play size={15} fill="currentColor" />}
                </button>
                <button type="button" className="icon-button" disabled={!selectedSource || selectedSource.kind === "image" || (sourceFrameCount != null && frameIndex >= sourceFrameCount - 1)} onClick={() => updateFrame(frameIndex + 1)} aria-label="Frame tiếp" title="Frame tiếp"><ChevronRight size={16} /></button>
                <button type="button" className="icon-button" disabled={!selectedSource || selectedSource.kind === "image" || sourceFrameCount == null} onClick={() => updateFrame(lastFrame)} aria-label="Frame cuối" title="Frame cuối"><ChevronsRight size={16} /></button>
              </div>
              <input
                className="timeline-slider"
                type="range"
                min={0}
                max={sourceFrameCount ? Math.max(1, sourceFrameCount - 1) : 1000}
                value={sourceFrameCount ? Math.min(frameIndex, Math.max(1, sourceFrameCount - 1)) : Math.min(frameIndex, 1000)}
                onChange={(event) => updateFrame(Number(event.target.value))}
                disabled={!selectedSource || selectedSource.kind === "image" || sourceFrameCount === 1}
                aria-label="Vị trí frame trong video"
              />
              <span className="frame-counter">{selectedSource?.kind === "image" ? "Ảnh tĩnh" : `Frame ${String(frameIndex + 1).padStart(6, "0")}${sourceFrameCount ? ` / ${String(sourceFrameCount).padStart(6, "0")}` : ""}`}</span>
              <span className="time-counter">{formatTime(currentTime)}{duration != null ? ` / ${formatTime(duration)}` : ""}</span>
              {selectedSource?.kind === "video" && (
                <div className="timeline-mark-actions">
                  <button type="button" className="timeline-mark-button" onClick={() => setRangeFromCurrentFrame("start")} title="Đặt Từ giây bằng vị trí hiện tại">Từ đây</button>
                  <button type="button" className="timeline-mark-button" onClick={() => setRangeFromCurrentFrame("end")} title="Đặt Đến giây bằng vị trí hiện tại">Đến đây</button>
                </div>
              )}
            </div>
          </section>

          <div className="split-handle split-handle-vertical split-settings" {...splitterProps("settings", "Điều chỉnh chiều rộng cài đặt")} />

          <aside className="settings-panel panel" aria-label="Cài đặt trích xuất" ref={settingsPanelRef}>
            <div className="settings-header"><h2>Cài đặt trích xuất</h2><Settings2 size={16} /></div>
            <div className="settings-scroll">
              <section className="settings-section">
                <div className="section-title-row"><h3>Lấy frame</h3></div>
                <div className="form-row compact-row">
                  <label htmlFor="sample-interval">Mỗi</label>
                  <input id="sample-interval" type="number" min="1" step="1" value={options.interval} onChange={(event) => updateOptions({ interval: Number(event.target.value) })} />
                  <select aria-label="Đơn vị lấy mẫu" value={options.interval_unit} onChange={(event) => updateOptions({ interval_unit: event.target.value as ExtractionOptions["interval_unit"] })}>
                    <option value="frames">frame</option><option value="seconds">giây</option>
                  </select>
                </div>
                <div className="form-grid two-col time-range-row">
                  <label className="field-label">Từ giây<input type="number" min="0" step="0.1" value={options.start_seconds} onChange={(event) => updateOptions({ start_seconds: Number(event.target.value) })} /></label>
                  <label className="field-label">Đến giây<input type="number" min="0" step="0.1" placeholder="Cuối video" value={options.end_seconds ?? ""} onChange={(event) => updateOptions({ end_seconds: event.target.value ? Number(event.target.value) : null })} /></label>
                </div>
                <label className="field-label max-frames-field">Tối đa frame<input type="number" min="0" step="1" placeholder="Không giới hạn" value={options.max_frames || ""} onChange={(event) => updateOptions({ max_frames: event.target.value ? Number(event.target.value) : 0 })} /></label>
              </section>

              <section className="settings-section">
                <div className="section-title-row"><h3>Lọc ảnh</h3></div>
                <SettingToggle label="Gộp ảnh gần giống" checked={options.filter_duplicates} onChange={(checked) => updateOptions({ filter_duplicates: checked })} />
                {options.filter_duplicates && <ThresholdControl label="Độ khác biệt" value={options.similarity_threshold} min={1} max={30} suffix="%" onChange={(value) => updateOptions({ similarity_threshold: value })} />}
                <SettingToggle label="Bỏ ảnh mờ" checked={options.filter_blurry} onChange={(checked) => updateOptions({ filter_blurry: checked })} />
                {options.filter_blurry && <ThresholdControl label="Độ nét" value={options.blur_threshold} min={SHARPNESS_MIN} max={SHARPNESS_MAX} step={SHARPNESS_STEP} suffix="" onChange={(value) => updateOptions({ blur_threshold: value })} />}
              </section>

              <section className="settings-section">
                <div className="section-title-row"><h3>Chế độ crop</h3></div>
                <label className={`radio-option ${options.crop_mode === "center" ? "checked" : ""}`}>
                  <input type="radio" name="crop-mode" value="center" checked={options.crop_mode === "center"} onChange={() => updateOptions({ crop_mode: "center" })} />
                  <span><strong>Cắt giữa</strong></span>
                </label>
                <label className={`radio-option ${options.crop_mode === "letterbox" ? "checked" : ""}`}>
                  <input type="radio" name="crop-mode" value="letterbox" checked={options.crop_mode === "letterbox"} onChange={() => updateOptions({ crop_mode: "letterbox" })} />
                  <span><strong>Cả khung</strong></span>
                </label>
                <label className={`radio-option ${options.crop_mode === "grid" ? "checked" : ""}`}>
                  <input type="radio" name="crop-mode" value="grid" checked={options.crop_mode === "grid"} onChange={() => updateOptions({ crop_mode: "grid" })} />
                  <span><strong>Lưới</strong></span>
                </label>
                {options.crop_mode === "grid" && <div className="form-grid two-col overlap-controls">
                  <label className="field-label">Chồng ngang<input type="number" min="0" max="0.9" step="0.05" value={options.overlap_x} onChange={(event) => updateOptions({ overlap_x: Number(event.target.value) })} /></label>
                  <label className="field-label">Chồng dọc<input type="number" min="0" max="0.9" step="0.05" value={options.overlap_y} onChange={(event) => updateOptions({ overlap_y: Number(event.target.value) })} /></label>
                </div>}
              </section>

              <section className="settings-section">
                <div className="section-title-row"><h3>Kích thước</h3><span className="section-caption">px</span></div>
                <div className="preset-row" role="group" aria-label="Preset kích thước crop vuông">
                  {[192, 256, 320, 416, 512, 640].map((size) => <button key={size} type="button" className={options.output_width === size && options.output_height === size ? "size-preset active" : "size-preset"} aria-pressed={options.output_width === size && options.output_height === size} onClick={() => updateOptions({ output_width: size, output_height: size })}>{size}</button>)}
                </div>
                <div className="form-grid two-col dimension-row">
                  <label className="field-label">Rộng<input type="number" min={minimumOutputSize} max={UHD_WIDTH} step="1" value={options.output_width} onChange={(event) => updateOptions({ output_width: Number(event.target.value) })} /></label>
                  <label className="field-label">Cao<input type="number" min={minimumOutputSize} max={UHD_HEIGHT} step="1" value={options.output_height} onChange={(event) => updateOptions({ output_height: Number(event.target.value) })} /></label>
                </div>
                {preview && preview.width <= UHD_WIDTH && preview.height <= UHD_HEIGHT
                  && preview.width >= minimumOutputSize && preview.height >= minimumOutputSize && (
                    <button type="button" className="subtle-button" onClick={() => updateOptions({ output_width: preview.width, output_height: preview.height })}>
                      Bằng nguồn · {preview.width} × {preview.height}
                    </button>
                  )}
                <div className="form-grid two-col output-options">
                  <label className="field-label">Định dạng<select value={options.image_format} onChange={(event) => updateOptions({ image_format: event.target.value as ExtractionOptions["image_format"] })}><option value="png">PNG</option><option value="jpg">JPG</option></select></label>
                  {options.crop_mode !== "center" && <label className="field-label">Viền<input type="color" value={options.padding_color} onChange={(event) => updateOptions({ padding_color: event.target.value })} /></label>}
                </div>
                {options.crop_mode === "center" && !cropSizeValid
                  ? <p className="crop-validation" role="alert">Tối đa 3840 × 2160 px</p>
                  : options.crop_mode === "center" && preview && !cropFitsPreview
                    ? <p className="crop-validation" role="alert">Lớn hơn khung nguồn {preview.width} × {preview.height}</p>
                    : null}
                {options.image_format === "jpg" && <label className="quality-row">JPEG quality <input type="range" min="50" max="100" value={options.jpeg_quality} onChange={(event) => updateOptions({ jpeg_quality: Number(event.target.value) })} /><strong>{options.jpeg_quality}</strong></label>}
              </section>

              <section className="settings-section output-section">
                <div className="section-title-row"><h3>Lưu vào</h3></div>
                {(() => {
                  const defaultProjectFrames = projectPath
                    ? `${projectPath.slice(0, projectPath.lastIndexOf(projectPath.includes("\\") ? "\\" : "/"))}${projectPath.includes("\\") ? "\\" : "/"}${projectNameFromPath(projectPath)}_frames`
                    : "";
                  const effectiveDir = outputDirectory || defaultProjectFrames;
                  return (
                    <>
                      <button className="output-path-button" type="button" onClick={() => void chooseOutputDirectory()}>
                        <FolderOpen size={14} /><span title={effectiveDir || "Chọn thư mục lưu frame"}>{outputDirectory || (projectPath ? `${projectNameFromPath(projectPath)}_frames` : "Chọn thư mục")}</span><ChevronDown size={14} />
                      </button>
                      {effectiveDir && (
                        <div className="output-dir-actions">
                          <button type="button" className="subtle-button" onClick={() => { void openDirectory(effectiveDir).catch((reason) => setError(String(reason))); }}>
                            <FolderOpen size={12} /> Mở thư mục
                          </button>
                          <button type="button" className="subtle-button" onClick={() => {
                            void copyPathToClipboard(effectiveDir).then((ok) => {
                              if (!ok) return;
                              setCopiedOutputDir(true);
                              window.setTimeout(() => setCopiedOutputDir(false), 1800);
                            });
                          }}>
                            {copiedOutputDir ? <><Check size={12} /> Đã sao chép</> : <><Copy size={12} /> Sao chép</>}
                          </button>
                        </div>
                      )}
                    </>
                  );
                })()}
                <label className="field-label collision-field">Tệp đã tồn tại<select value={options.existing_file_behavior} onChange={(event) => updateOptions({ existing_file_behavior: event.target.value as ExtractionOptions["existing_file_behavior"] })}>
                  <option value="skip">Giữ tệp cũ</option><option value="rename">Đổi tên</option><option value="overwrite">Ghi đè</option>
                </select></label>
              </section>
            </div>
            <div className="extract-actions">
              {extracting ? (
                <button type="button" className="extract-button cancel" onClick={() => void cancelExtraction()}><X size={16} /> Dừng trích xuất</button>
              ) : (
                <button type="button" className="extract-button" onClick={() => void startExtraction()} disabled={!canStartExtraction}>
                  <Scissors size={16} /> Trích xuất frame <span>{selectedSources.length || "—"}</span>
                </button>
              )}
              {extracting && <div className="extract-progress"><div className="progress-track"><span style={{ width: `${extractionPercent}%` }} /></div><small>{extractionPercent}% · {progress?.source_name || "Đang chuẩn bị"} · {progress?.exported_images ?? 0} ảnh</small></div>}
            </div>
          </aside>

          <div className="split-handle split-handle-horizontal" {...splitterProps("gallery", "Điều chỉnh chiều cao gallery")} />

          <section className="gallery-panel panel" aria-label="Frame vừa trích" ref={galleryPanelRef}>
            <div className="gallery-heading">
              <div><h2>Ảnh trong dự án</h2><span>{project.images.length} ảnh</span></div>
              <div className="gallery-summary">
                {progress && <span><Check size={13} /> {progress.exported_images} ảnh xuất</span>}
                {progress && progress.duplicate_crops > 0 && <span>{progress.duplicate_crops} crop gần giống đã gộp</span>}
                {progress && progress.blurry_crops > 0 && <span>{progress.blurry_crops} crop mờ</span>}
                {progress && <span>{progress.elapsed_seconds}s</span>}
              </div>
            </div>
            <ProjectGallery
              images={project.images}
              seedThumbnails={galleryThumbnails}
              loadThumbnails={loadGalleryThumbnails}
              onSelect={selectGalleryImage}
              onOpenLabel={(image) => { void openLabelWithImage(image.path); }}
            />
          </section>
        </section>
      </div>

      <footer className="statusbar">
        <div className="status-left">
          <span className={`status-light ${engineStatus}`} />
          <span>{extracting ? "Đang trích xuất" : engineStatus === "ready" ? "Sẵn sàng" : engineStatus === "checking" ? "Đang kết nối engine" : "Engine không khả dụng"}</span>
          {selectedSource && <><span className="status-separator">/</span><span>{selectedSource.kind === "video" ? `${selectedSource.fps?.toFixed(2) ?? "—"} FPS` : "Ảnh"}</span></>}
          {dirty ? <><span className="status-separator">/</span><span>Chưa lưu</span></> : savedNotice ? <><span className="status-separator">/</span><span className="status-saved"><Check size={12} /> Đã lưu</span></> : null}
        </div>
        <div className="status-right">
          <span>{outputDirectory || (projectPath ? `${projectNameFromPath(projectPath)}_frames cạnh dự án` : "Đầu ra chưa chọn")}</span>
          <span className="status-separator">/</span>
          <span>FrameForge · {activeTab === "label" ? "Gán nhãn" : activeTab === "dataset" ? "Dataset" : activeTab === "clean" ? "Lọc ảnh" : "Trích xuất"}</span>
        </div>
      </footer>

      {dropActive && <div className="drop-overlay" aria-live="polite"><FolderPlus size={25} /><strong>Thả video, ảnh hoặc dự án .ffproj</strong></div>}
    </main>
  );
}

function SettingToggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (value: boolean) => void }) {
  return (
    <label className="setting-toggle">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span className="toggle-track"><span /></span>
      <span>{label}</span>
    </label>
  );
}

function ThresholdControl({ label, value, min, max, step = 1, suffix, onChange }: { label: string; value: number; min: number; max: number; step?: number; suffix: string; onChange: (value: number) => void }) {
  return (
    <label className="threshold-control">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
      <strong>{value}{suffix ? ` ${suffix}` : ""}</strong>
    </label>
  );
}

function FilmGlyph() {
  return <FileVideo2 size={27} strokeWidth={1.35} />;
}

export default App;
