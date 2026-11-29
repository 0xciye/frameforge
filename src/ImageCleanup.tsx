import { useEffect, useMemo, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { confirm } from "@tauri-apps/plugin-dialog";
import { AlertCircle, ArrowLeft, ArrowRight, CheckCircle2, Layers, LoaderCircle, Lock, RotateCcw, ScanSearch, Square, Trash2, Waves, X, ZoomIn } from "lucide-react";
import "./ImageCleanup.css";
import { cancelEngineRequest, engineRequest, makeRequestId } from "./engine";
import { DEFAULT_SHARPNESS_THRESHOLD, SHARPNESS_MAX, SHARPNESS_MIN, SHARPNESS_STEP } from "./sharpness";

type GroupMember = { path: string; sharpness: number; difference: number; protected: boolean; keep: boolean };
type CleanupResult = {
  scanned_images: number;
  unreadable_images: string[];
  groups: { members: GroupMember[] }[];
  duplicate_removable_count: number;
  blurry: { path: string; sharpness: number }[];
  blurry_count: number;
};
type CleanupProgress = { processed: number; total: number; groups: number; blurry: number };
type CleanupSettings = { filterDuplicates: boolean; similarity: number; filterBlurry: boolean; blur: number };
type LightboxItem = { path: string; detail: string; protected: boolean };
type LightboxState = { title: string; items: LightboxItem[]; index: number };

const SETTINGS_KEY = "frameforge.cleanup-settings.v1";
const DEFAULT_SETTINGS: CleanupSettings = { filterDuplicates: true, similarity: 5, filterBlurry: true, blur: DEFAULT_SHARPNESS_THRESHOLD };
const GROUP_PAGE = 30;
const BLURRY_PAGE = 120;
const THUMBNAIL_BATCH = 64;
const DELETE_BATCH = 10000;

function readSettings(): CleanupSettings {
  try {
    const stored = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? "null") as Partial<CleanupSettings> | null;
    return { ...DEFAULT_SETTINGS, ...(stored ?? {}) };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

function fileName(path: string) {
  return path.split(/[\\/]/).pop() ?? path;
}

function proposedRemovals(scanned: CleanupResult): Set<string> {
  return new Set([
    ...scanned.groups.flatMap((group) => group.members.filter((member) => !member.keep).map((member) => member.path)),
    ...scanned.blurry.map((item) => item.path),
  ]);
}

export function ImageCleanup({
  projectPath,
  imageCount,
  active = true,
  onBusyChange,
  onSaveProject,
  loadThumbnails,
  onRemoved,
}: {
  projectPath: string | null;
  imageCount: number;
  active?: boolean;
  onBusyChange?: (busy: boolean) => void;
  onSaveProject?: () => void;
  loadThumbnails: (paths: string[]) => Promise<Record<string, string | null>>;
  onRemoved: (paths: string[]) => void;
}) {
  const [settings, setSettings] = useState(readSettings);
  const [result, setResult] = useState<CleanupResult | null>(null);
  const [progress, setProgress] = useState<CleanupProgress | null>(null);
  const [scanning, setScanning] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  // Paths the user wants gone; starts as the engine's proposal and changes with each click.
  const [marked, setMarked] = useState<Set<string>>(new Set());
  const [groupLimit, setGroupLimit] = useState(GROUP_PAGE);
  const [blurryLimit, setBlurryLimit] = useState(BLURRY_PAGE);
  const [thumbnails, setThumbnails] = useState<Record<string, string | null>>({});
  const [lightbox, setLightbox] = useState<LightboxState | null>(null);
  const [lightboxPreview, setLightboxPreview] = useState<{ path: string; data_url: string; width: number; height: number } | null>(null);
  const [lightboxLoading, setLightboxLoading] = useState(false);
  const [lightboxError, setLightboxError] = useState<string | null>(null);
  const activeId = useRef<string | null>(null);
  const requested = useRef(new Set<string>());
  const lightboxSeq = useRef(0);

  useEffect(() => {
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch { /* per-machine convenience only */ }
  }, [settings]);

  useEffect(() => {
    if (!isTauri()) return;
    let dispose: (() => void) | undefined;
    let mounted = true;
    void listen<{ id: string; progress: CleanupProgress }>("engine-progress", (event) => {
      if (event.payload.id === activeId.current) setProgress(event.payload.progress);
    }).then((unlisten) => { if (mounted) dispose = unlisten; else unlisten(); });
    return () => { mounted = false; dispose?.(); };
  }, []);

  const visiblePaths = useMemo(() => {
    if (!result) return [];
    return [
      ...result.groups.slice(0, groupLimit).flatMap((group) => group.members.map((member) => member.path)),
      ...result.blurry.slice(0, blurryLimit).map((item) => item.path),
    ];
  }, [result, groupLimit, blurryLimit]);

  useEffect(() => {
    onBusyChange?.(scanning || deleting);
    return () => { onBusyChange?.(false); };
  }, [scanning, deleting, onBusyChange]);

  useEffect(() => () => {
    const id = activeId.current;
    if (id) {
      activeId.current = null;
      void cancelEngineRequest(id).catch(() => undefined);
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    const missing = visiblePaths.filter((path) => !requested.current.has(path));
    if (!missing.length) return;
    missing.forEach((path) => requested.current.add(path));
    let cancelled = false;
    let loaded = 0;
    void (async () => {
      for (; loaded < missing.length && !cancelled; loaded += THUMBNAIL_BATCH) {
        const slice = missing.slice(loaded, loaded + THUMBNAIL_BATCH);
        try {
          const batch = await loadThumbnails(slice);
          if (cancelled) break;
          setThumbnails((current) => ({ ...current, ...batch }));
        } catch {
          setThumbnails((current) => ({ ...current, ...Object.fromEntries(slice.map((path) => [path, null])) }));
        }
      }
    })();
    return () => {
      cancelled = true;
      missing.slice(loaded).forEach((path) => requested.current.delete(path));
    };
  }, [active, visiblePaths, loadThumbnails]);

  const currentLightboxItem = lightbox ? lightbox.items[lightbox.index] ?? null : null;

  useEffect(() => {
    if (!active || !currentLightboxItem) return;
    const seq = ++lightboxSeq.current;
    const path = currentLightboxItem.path;
    setLightboxLoading(true);
    setLightboxError(null);
    setLightboxPreview(null);
    void engineRequest<{ data_url: string; width: number; height: number }>("preview_frame", { path, frame_index: 0, lossless: true })
      .then((value) => {
        if (lightboxSeq.current === seq) setLightboxPreview({ path, ...value });
      })
      .catch((reason) => {
        if (lightboxSeq.current === seq) setLightboxError(String(reason));
      })
      .finally(() => {
        if (lightboxSeq.current === seq) setLightboxLoading(false);
      });
  }, [active, currentLightboxItem?.path]);

  useEffect(() => {
    if (!active || !lightbox) return;
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setLightbox(null);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        setLightbox((current) => current && current.index > 0 ? { ...current, index: current.index - 1 } : current);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        setLightbox((current) => current && current.index < current.items.length - 1 ? { ...current, index: current.index + 1 } : current);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [active, lightbox]);

  async function scan() {
    if (!projectPath) return;
    const id = makeRequestId("cleanup");
    activeId.current = id;
    setScanning(true);
    setError(null);
    setNotice(null);
    setProgress(null);
    setLightbox(null);
    try {
      const scanned = await engineRequest<CleanupResult>(
        "find_similar_images",
        {
          path: projectPath,
          filter_duplicates: settings.filterDuplicates,
          similarity_threshold: settings.similarity,
          filter_blurry: settings.filterBlurry,
          blur_threshold: settings.blur,
        },
        id,
      );
      setResult(scanned);
      setMarked(proposedRemovals(scanned));
      setGroupLimit(GROUP_PAGE);
      setBlurryLimit(BLURRY_PAGE);
      if (!scanned.groups.length && !scanned.blurry.length) setNotice(`Đã quét ${scanned.scanned_images} ảnh: không có ảnh gần giống hoặc ảnh mờ cần bỏ.`);
    } catch (reason) {
      const message = String(reason);
      setError(message.includes("Đã hủy tác vụ") ? "Đã dừng quét." : message);
    } finally {
      activeId.current = null;
      setScanning(false);
    }
  }

  async function stopScan() {
    if (activeId.current) await cancelEngineRequest(activeId.current).catch(() => undefined);
  }

  function toggle(member: { path: string; protected?: boolean }) {
    if (member.protected) return;
    setMarked((current) => {
      const next = new Set(current);
      if (next.has(member.path)) next.delete(member.path);
      else next.add(member.path);
      return next;
    });
  }

  function keepGroup(members: GroupMember[]) {
    setMarked((current) => {
      const next = new Set(current);
      for (const member of members) next.delete(member.path);
      return next;
    });
  }

  function setAllBlurry(remove: boolean) {
    if (!result) return;
    setMarked((current) => {
      const next = new Set(current);
      for (const item of result.blurry) {
        if (remove) next.add(item.path);
        else next.delete(item.path);
      }
      return next;
    });
  }

  function restoreProposal() {
    if (!result) return;
    setMarked(proposedRemovals(result));
  }

  async function removeMarked() {
    if (!projectPath || !marked.size) return;
    const paths = [...marked];
    const approved = await confirm(
      `Chuyển ${paths.length} ảnh vào Thùng rác?`,
      { title: "Bỏ ảnh trùng/mờ", kind: "warning", okLabel: `Bỏ ${paths.length} ảnh`, cancelLabel: "Hủy" },
    );
    if (!approved) return;
    setDeleting(true);
    setError(null);
    setLightbox(null);
    const removed: string[] = [];
    try {
      for (let start = 0; start < paths.length; start += DELETE_BATCH) {
        const batch = paths.slice(start, start + DELETE_BATCH);
        await engineRequest("delete_images", { path: projectPath, image_paths: batch }, makeRequestId("cleanup"));
        removed.push(...batch);
      }
    } catch (reason) {
      setError(String(reason));
    } finally {
      if (removed.length) {
        onRemoved(removed);
        const gone = new Set(removed);
        setMarked(new Set());
        setResult((current) => current && {
          ...current,
          groups: current.groups
            .map((group) => ({ members: group.members.filter((member) => !gone.has(member.path)) }))
            .filter((group) => group.members.length > 1),
          blurry: current.blurry.filter((item) => !gone.has(item.path)),
        });
        setNotice(`Đã chuyển ${removed.length} ảnh vào Thùng rác.`);
      }
      setDeleting(false);
    }
  }

  const markedDuplicates = result?.groups.reduce((sum, group) => sum + group.members.filter((member) => marked.has(member.path)).length, 0) ?? 0;
  const markedBlurry = result?.blurry.filter((item) => marked.has(item.path)).length ?? 0;
  const hasCandidates = Boolean(result && (result.groups.length > 0 || result.blurry.length > 0));
  const percent = progress?.total ? Math.round((progress.processed / progress.total) * 100) : 0;

  if (!projectPath) {
    return (
      <section className="cleanup-workspace cleanup-workspace-empty">
        <div className="cleanup-empty">
          <ScanSearch size={26} />
          <h1>Lưu dự án để lọc ảnh</h1>
          {onSaveProject && (
            <button type="button" className="cleanup-primary" onClick={onSaveProject}>
              Lưu dự án
            </button>
          )}
        </div>
      </section>
    );
  }

  return (
    <section className="cleanup-workspace" aria-label="Lọc ảnh trùng và ảnh mờ">
      <aside className="cleanup-settings panel">
        <header className="cleanup-section-heading">
          <h1>Lọc ảnh</h1>
          <span>{imageCount.toLocaleString("vi-VN")} ảnh trong dự án</span>
        </header>

        <fieldset className="cleanup-filter" disabled={scanning}>
          <label className="cleanup-toggle">
            <input type="checkbox" checked={settings.filterDuplicates} onChange={(event) => setSettings({ ...settings, filterDuplicates: event.target.checked })} />
            <Layers size={15} />
            <span>Gộp ảnh gần giống</span>
          </label>
          <label className="cleanup-slider">
            <span>Độ khác biệt <strong>{settings.similarity}%</strong></span>
            <input type="range" min={1} max={30} step={0.5} value={settings.similarity} disabled={!settings.filterDuplicates} onChange={(event) => setSettings({ ...settings, similarity: Number(event.target.value) })} />
          </label>
        </fieldset>

        <fieldset className="cleanup-filter" disabled={scanning}>
          <label className="cleanup-toggle">
            <input type="checkbox" checked={settings.filterBlurry} onChange={(event) => setSettings({ ...settings, filterBlurry: event.target.checked })} />
            <Waves size={15} />
            <span>Bỏ ảnh mờ</span>
          </label>
          <label className="cleanup-slider">
            <span>Độ nét <strong>{settings.blur}</strong></span>
            <input type="range" min={SHARPNESS_MIN} max={SHARPNESS_MAX} step={SHARPNESS_STEP} value={settings.blur} disabled={!settings.filterBlurry} onChange={(event) => setSettings({ ...settings, blur: Number(event.target.value) })} />
          </label>
        </fieldset>

        <p className="cleanup-safety"><Lock size={13} /> Ảnh có nhãn luôn được giữ</p>

        <div className="cleanup-run">
          {scanning ? (
            <>
              <div className="cleanup-progress" role="progressbar" aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100}>
                <span style={{ width: `${percent}%` }} />
              </div>
              <small>{progress ? `${progress.processed.toLocaleString("vi-VN")}/${progress.total.toLocaleString("vi-VN")} ảnh · ${progress.groups} nhóm · ${progress.blurry} ảnh mờ` : "Đang đọc dự án…"}</small>
              <button type="button" className="cleanup-secondary" onClick={() => void stopScan()}><Square size={13} /> Dừng quét</button>
            </>
          ) : (
            <button type="button" className="cleanup-primary" onClick={() => void scan()} disabled={!imageCount || (!settings.filterDuplicates && !settings.filterBlurry)}>
              <ScanSearch size={15} /> Quét {imageCount.toLocaleString("vi-VN")} ảnh
            </button>
          )}
        </div>
      </aside>

      <div className="cleanup-results">
        {error && <div className="cleanup-message error" role="alert"><AlertCircle size={15} /> {error}</div>}
        {notice && <div className="cleanup-message"><CheckCircle2 size={15} /> {notice}</div>}

        {!result && !scanning && (
          <div className="cleanup-empty">
            <ScanSearch size={26} />
            <h1>Bấm Quét để tìm ảnh trùng và ảnh mờ</h1>
          </div>
        )}

        {result && (
          <>
            <div className="cleanup-summary">
              <div><strong>{result.scanned_images.toLocaleString("vi-VN")}</strong><span>ảnh đã quét</span></div>
              <div><strong>{result.groups.length.toLocaleString("vi-VN")}</strong><span>nhóm gần giống</span></div>
              <div><strong>{markedDuplicates.toLocaleString("vi-VN")}</strong><span>ảnh trùng sẽ bỏ</span></div>
              <div><strong>{markedBlurry.toLocaleString("vi-VN")}</strong><span>ảnh mờ sẽ bỏ</span></div>
              {result.unreadable_images.length > 0 && <div className="warn"><strong>{result.unreadable_images.length}</strong><span>ảnh không đọc được</span></div>}
            </div>

            {result.groups.length > 0 && (
              <section className="cleanup-section">
                <header className="cleanup-section-heading">
                  <h2>Nhóm ảnh gần giống</h2>
                  <span>Bấm để đổi Giữ/Bỏ · đúp chuột để xem lớn</span>
                </header>
                {result.groups.slice(0, groupLimit).map((group, index) => {
                  const groupItems: LightboxItem[] = group.members.map((member) => ({
                    path: member.path,
                    detail: `Nét ${member.sharpness}${member.difference ? ` · Δ ${member.difference}%` : ""}`,
                    protected: member.protected,
                  }));
                  const groupMarked = group.members.some((member) => marked.has(member.path));
                  return (
                    <div className="cleanup-group" key={group.members[0].path}>
                      <div className="cleanup-group-label">
                        <strong>Nhóm {index + 1}</strong>
                        <span>{group.members.length} ảnh · giữ {group.members.filter((member) => !marked.has(member.path)).length}</span>
                        {groupMarked && (
                          <button type="button" className="cleanup-inline-button" onClick={() => keepGroup(group.members)}>
                            Giữ cả nhóm
                          </button>
                        )}
                      </div>
                      <div className="cleanup-strip">
                        {group.members.map((member, memberIndex) => (
                          <Thumb
                            key={member.path}
                            path={member.path}
                            src={thumbnails[member.path]}
                            removed={marked.has(member.path)}
                            locked={member.protected}
                            detail={groupItems[memberIndex].detail}
                            onToggle={() => toggle(member)}
                            onZoom={() => setLightbox({ title: `Nhóm ${index + 1}`, items: groupItems, index: memberIndex })}
                          />
                        ))}
                      </div>
                    </div>
                  );
                })}
                {result.groups.length > groupLimit && (
                  <button type="button" className="cleanup-secondary cleanup-more" onClick={() => setGroupLimit((limit) => limit + GROUP_PAGE)}>
                    Hiện thêm {Math.min(GROUP_PAGE, result.groups.length - groupLimit)} nhóm (còn {result.groups.length - groupLimit})
                  </button>
                )}
              </section>
            )}

            {result.blurry.length > 0 && (
              <section className="cleanup-section">
                <header className="cleanup-section-row">
                  <div className="cleanup-section-heading">
                    <h2>Ảnh mờ</h2>
                    <span>Bấm để đổi Giữ/Bỏ · đúp chuột để xem lớn</span>
                  </div>
                  <div className="cleanup-section-actions">
                    <button type="button" className="cleanup-inline-button" onClick={() => setAllBlurry(true)}>Bỏ tất cả ảnh mờ</button>
                    <button type="button" className="cleanup-inline-button" onClick={() => setAllBlurry(false)}>Giữ tất cả ảnh mờ</button>
                  </div>
                </header>
                <div className="cleanup-grid">
                  {result.blurry.slice(0, blurryLimit).map((item, itemIndex) => {
                    const blurryItems: LightboxItem[] = result.blurry.map((entry) => ({
                      path: entry.path,
                      detail: `Nét ${entry.sharpness}`,
                      protected: false,
                    }));
                    return (
                      <Thumb
                        key={item.path}
                        path={item.path}
                        src={thumbnails[item.path]}
                        removed={marked.has(item.path)}
                        locked={false}
                        detail={`Nét ${item.sharpness}`}
                        onToggle={() => toggle(item)}
                        onZoom={() => setLightbox({ title: "Ảnh mờ", items: blurryItems, index: itemIndex })}
                      />
                    );
                  })}
                </div>
                {result.blurry.length > blurryLimit && (
                  <button type="button" className="cleanup-secondary cleanup-more" onClick={() => setBlurryLimit((limit) => limit + BLURRY_PAGE)}>
                    Hiện thêm ảnh mờ (còn {result.blurry.length - blurryLimit})
                  </button>
                )}
              </section>
            )}
          </>
        )}

        {hasCandidates && (
          <div className="cleanup-actionbar">
            <span>{marked.size.toLocaleString("vi-VN")} ảnh được chọn để bỏ</span>
            <button type="button" className="cleanup-secondary" onClick={restoreProposal} disabled={deleting || scanning}>
              <RotateCcw size={13} /> Khôi phục đề xuất
            </button>
            <button type="button" className="cleanup-secondary" onClick={() => setMarked(new Set())} disabled={deleting || marked.size === 0}>
              Giữ tất cả
            </button>
            <button type="button" className="cleanup-danger" onClick={() => void removeMarked()} disabled={deleting || scanning || marked.size === 0}>
              {deleting ? <LoaderCircle size={14} className="spin" /> : <Trash2 size={14} />} Chuyển {marked.size.toLocaleString("vi-VN")} ảnh vào Thùng rác
            </button>
          </div>
        )}
      </div>

      {lightbox && currentLightboxItem && (
        <div className="cleanup-lightbox-backdrop" onClick={() => setLightbox(null)}>
          <div className="cleanup-lightbox" role="dialog" aria-label={fileName(currentLightboxItem.path)} onClick={(event) => event.stopPropagation()}>
            <header className="cleanup-lightbox-header">
              <div>
                <strong>{lightbox.title} · {lightbox.index + 1}/{lightbox.items.length}</strong>
                <span title={currentLightboxItem.path}>{fileName(currentLightboxItem.path)} · {currentLightboxItem.detail}</span>
              </div>
              <button type="button" className="cleanup-inline-button" aria-label="Đóng" onClick={() => setLightbox(null)}><X size={14} /></button>
            </header>
            <div className="cleanup-lightbox-stage">
              {lightboxLoading && <LoaderCircle size={22} className="spin" />}
              {!lightboxLoading && lightboxError && <span className="cleanup-lightbox-error">{lightboxError}</span>}
              {!lightboxLoading && !lightboxError && lightboxPreview && lightboxPreview.path === currentLightboxItem.path && (
                <img src={lightboxPreview.data_url} alt={fileName(currentLightboxItem.path)} />
              )}
            </div>
            <footer className="cleanup-lightbox-footer">
              <div className="cleanup-lightbox-nav">
                <button
                  type="button"
                  className="cleanup-secondary"
                  disabled={lightbox.index <= 0}
                  onClick={() => setLightbox((current) => current && current.index > 0 ? { ...current, index: current.index - 1 } : current)}
                >
                  <ArrowLeft size={14} /> Trước
                </button>
                <button
                  type="button"
                  className="cleanup-secondary"
                  disabled={lightbox.index >= lightbox.items.length - 1}
                  onClick={() => setLightbox((current) => current && current.index < current.items.length - 1 ? { ...current, index: current.index + 1 } : current)}
                >
                  Sau <ArrowRight size={14} />
                </button>
              </div>
              {currentLightboxItem.protected ? (
                <span className="cleanup-safety"><Lock size={13} /> Ảnh có nhãn</span>
              ) : (
                <button
                  type="button"
                  className={marked.has(currentLightboxItem.path) ? "cleanup-primary" : "cleanup-danger"}
                  onClick={() => toggle(currentLightboxItem)}
                >
                  {marked.has(currentLightboxItem.path) ? "Đổi thành Giữ" : "Đánh dấu Bỏ"}
                </button>
              )}
            </footer>
          </div>
        </div>
      )}
    </section>
  );
}

function Thumb({ path, src, removed, locked, detail, onToggle, onZoom }: {
  path: string;
  src: string | null | undefined;
  removed: boolean;
  locked: boolean;
  detail: string;
  onToggle: () => void;
  onZoom: () => void;
}) {
  const state = locked ? "Có nhãn — luôn giữ" : removed ? "Bỏ" : "Giữ";
  return (
    <div className={`cleanup-thumb ${removed ? "removed" : "kept"} ${locked ? "locked" : ""}`}>
      <button
        type="button"
        className="cleanup-thumb-body"
        onClick={onToggle}
        onDoubleClick={(event) => { event.preventDefault(); onZoom(); }}
        aria-pressed={!removed}
        title={`${fileName(path)} — ${state}`}
      >
        <span className="cleanup-thumb-image">
          {src ? <img src={src} alt="" /> : src === null ? <span className="cleanup-thumb-missing">Không đọc được</span> : <LoaderCircle size={14} className="spin" />}
          <em>{locked ? <><Lock size={10} /> Có nhãn</> : removed ? "Bỏ" : "Giữ"}</em>
        </span>
        <span className="cleanup-thumb-name">{fileName(path)}</span>
        <span className="cleanup-thumb-detail">{detail}</span>
      </button>
      <button type="button" className="cleanup-thumb-zoom" aria-label={`Xem lớn ${fileName(path)}`} title="Xem lớn" onClick={onZoom}>
        <ZoomIn size={12} />
      </button>
    </div>
  );
}
