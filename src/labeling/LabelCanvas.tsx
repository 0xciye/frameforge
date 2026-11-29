import { useState, type CSSProperties, type PointerEvent, type RefObject } from "react";
import { ArrowLeft, ArrowRight, Ban, Check, CheckCircle2, CircleHelp, Crosshair, Eye, EyeOff, FileImage, LoaderCircle, Lock, Maximize2, Trash2, Unlock, X, ZoomIn, ZoomOut } from "lucide-react";
import { clamp, type Point, type ResizeHandle } from "./geometry";
import { classColor, classNameFor, imageName, MAX_ZOOM, MIN_ZOOM, ZOOM_STEP, type Annotation, type Gesture, type LabelImage, type LabelPreview, type SaveState, type Tool } from "./types";

type DraftBox = { x_min: number; y_min: number; x_max: number; y_max: number; class_id: number };

type Props = {
  image: LabelImage;
  visibleIndex: number;
  visibleCount: number;
  canStepVisible: boolean;
  onStepImage: (direction: 1 | -1) => void;
  canDeleteImage: boolean;
  inferenceBusy: boolean;
  onDeleteImage: () => void;
  canEdit: boolean;
  onMarkReviewed: () => void;
  onReviewAllSuggestions: (status: "reviewed" | "rejected") => void;
  zoom: number;
  zoomLocked: boolean;
  onToggleZoomLock: () => void;
  showBoxLabels: boolean;
  onToggleBoxLabels: () => void;
  showCrosshair: boolean;
  onToggleCrosshair: () => void;
  showShortcuts: boolean;
  onToggleShortcuts: () => void;
  pan: Point;
  onZoomAt: (nextZoom: number) => void;
  onFitView: () => void;
  stageRef: RefObject<HTMLDivElement | null>;
  spaceHeld: boolean;
  tool: Tool;
  gesture: Gesture | null;
  previewLoading: boolean;
  previewError: string | null;
  preview: LabelPreview | null;
  fitSize: { width: number; height: number; scale: number } | null;
  sizeMismatch: boolean;
  classes: string[];
  visibleAnnotations: Annotation[];
  selectedAnnotationId: string | null;
  handleSize: number;
  strokeWidth: number;
  draft: DraftBox | null;
  activeAnnotationCount: number;
  pendingSuggestionCount: number;
  pendingNegativeCount: number;
  saveState: SaveState;
  onRefreshPreview: () => void;
  onRetrySave: () => void;
  onPointerDown: (event: PointerEvent<SVGSVGElement>) => void;
  onPointerMove: (event: PointerEvent<SVGSVGElement>) => void;
  onPointerUp: (event: PointerEvent<SVGSVGElement>) => void;
  onPointerCancel: () => void;
};

const SHORTCUT_ROWS: readonly [string, string][] = [
  ["A / D", "Ảnh trước / sau"],
  ["N", "Ảnh chưa xong kế tiếp"],
  ["Enter", "Duyệt ảnh và sang kế tiếp"],
  ["E", "Xác nhận ảnh trống"],
  ["V", "Chọn / sửa"],
  ["W", "Vẽ lớp gần nhất"],
  ["1–9 / chữ đầu", "Chọn hoặc đổi lớp"],
  ["H", "Ẩn / hiện nhãn box"],
  ["Mũi tên / Shift", "Dịch box 1 / 10 px"],
  ["Alt + Mũi tên", "Chỉnh cỡ box"],
  ["Delete / Backspace", "Xóa box đang chọn"],
  ["Shift + Delete", "Xóa ảnh vào Thùng rác"],
  ["Ctrl + Z / Y", "Hoàn tác / Làm lại"],
  ["+ / - / 0", "Phóng to / Thu nhỏ / Vừa khung"],
  ["Space / Chuột phải", "Kéo ảnh"],
  ["Ctrl + S / O / N", "Lưu / Mở / Dự án mới"],
  ["?", "Bảng phím tắt"],
];

export function LabelCanvas({
  image,
  visibleIndex,
  visibleCount,
  canStepVisible,
  onStepImage,
  canDeleteImage,
  inferenceBusy,
  onDeleteImage,
  canEdit,
  onMarkReviewed,
  onReviewAllSuggestions,
  zoom,
  zoomLocked,
  onToggleZoomLock,
  showBoxLabels,
  onToggleBoxLabels,
  showCrosshair,
  onToggleCrosshair,
  showShortcuts,
  onToggleShortcuts,
  pan,
  onZoomAt,
  onFitView,
  stageRef,
  spaceHeld,
  tool,
  gesture,
  previewLoading,
  previewError,
  preview,
  fitSize,
  sizeMismatch,
  classes,
  visibleAnnotations,
  selectedAnnotationId,
  handleSize,
  strokeWidth,
  draft,
  activeAnnotationCount,
  pendingSuggestionCount,
  pendingNegativeCount,
  saveState,
  onRefreshPreview,
  onRetrySave,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onPointerCancel,
}: Props) {
  const [cursorPoint, setCursorPoint] = useState<Point | null>(null);

  function handleSvgPointerMove(event: PointerEvent<SVGSVGElement>) {
    if (preview && showCrosshair && tool.kind === "draw") {
      const bounds = event.currentTarget.getBoundingClientRect();
      if (bounds.width > 0 && bounds.height > 0) {
        setCursorPoint({
          x: clamp((event.clientX - bounds.left) / bounds.width * preview.width, 0, preview.width),
          y: clamp((event.clientY - bounds.top) / bounds.height * preview.height, 0, preview.height),
        });
      }
    } else if (cursorPoint) {
      setCursorPoint(null);
    }
    onPointerMove(event);
  }

  return (
    <section className="panel label-canvas-panel" aria-label={`Ảnh đang gán nhãn ${imageName(image.path)}`}>
      <div className="label-canvas-toolbar">
        <div className="label-image-navigation">
          <button type="button" className="label-icon-button" aria-label="Ảnh trước" title="Ảnh trước (A)" disabled={!canStepVisible} onClick={() => onStepImage(-1)}><ArrowLeft size={14} /></button>
          <span>{visibleIndex >= 0 ? visibleIndex + 1 : "—"} / {visibleCount}</span>
          <button type="button" className="label-icon-button" aria-label="Ảnh tiếp theo" title="Ảnh tiếp theo (D)" disabled={!canStepVisible} onClick={() => onStepImage(1)}><ArrowRight size={14} /></button>
        </div>
        <div className="label-canvas-review-bar">
          {pendingSuggestionCount > 0 && (
            <>
              <button type="button" className="label-ai-accept" disabled={!canEdit} onClick={() => onReviewAllSuggestions("reviewed")}><Check size={12} /> Duyệt tất cả ({pendingSuggestionCount})</button>
              <button type="button" className="label-ai-reject" disabled={!canEdit} onClick={() => onReviewAllSuggestions("rejected")}><Ban size={12} /> Loại tất cả</button>
            </>
          )}
          <button
            type="button"
            className={`label-review-button${image.status === "reviewed" ? " reviewed" : ""}`}
            disabled={!canEdit || (image.status !== "reviewed" && (pendingSuggestionCount > 0 || pendingNegativeCount > 0))}
            title={(pendingSuggestionCount || pendingNegativeCount) && image.status !== "reviewed" ? "Duyệt hoặc loại toàn bộ gợi ý và candidate AI trước khi đánh dấu ảnh đã review." : "Đánh dấu đã review (Enter)"}
            aria-pressed={image.status === "reviewed"}
            onClick={onMarkReviewed}
          >
            {image.status === "reviewed" ? <><CheckCircle2 size={13} /> Đã review</> : <><Check size={13} /> Đã review</>}
          </button>
          {canDeleteImage && <button type="button" className="label-icon-button label-delete-image" aria-label="Xóa ảnh" title="Xóa ảnh · Shift+Delete" disabled={inferenceBusy} onClick={onDeleteImage}><Trash2 size={14} /></button>}
        </div>
        <div className="label-canvas-zoom" role="group" aria-label="Tỷ lệ ảnh">
          <button type="button" className={`label-icon-button${showBoxLabels ? " active" : ""}`} aria-label={showBoxLabels ? "Ẩn nhãn box" : "Hiện nhãn box"} title="Ẩn/hiện nhãn box (H)" aria-pressed={showBoxLabels} onClick={onToggleBoxLabels}>{showBoxLabels ? <Eye size={14} /> : <EyeOff size={14} />}</button>
          <button type="button" className={`label-icon-button${showCrosshair ? " active" : ""}`} aria-label="Đường gióng chữ thập" title="Đường gióng khi vẽ" aria-pressed={showCrosshair} onClick={onToggleCrosshair}><Crosshair size={14} /></button>
          <button type="button" className="label-icon-button" aria-label="Thu nhỏ" title="Thu nhỏ (-, lăn chuột)" disabled={zoom <= MIN_ZOOM} onClick={() => onZoomAt(zoom / ZOOM_STEP)}><ZoomOut size={14} /></button>
          <span title="Lăn chuột để zoom quanh con trỏ · Chuột phải, chuột giữa hoặc Space + kéo để di chuyển ảnh">{Math.round(zoom * 100)}%</span>
          <button type="button" className="label-icon-button" aria-label="Phóng to" title="Phóng to (+, lăn chuột)" disabled={zoom >= MAX_ZOOM} onClick={() => onZoomAt(zoom * ZOOM_STEP)}><ZoomIn size={14} /></button>
          <button type="button" className="label-icon-button" aria-label="Vừa khung" title="Vừa khung (0)" onClick={onFitView}><Maximize2 size={14} /></button>
          <button type="button" className={`label-icon-button${zoomLocked ? " active" : ""}`} aria-label="Khóa zoom khi chuyển ảnh" title={zoomLocked ? "Đang khóa zoom khi chuyển ảnh" : "Khóa zoom khi chuyển ảnh"} aria-pressed={zoomLocked} onClick={onToggleZoomLock}>{zoomLocked ? <Lock size={13} /> : <Unlock size={13} />}</button>
          <button type="button" className={`label-icon-button${showShortcuts ? " active" : ""}`} aria-label="Phím tắt" title="Phím tắt (?)" aria-pressed={showShortcuts} onClick={onToggleShortcuts}><CircleHelp size={14} /></button>
        </div>
      </div>

      <div onContextMenu={(event) => event.preventDefault()} className={`label-canvas-stage${spaceHeld || tool.kind === "pan" || gesture?.kind === "pan" ? " panning" : tool.kind === "draw" ? " drawing" : ""}`} ref={stageRef}>
        {previewLoading && <div className="label-canvas-state"><LoaderCircle className="spin" size={20} /><span>Đang tải ảnh thật…</span></div>}
        {!previewLoading && previewError && <div className="label-canvas-state label-canvas-error" role="alert"><FileImage size={22} /><strong>Không đọc được ảnh này</strong><span>{previewError}</span><button type="button" className="subtle-button" onClick={onRefreshPreview}>Thử tải lại</button></div>}
        {!previewLoading && !previewError && preview && fitSize && (
          <div className="label-image-transform" style={{ width: fitSize.width * zoom, height: fitSize.height * zoom, transform: `translate(-50%, -50%) translate(${pan.x}px, ${pan.y}px)` } as CSSProperties}>
            <img src={preview.data_url} style={{ imageRendering: fitSize.scale >= 1 ? "pixelated" : "auto" }} alt={`${imageName(image.path)}, ${preview.width} × ${preview.height} px`} draggable={false} />
            {!sizeMismatch && <svg
              className="label-annotation-canvas"
              viewBox={`0 0 ${preview.width} ${preview.height}`}
              preserveAspectRatio="none"
              role="application"
              aria-label="Canvas gán nhãn. Dùng công cụ hiển thị để vẽ, chọn, di chuyển và sửa box. Mũi tên di chuyển box, Alt cùng mũi tên đổi kích thước."
              tabIndex={0}
              onPointerDown={onPointerDown}
              onPointerMove={handleSvgPointerMove}
              onPointerUp={onPointerUp}
              onPointerLeave={() => setCursorPoint(null)}
              onPointerCancel={onPointerCancel}
            >
              {visibleAnnotations.map((annotation, index) => {
                const color = classColor(annotation.class_id);
                const selected = annotation.id === selectedAnnotationId;
                const labelHeight = 22 / (fitSize.scale || 1);
                const labelWidth = Math.max(54, classNameFor(classes, annotation.class_id).length * 8) / (fitSize.scale || 1);
                const x = annotation.x_min;
                const y = annotation.y_min;
                const w = annotation.x_max - annotation.x_min;
                const h = annotation.y_max - annotation.y_min;
                const aiStroke = annotation.source === "ai" ? `${8 / (fitSize.scale || 1)} ${5 / (fitSize.scale || 1)}` : undefined;
                return (
                  <g key={annotation.id} className={`label-box-group${annotation.source === "ai" ? " ai-suggestion" : ""}`} data-class-id={annotation.class_id}>
                    <rect data-annotation-id={annotation.id} x={x} y={y} width={w} height={h} fill={color} fillOpacity={selected ? 0.16 : 0.05} stroke={color} strokeWidth={strokeWidth} strokeDasharray={aiStroke} />
                    {showBoxLabels && (
                      <>
                        <rect className="label-box-title-bg" x={x} y={Math.max(0, y - labelHeight)} width={labelWidth} height={labelHeight} fill={color} pointerEvents="none" />
                        <text className="label-box-title" x={x + 6 / (fitSize.scale || 1)} y={Math.max(labelHeight * 0.72, y - labelHeight * 0.28)} fontSize={11 / (fitSize.scale || 1)} pointerEvents="none">{classNameFor(classes, annotation.class_id)}</text>
                      </>
                    )}
                    <title>{`${index + 1}. ${classNameFor(classes, annotation.class_id)}${annotation.source === "ai" ? ` · Gợi ý AI · ${annotation.review_status === "needs_review" ? "cần duyệt" : annotation.review_status === "rejected" ? "đã loại" : "đã duyệt"} · ${annotation.confidence == null ? "confidence không rõ" : `${Math.round(annotation.confidence * 100)}%`}` : ""} · ${Math.round(w)} × ${Math.round(h)} px`}</title>
                  </g>
                );
              })}
              {showCrosshair && tool.kind === "draw" && cursorPoint && !spaceHeld && (
                <g className="label-crosshair" pointerEvents="none">
                  <line x1={0} y1={cursorPoint.y} x2={preview.width} y2={cursorPoint.y} stroke="#8bc0fa" strokeOpacity="0.55" strokeWidth={1 / (fitSize.scale || 1)} strokeDasharray={`${5 / (fitSize.scale || 1)} ${4 / (fitSize.scale || 1)}`} />
                  <line x1={cursorPoint.x} y1={0} x2={cursorPoint.x} y2={preview.height} stroke="#8bc0fa" strokeOpacity="0.55" strokeWidth={1 / (fitSize.scale || 1)} strokeDasharray={`${5 / (fitSize.scale || 1)} ${4 / (fitSize.scale || 1)}`} />
                </g>
              )}
              {visibleAnnotations.filter((annotation) => annotation.id === selectedAnnotationId).map((annotation) => {
                const color = classColor(annotation.class_id);
                const x = annotation.x_min;
                const y = annotation.y_min;
                const w = annotation.x_max - annotation.x_min;
                const h = annotation.y_max - annotation.y_min;
                const handles: { name: ResizeHandle; x: number; y: number }[] = [
                  { name: "nw", x, y }, { name: "n", x: x + w / 2, y }, { name: "ne", x: x + w, y },
                  { name: "e", x: x + w, y: y + h / 2 }, { name: "se", x: x + w, y: y + h },
                  { name: "s", x: x + w / 2, y: y + h }, { name: "sw", x, y: y + h }, { name: "w", x, y: y + h / 2 },
                ];
                return <g key={`handles-${annotation.id}`} className="label-box-handles">{handles.map((handle) => <rect
                  key={handle.name}
                  data-handle={handle.name}
                  data-annotation-id={annotation.id}
                  x={handle.x - handleSize / 2}
                  y={handle.y - handleSize / 2}
                  width={handleSize}
                  height={handleSize}
                  rx={2 / (fitSize.scale || 1)}
                  fill="#f7f9fc"
                  stroke={color}
                  strokeWidth={strokeWidth}
                />)}</g>;
              })}
              {draft && <rect x={draft.x_min} y={draft.y_min} width={draft.x_max - draft.x_min} height={draft.y_max - draft.y_min} fill="#68a9ff" fillOpacity="0.12" stroke="#68a9ff" strokeWidth={strokeWidth} strokeDasharray={`${8 / (fitSize.scale || 1)} ${5 / (fitSize.scale || 1)}`} pointerEvents="none" />}
            </svg>}
          </div>
        )}
        {sizeMismatch && <div className="label-canvas-warning" role="alert">Kích thước ảnh trên đĩa đã đổi từ {image.width} × {image.height} sang {preview?.width} × {preview?.height}. Box cũ được giữ nguyên nhưng tạm khóa để tránh lệch tọa độ. Hãy dùng ảnh đã trích xuất ban đầu.</div>}
        {showShortcuts && (
          <div className="label-shortcuts-backdrop" onClick={onToggleShortcuts}>
            <div className="label-shortcuts-dialog" role="dialog" aria-label="Phím tắt" onClick={(event) => event.stopPropagation()}>
              <header>
                <strong>Phím tắt</strong>
                <button type="button" className="label-icon-button" aria-label="Đóng" onClick={onToggleShortcuts}><X size={14} /></button>
              </header>
              <table>
                <tbody>
                  {SHORTCUT_ROWS.map(([shortcut, action]) => (
                    <tr key={shortcut}>
                      <th><kbd>{shortcut}</kbd></th>
                      <td>{action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      <div className="label-canvas-footer">
        <span>{preview ? `${preview.width} × ${preview.height} px` : imageName(image.path)}</span>
        <span>{activeAnnotationCount} box{pendingSuggestionCount ? ` · ${pendingSuggestionCount} AI chờ duyệt` : ""}{pendingNegativeCount ? ` · ${pendingNegativeCount} candidate trống` : ""}</span>
        <span className={`label-save-status ${saveState.status}`} aria-live="polite">
          {saveState.status === "saving" ? <><LoaderCircle className="spin" size={12} /> Đang lưu…</> : saveState.status === "error" ? "Chưa lưu" : <><Check size={12} /> Đã tự lưu</>}
        </span>
      </div>
      {saveState.status === "error" && <div className="label-save-error" role="alert">
        <span>{saveState.message}</span>
        <button type="button" className="subtle-button" onClick={onRefreshPreview}>Tải lại ảnh</button>
        {preview?.image_fingerprint && !sizeMismatch && <button type="button" className="subtle-button" onClick={onRetrySave}>Thử lưu lại</button>}
      </div>}
    </section>
  );
}
