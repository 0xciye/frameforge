import { useEffect, useRef, useState } from "react";
import { CheckCheck, LoaderCircle, Search, X } from "lucide-react";
import { shortenMiddleText } from "../paths";
import { parseImageJumpIndex, type ImageFilter } from "./filters";
import { imageName, type LabelImage } from "./types";

// Image list rows have a fixed height so only the rows in view are rendered (projects reach 100 000+ images).
const IMAGE_ROW_HEIGHT = 49;
const IMAGE_ROW_OVERSCAN = 12;

type Props = {
  images: LabelImage[];
  visibleImages: LabelImage[];
  reviewedCount: number;
  imagePosition: Map<string, number>;
  activePath: string;
  classes: string[];
  imageFilter: ImageFilter;
  onImageFilterChange: (filter: ImageFilter) => void;
  searchQuery: string;
  onSearchQueryChange: (query: string) => void;
  listWidth: number;
  inferenceBusy: boolean;
  onSelectImage: (path: string) => void;
  canBulkReview: boolean;
  bulkReviewing: boolean;
  bulkReviewMessage: string | null;
  onBulkReview: () => void;
};

export function ImageList({
  images,
  visibleImages,
  reviewedCount,
  imagePosition,
  activePath,
  classes,
  imageFilter,
  onImageFilterChange,
  searchQuery,
  onSearchQueryChange,
  listWidth,
  inferenceBusy,
  onSelectImage,
  canBulkReview,
  bulkReviewing,
  bulkReviewMessage,
  onBulkReview,
}: Props) {
  const imageListRef = useRef<HTMLDivElement | null>(null);
  const [listScroll, setListScroll] = useState({ top: 0, height: 600 });

  useEffect(() => {
    const list = imageListRef.current;
    if (!list) return;
    const update = () => setListScroll({ top: list.scrollTop, height: list.clientHeight });
    update();
    const observer = new ResizeObserver(update);
    observer.observe(list);
    list.addEventListener("scroll", update, { passive: true });
    return () => {
      observer.disconnect();
      list.removeEventListener("scroll", update);
    };
  }, []);

  useEffect(() => {
    const list = imageListRef.current;
    const index = visibleImages.findIndex((item) => item.path === activePath);
    if (!list || index < 0) return;
    const top = index * IMAGE_ROW_HEIGHT;
    if (top < list.scrollTop) list.scrollTop = top;
    else if (top + IMAGE_ROW_HEIGHT > list.scrollTop + list.clientHeight) list.scrollTop = top + IMAGE_ROW_HEIGHT - list.clientHeight;
  }, [activePath, imageFilter, searchQuery, visibleImages]);

  const firstRow = Math.max(0, Math.floor(listScroll.top / IMAGE_ROW_HEIGHT) - IMAGE_ROW_OVERSCAN);
  const lastRow = Math.min(visibleImages.length, Math.ceil((listScroll.top + listScroll.height) / IMAGE_ROW_HEIGHT) + IMAGE_ROW_OVERSCAN);
  const maxNameChars = Math.max(16, Math.floor((listWidth - 68) / 7));

  function handleSearchSubmit() {
    const jumpIndex = parseImageJumpIndex(searchQuery);
    if (jumpIndex !== null && images[jumpIndex]) {
      onSelectImage(images[jumpIndex].path);
      return;
    }
    if (visibleImages.length > 0) {
      onSelectImage(visibleImages[0].path);
    }
  }

  return (
    <aside className="panel label-images-panel">
      <div className="panel-heading">
        <div><h1>Ảnh trong dự án</h1><span>{images.length} ảnh · {reviewedCount} đã review · {images.length - reviewedCount} chưa xong</span></div>
      </div>
      <div className="label-image-search">
        <Search size={13} aria-hidden="true" />
        <input
          type="text"
          value={searchQuery}
          aria-label="Tìm ảnh theo tên hoặc số thứ tự"
          placeholder="Tìm tên hoặc #123"
          onChange={(event) => onSearchQueryChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              handleSearchSubmit();
            } else if (event.key === "Escape" && searchQuery) {
              event.preventDefault();
              onSearchQueryChange("");
            }
          }}
        />
        {searchQuery && (
          <button type="button" className="label-search-clear" aria-label="Xóa tìm kiếm" onClick={() => onSearchQueryChange("")}>
            <X size={12} />
          </button>
        )}
      </div>
      <div className="label-image-filter">
        <select aria-label="Lọc danh sách ảnh" value={imageFilter} onChange={(event) => onImageFilterChange(event.target.value as ImageFilter)}>
          <option value="all">Tất cả ảnh</option>
          <option value="todo">Chưa xong</option>
          <option value="reviewed">Đã review</option>
          <option value="pending">Có gợi ý AI chờ duyệt</option>
          <option value="empty_pending">Ảnh trống chờ xác nhận</option>
          {classes.map((name, classId) => <option key={`${classId}-${name}`} value={`class:${classId}`}>Có box {name}</option>)}
        </select>
        <small>{visibleImages.length} ảnh</small>
      </div>
      {canBulkReview && <div className="label-bulk-review">
        <button type="button" disabled={bulkReviewing || visibleImages.length === 0} onClick={onBulkReview} title="Duyệt toàn bộ ảnh">
          {bulkReviewing ? <LoaderCircle className="spin" size={12} /> : <CheckCheck size={12} />}
          {bulkReviewing ? "Đang duyệt…" : `Duyệt ${visibleImages.length} ảnh`}
        </button>
        {bulkReviewMessage && <small role="status">{bulkReviewMessage}</small>}
      </div>}
      <div className="label-image-list" role="list" aria-label="Danh sách ảnh cần gán nhãn" ref={imageListRef}>
        {visibleImages.length === 0 ? <p className="label-image-empty">Không có ảnh nào khớp bộ lọc.</p> : null}
        <div style={{ height: firstRow * IMAGE_ROW_HEIGHT }} aria-hidden="true" />
        {visibleImages.slice(firstRow, lastRow).map((item) => {
          const index = imagePosition.get(item.path) ?? 0;
          const fullName = imageName(item.path);
          const displayName = shortenMiddleText(fullName, maxNameChars);
          const count = item.annotations?.filter((annotation) => annotation.review_status !== "rejected").length ?? 0;
          const pendingCount = (item.annotations?.filter((annotation) => annotation.source === "ai" && annotation.review_status === "needs_review").length ?? 0)
            + (item.negative_candidates?.filter((candidate) => candidate.review_status === "needs_review").length ?? 0);
          const current = item.path === activePath;
          return (
            <div role="listitem" key={item.path} data-path={item.path}>
              <button
                className={`label-image-row${current ? " selected" : ""}`}
                type="button"
                title={fullName}
                aria-current={current ? "true" : undefined}
                disabled={inferenceBusy}
                onClick={() => onSelectImage(item.path)}
              >
                <span className={`label-review-dot${pendingCount ? " needs-review" : item.status === "reviewed" ? " reviewed" : ""}`} aria-label={pendingCount ? `${pendingCount} mục AI cần duyệt` : item.status === "reviewed" ? "Đã review" : "Chưa review"} />
                <span className="label-image-copy"><strong>{displayName}</strong><small>{item.width} × {item.height} · {count} box{pendingCount ? ` · ${pendingCount} AI chờ duyệt` : ""}</small></span>
                <small className="label-image-index">{index + 1}</small>
              </button>
            </div>
          );
        })}
        <div style={{ height: Math.max(0, visibleImages.length - lastRow) * IMAGE_ROW_HEIGHT }} aria-hidden="true" />
      </div>
    </aside>
  );
}
