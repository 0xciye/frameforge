import { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, LoaderCircle, RefreshCw, Sparkles, Trash2, Upload, X } from "lucide-react";
import type { InferenceProgress, RegisteredModel } from "./types";

const AI_COLLAPSED_KEY = "frameforge.label-ai-collapsed.v1";

function readCollapsed(): boolean {
  try { return localStorage.getItem(AI_COLLAPSED_KEY) === "1"; } catch { return false; }
}

type Props = {
  availableModels: RegisteredModel[];
  usableModels: RegisteredModel[];
  selectedModelId: string;
  selectedEntry: RegisteredModel | null;
  selectedModel: RegisteredModel | null;
  classes: string[];
  projectHasLabels: boolean;
  confidencePercent: number;
  confidenceValid: boolean;
  modelsLoading: boolean;
  modelImportBusy: boolean;
  applyingClasses: boolean;
  modelError: string | null;
  inferenceBusy: boolean;
  inferenceCancelling: boolean;
  inferenceProgress: InferenceProgress | null;
  inferenceMessage: string | null;
  inferenceError: string | null;
  resuggestLabeled: boolean;
  batchCount: number;
  imageHasSuggestionState: boolean;
  canEdit: boolean;
  hasImage: boolean;
  onSelectModelId: (id: string) => void;
  onConfidenceChange: (percent: number) => void;
  onImportModel: () => void;
  onDeleteModel: () => void;
  onAdoptModelClasses: (model: RegisteredModel) => void;
  onRefreshModels: () => void;
  onStartInference: () => void;
  onStartBatchInference: () => void;
  onCancelInference: () => void;
  onResuggestLabeledChange: (value: boolean) => void;
};

export function ModelPanel({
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
  hasImage,
  onSelectModelId,
  onConfidenceChange,
  onImportModel,
  onDeleteModel,
  onAdoptModelClasses,
  onRefreshModels,
  onStartInference,
  onStartBatchInference,
  onCancelInference,
  onResuggestLabeledChange,
}: Props) {
  const [collapsedPref, setCollapsedPref] = useState(readCollapsed);
  const modelBusy = modelsLoading || inferenceBusy || modelImportBusy || applyingClasses;
  const selectedMismatch = selectedEntry && !selectedModel ? selectedEntry : null;
  const isCollapsed = hasImage && collapsedPref && Boolean(selectedModel) && !inferenceBusy && !modelError && !inferenceError;

  useEffect(() => {
    try { localStorage.setItem(AI_COLLAPSED_KEY, collapsedPref ? "1" : "0"); } catch { /* per-device convenience */ }
  }, [collapsedPref]);

  const modelControls = (
    <>
      <button type="button" className="subtle-button label-ai-run-button" disabled={modelBusy} onClick={onImportModel}>
        <Upload size={13} /> Nhập model .pt
      </button>
      <label className="label-ai-model">
        <span>Model</span>
        <div className="label-ai-model-row">
          <select aria-label="Checkpoint inference" value={selectedModelId} disabled={modelBusy || availableModels.length === 0} onChange={(event) => onSelectModelId(event.target.value)}>
            <option value="">{modelsLoading ? "Đang tải checkpoint…" : "Chọn checkpoint"}</option>
            {availableModels.map((model) => <option key={model.run_id} value={model.run_id}>
              {model.model ?? "YOLO"} · {model.display_name ?? model.run_id.slice(0, 8)} · {model.effective_imgsz ?? model.requested_imgsz ?? "—"} px{usableModels.includes(model) ? "" : " · class khác dự án"}
            </option>)}
          </select>
          <button type="button" className="label-icon-button" aria-label="Xóa model đang chọn" title="Xóa model đang chọn" disabled={modelBusy || !selectedEntry} onClick={onDeleteModel}><Trash2 size={12} /></button>
        </div>
      </label>
      <label className="label-ai-model">
        <span>Ngưỡng tin cậy %</span>
        <input type="number" min="1" max="99" step="1" value={confidencePercent} disabled={inferenceBusy} aria-invalid={!confidenceValid} onChange={(event) => onConfidenceChange(Number(event.target.value))} />
      </label>
      {!confidenceValid && <small className="label-ai-error" role="alert">Từ 1 đến 99</small>}
      {selectedMismatch && <div className="label-ai-class-mismatch">
        <small>Model: {(selectedMismatch.class_names ?? []).join(", ")}<br />Dự án: {classes.join(", ") || "Chưa khai báo lớp"}</small>
        {projectHasLabels
          ? <small className="label-ai-note">Lớp không khớp dự án</small>
          : <button type="button" className="subtle-button label-ai-run-button" disabled={modelBusy} onClick={() => onAdoptModelClasses(selectedMismatch)}>Dùng lớp của model</button>}
      </div>}
      {modelImportBusy && <small className="label-ai-note">Đang xác minh checkpoint…</small>}
      {modelError && <small className="label-ai-error" role="alert">{modelError}</small>}
    </>
  );

  if (!hasImage) {
    return (
      <section className="label-tool-section label-ai-section" aria-label="Nhập và chọn model">
        {modelControls}
        {inferenceMessage && <small className="label-ai-note" aria-live="polite">{inferenceMessage}</small>}
      </section>
    );
  }

  if (isCollapsed && selectedModel) {
    const modelLabel = `${selectedModel.model ?? "YOLO"} · ${selectedModel.display_name ?? selectedModel.run_id.slice(0, 8)}`;
    return (
      <section className="label-tool-section label-ai-section label-ai-collapsed" aria-label="Gợi ý nhãn bằng AI">
        <div className="label-ai-compact-bar">
          <button type="button" className="label-ai-expand" onClick={() => setCollapsedPref(false)} title="Mở bảng Gợi ý AI" aria-expanded={false}>
            <ChevronRight size={13} />
            <Sparkles size={12} />
            <span title={modelLabel}>{modelLabel}</span>
          </button>
          <button type="button" className="label-ai-quick-run" disabled={!canEdit || !confidenceValid} onClick={onStartInference}>
            <Sparkles size={12} /> Gợi ý
          </button>
        </div>
        {inferenceMessage && <small className="label-ai-note" aria-live="polite">{inferenceMessage}</small>}
      </section>
    );
  }

  return (
    <section className="label-tool-section label-ai-section" aria-label="Gợi ý nhãn bằng AI">
      <div className="label-ai-heading">
        <button type="button" className="label-ai-collapse-toggle" onClick={() => setCollapsedPref(true)} disabled={!selectedModel || inferenceBusy} title="Thu gọn Gợi ý AI" aria-expanded={true}>
          <ChevronDown size={13} />
          <Sparkles size={13} />
          <span>Gợi ý AI</span>
        </button>
        <div className="label-ai-heading-actions">
          <button type="button" className="label-icon-button" aria-label="Làm mới checkpoint" title="Làm mới checkpoint" disabled={modelsLoading || inferenceBusy || modelImportBusy} onClick={onRefreshModels}><RefreshCw size={12} /></button>
        </div>
      </div>
      {modelControls}
      {inferenceBusy ? (
        <button type="button" className="subtle-button label-ai-run-button" disabled={inferenceCancelling} onClick={onCancelInference}>
          <X size={13} /> {inferenceCancelling ? "Đang dừng…" : "Dừng inference"}
        </button>
      ) : (
        <>
          <button type="button" className="label-ai-run-button" disabled={!canEdit || !selectedModel || !confidenceValid} onClick={onStartInference}>
            <Sparkles size={13} /> {imageHasSuggestionState ? "Gợi ý lại ảnh này" : "Gợi ý ảnh này"}
          </button>
          <button type="button" className="label-ai-run-button label-ai-batch-button" disabled={!selectedModel || batchCount === 0 || !confidenceValid} onClick={onStartBatchInference}>
            <Sparkles size={13} /> {resuggestLabeled ? `Gợi ý lại ${batchCount} ảnh` : `Gợi ý ${batchCount} ảnh chưa xử lý`}
          </button>
          <label className="label-ai-replace"><input type="checkbox" checked={resuggestLabeled} onChange={(event) => onResuggestLabeledChange(event.target.checked)} /> Gợi ý lại cả ảnh đã có box</label>
        </>
      )}
      {inferenceBusy && <small className="label-ai-progress" aria-live="polite"><LoaderCircle className="spin" size={12} /> {inferenceCancelling
        ? "Đang dừng an toàn và lưu phần đã xử lý…"
        : inferenceProgress?.stage?.startsWith("project_")
          ? `Đang xử lý project: ${inferenceProgress.completed_images ?? 0}/${inferenceProgress.total_images ?? inferenceProgress.eligible_images ?? 0} ảnh${inferenceProgress.saved_images ? ` · đã lưu ${inferenceProgress.saved_images}` : ""}`
          : inferenceProgress?.stage === "inference_started" ? "Đang chạy YOLO trên ảnh hiện tại…" : "Đang khởi tạo inference…"}</small>}
      {inferenceMessage && <small className="label-ai-note" aria-live="polite">{inferenceMessage}</small>}
      {inferenceError && <small className="label-ai-error" role="alert">Inference chưa hoàn tất: {inferenceError}</small>}
    </section>
  );
}
