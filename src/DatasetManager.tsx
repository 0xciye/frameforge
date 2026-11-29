import { useEffect, useMemo, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { AlertCircle, ArrowUpRight, Check, CheckCircle2, ChevronDown, Copy, Download, FolderOpen, LoaderCircle, RefreshCw } from "lucide-react";
import "./DatasetManager.css";
import { copyPathToClipboard, engineRequest, makeRequestId, openDirectory } from "./engine";
import type { ImageFilter } from "./labeling/filters";
import { shortenMiddlePath } from "./paths";

type DatasetConfig = {
  splitMode: "source" | "segment";
  train: number;
  val: number;
  test: number;
  seed: number;
  segmentSeconds: number;
  negativeRatio: number;
  requiredClassIds: number[];
};

type DatasetReport = {
  valid: boolean;
  project_name: string;
  image_count: number;
  included_image_count: number;
  positive_image_count: number;
  reviewed_negative_count: number;
  negative_ratio_requested: number;
  negative_ratio_actual: number;
  negative_sample_target_count: number;
  negative_samples_available_count: number;
  negative_samples_excluded_count: number;
  unreviewed_annotation_excluded_count: number;
  candidate_negative_excluded_count: number;
  missing_required_excluded_count: number;
  pending_ai_image_excluded_count: number;
  pending_negative_candidate_count?: number;
  annotation_count: number;
  class_distribution: { class_id: number; name: string; box_count: number }[];
  duplicate_basename_groups: number;
  exact_duplicate_count: number;
  split_counts: Record<"train" | "val" | "test", number>;
  split_group_counts: Record<"train" | "val" | "test", number>;
  split_mode: "source" | "segment";
  ratios: Record<"train" | "val" | "test", number>;
  seed: number;
  segment_seconds: number;
  errors: string[];
  warnings: string[];
};

type ExportResult = {
  dataset_id: string;
  path: string;
  data_yaml: string;
  image_count: number;
  split_counts: Record<"train" | "val" | "test", number>;
  warnings: string[];
};

type Props = {
  projectPath: string | null;
  imageCount: number;
  classNames: string[];
  onOpenLabelFilter?: (filter: ImageFilter) => void;
  onSaveProject?: () => void;
  onImportImages?: () => void;
  onGoExtract?: () => void;
};

const SPLITS = ["train", "val", "test"] as const;
const SPLIT_LABELS = { train: "Train", val: "Val", test: "Test" } as const;
const SPLIT_PRESETS = [[80, 10, 10], [70, 20, 10], [70, 15, 15], [90, 10, 0]] as const;
const NEGATIVE_PRESETS = [0, 5, 10, 25, 100] as const;
const OUTPUT_KEY = "frameforge.dataset-output.v1";

const DEFAULT_CONFIG: DatasetConfig = {
  splitMode: "source",
  train: 80,
  val: 10,
  test: 10,
  seed: 42,
  segmentSeconds: 30,
  negativeRatio: 10,
  requiredClassIds: [],
};

function errorText(error: unknown) {
  return typeof error === "string" ? error : String(error);
}

function rememberedOutput(projectPath: string | null) {
  if (!projectPath) return "";
  try {
    return (JSON.parse(localStorage.getItem(OUTPUT_KEY) ?? "{}") as Record<string, string>)[projectPath] ?? "";
  } catch {
    return "";
  }
}

function rememberOutput(projectPath: string | null, directory: string) {
  if (!projectPath) return;
  try {
    const stored = JSON.parse(localStorage.getItem(OUTPUT_KEY) ?? "{}") as Record<string, string>;
    localStorage.setItem(OUTPUT_KEY, JSON.stringify({ ...stored, [projectPath]: directory }));
  } catch { /* per-machine convenience only */ }
}

export default function DatasetManager({ projectPath, imageCount, classNames, onOpenLabelFilter, onSaveProject, onImportImages, onGoExtract }: Props) {
  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [customSplit, setCustomSplit] = useState(false);
  const [customNegative, setCustomNegative] = useState(false);
  const [outputDirectory, setOutputDirectory] = useState(() => rememberedOutput(projectPath));
  const [report, setReport] = useState<DatasetReport | null>(null);
  const [validatedKey, setValidatedKey] = useState("");
  const [exported, setExported] = useState<ExportResult | null>(null);
  const [copiedPath, setCopiedPath] = useState(false);
  const [busy, setBusy] = useState<"validate" | "export" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);
  const validationSequence = useRef(0);

  useEffect(() => {
    setOutputDirectory(rememberedOutput(projectPath));
    setExported(null);
    setError(null);
  }, [projectPath]);

  // Drop ids of classes that no longer exist (class list edited after picking them).
  const requiredClassIds = config.requiredClassIds.filter((id) => id < classNames.length);
  const ratioTotal = config.train + config.val + config.test;
  const negativeValid = Number.isFinite(config.negativeRatio) && config.negativeRatio >= 0 && config.negativeRatio <= 100;
  const ratioValid = ratioTotal === 100 && config.train > 0 && negativeValid;
  const configKey = useMemo(() => JSON.stringify({ projectPath, config, requiredClassIds, refreshToken }), [projectPath, config, requiredClassIds, refreshToken]);
  const validationIsCurrent = Boolean(report && validatedKey === configKey);
  const canValidate = Boolean(projectPath) && imageCount > 0 && ratioValid;

  function updateConfig(patch: Partial<DatasetConfig>) {
    setConfig((current) => ({ ...current, ...patch }));
    setExported(null);
    setError(null);
  }

  function toggleRequiredClass(classId: number) {
    updateConfig({
      requiredClassIds: requiredClassIds.includes(classId)
        ? requiredClassIds.filter((id) => id !== classId)
        : [...requiredClassIds, classId].sort((left, right) => left - right),
    });
  }

  function requestArguments() {
    return {
      path: projectPath,
      split_mode: config.splitMode,
      train_ratio: config.train / 100,
      val_ratio: config.val / 100,
      test_ratio: config.test / 100,
      seed: config.seed,
      segment_seconds: config.segmentSeconds,
      negative_ratio: config.negativeRatio / 100,
      required_class_ids: requiredClassIds,
    };
  }

  // The report follows the settings: no separate "check" step before exporting.
  useEffect(() => {
    if (!canValidate) {
      setReport(null);
      return;
    }
    const sequence = ++validationSequence.current;
    const key = configKey;
    const timer = window.setTimeout(() => {
      setBusy((current) => current ?? "validate");
      void engineRequest<DatasetReport>("validate_dataset", requestArguments(), makeRequestId("dataset")).then((next) => {
        if (sequence !== validationSequence.current) return;
        setReport(next);
        setValidatedKey(key);
        setError(null);
      }).catch((reason) => {
        if (sequence !== validationSequence.current) return;
        setReport(null);
        setError(errorText(reason));
      }).finally(() => {
        if (sequence === validationSequence.current) setBusy((current) => current === "validate" ? null : current);
      });
    }, 250);
    return () => window.clearTimeout(timer);
  }, [configKey, canValidate]);

  async function pickOutputDirectory() {
    try {
      const selected = await open({ title: "Chọn thư mục lưu dataset", directory: true, multiple: false });
      if (typeof selected !== "string") return null;
      setOutputDirectory(selected);
      rememberOutput(projectPath, selected);
      return selected;
    } catch (reason) {
      setError(errorText(reason));
      return null;
    }
  }

  async function exportDataset() {
    if (!projectPath || !validationIsCurrent || !report?.valid || !ratioValid) return;
    const destination = outputDirectory || await pickOutputDirectory();
    if (!destination) return;
    setBusy("export");
    setError(null);
    setExported(null);
    try {
      const result = await engineRequest<ExportResult>(
        "export_yolo_dataset",
        { ...requestArguments(), output_dir: destination },
        makeRequestId("dataset"),
      );
      setExported(result);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  if (!projectPath || imageCount === 0) {
    return (
      <section className="dataset-workspace">
        <div className="dataset-empty">
          <Download size={24} />
          <strong>{projectPath ? "Dự án chưa có ảnh" : "Lưu dự án để xuất dataset"}</strong>
          <div className="dataset-empty-actions">
            {!projectPath && onSaveProject && (
              <button type="button" className="dataset-cta-primary" onClick={onSaveProject}>Lưu dự án</button>
            )}
            {projectPath && onImportImages && (
              <button type="button" className="dataset-cta-primary" onClick={onImportImages}>Nhập thư mục ảnh</button>
            )}
            {projectPath && onGoExtract && (
              <button type="button" className="dataset-cta-secondary" onClick={onGoExtract}>Trích từ video</button>
            )}
          </div>
        </div>
      </section>
    );
  }

  const presetIndex = SPLIT_PRESETS.findIndex(([train, val, test]) => train === config.train && val === config.val && test === config.test);
  const negativePresetIndex = NEGATIVE_PRESETS.findIndex((value) => value === config.negativeRatio);
  const isCustomNegative = customNegative || negativePresetIndex < 0;
  const pendingEmptyCount = report?.pending_negative_candidate_count ?? 0;
  const unlabeledCount = report ? Math.max(0, report.candidate_negative_excluded_count - pendingEmptyCount) : 0;
  const excluded: { count: number; label: string; filter?: ImageFilter }[] = report ? [
    { count: report.pending_ai_image_excluded_count, label: "ảnh còn gợi ý AI chờ duyệt", filter: "pending" as const },
    { count: pendingEmptyCount, label: "ảnh trống chờ xác nhận", filter: "empty_pending" as const },
    { count: unlabeledCount, label: "ảnh chưa gán nhãn", filter: "todo" as const },
    { count: report.unreviewed_annotation_excluded_count, label: "ảnh có box chưa review", filter: "todo" as const },
    { count: report.missing_required_excluded_count, label: "ảnh thiếu class bắt buộc", filter: "all" as const },
    { count: report.negative_samples_excluded_count, label: "ảnh trống vượt giới hạn" },
  ].filter((item) => item.count > 0) : [];
  const exportReady = validationIsCurrent && report?.valid === true && ratioValid && busy === null;
  const included = report?.included_image_count ?? 0;

  return (
    <section className="dataset-workspace" aria-label="Xuất dataset">
      <div className="dataset-layout">
        <div className="dataset-settings">
          <section className="panel dataset-card">
            <h2>Chia tập</h2>
            <div className="dataset-chips" role="group" aria-label="Tỷ lệ train/val/test">
              {SPLIT_PRESETS.map(([train, val, test], index) => (
                <button key={index} type="button" className={!customSplit && presetIndex === index ? "selected" : ""} aria-pressed={!customSplit && presetIndex === index}
                  onClick={() => { setCustomSplit(false); updateConfig({ train, val, test }); }}>
                  {train} / {val} / {test}
                </button>
              ))}
              <button type="button" className={customSplit || presetIndex < 0 ? "selected" : ""} aria-pressed={customSplit || presetIndex < 0} onClick={() => setCustomSplit(true)}>Tùy chỉnh</button>
            </div>
            {(customSplit || presetIndex < 0) && (
              <div className="dataset-ratios">
                {SPLITS.map((split) => (
                  <label key={split}>
                    <span>{SPLIT_LABELS[split]}</span>
                    <span className="dataset-suffix-input">
                      <input type="number" min={split === "train" ? 1 : 0} max="100" step="1" value={config[split]} onChange={(event) => updateConfig({ [split]: Number(event.target.value) })} />
                      <em>%</em>
                    </span>
                  </label>
                ))}
                {ratioTotal !== 100 && <small className="dataset-field-error" role="alert">Tổng {ratioTotal}% · cần 100%</small>}
              </div>
            )}
          </section>

          <section className="panel dataset-card">
            <h2>Ảnh trống tối đa</h2>
            <div className="dataset-chips" role="group" aria-label="Tỷ lệ ảnh trống tối đa">
              {NEGATIVE_PRESETS.map((value) => (
                <button key={value} type="button" className={!isCustomNegative && config.negativeRatio === value ? "selected" : ""} aria-pressed={!isCustomNegative && config.negativeRatio === value} onClick={() => { setCustomNegative(false); updateConfig({ negativeRatio: value }); }}>
                  {value === 100 ? "Tất cả" : `${value}%`}
                </button>
              ))}
              <button type="button" className={isCustomNegative ? "selected" : ""} aria-pressed={isCustomNegative} onClick={() => setCustomNegative(true)}>
                {negativePresetIndex < 0 && negativeValid ? `Tùy chỉnh · ${config.negativeRatio}%` : "Tùy chỉnh"}
              </button>
            </div>
            {isCustomNegative && (
              <div className="dataset-negative-custom">
                <label>
                  <span>Tỷ lệ tối đa</span>
                  <span className="dataset-suffix-input">
                    <input type="number" min="0" max="100" step="1" value={config.negativeRatio} aria-invalid={!negativeValid} onChange={(event) => updateConfig({ negativeRatio: Number(event.target.value) })} />
                    <em>%</em>
                  </span>
                </label>
                {!negativeValid && <small className="dataset-field-error" role="alert">Từ 0 đến 100%</small>}
              </div>
            )}
          </section>

          {classNames.length > 0 && (
            <section className="panel dataset-card">
              <h2>Chỉ ảnh có đủ class</h2>
              <div className="dataset-chips" role="group" aria-label="Class bắt buộc">
                {classNames.map((name, classId) => (
                  <button key={classId} type="button" className={requiredClassIds.includes(classId) ? "selected" : ""} aria-pressed={requiredClassIds.includes(classId)} onClick={() => toggleRequiredClass(classId)}>
                    {name}
                  </button>
                ))}
              </div>
            </section>
          )}

          <details className="panel dataset-card dataset-advanced">
            <summary><ChevronDown size={14} /> Nâng cao</summary>
            <div className="dataset-advanced-body">
              <label>
                <span>Chia theo</span>
                <select value={config.splitMode} onChange={(event) => updateConfig({ splitMode: event.target.value as DatasetConfig["splitMode"] })}>
                  <option value="source">Video nguồn</option>
                  <option value="segment">Đoạn video</option>
                </select>
              </label>
              {config.splitMode === "segment" && (
                <label>
                  <span>Mỗi đoạn</span>
                  <span className="dataset-suffix-input">
                    <input type="number" min="1" max="3600" step="1" value={config.segmentSeconds} onChange={(event) => updateConfig({ segmentSeconds: Number(event.target.value) })} />
                    <em>giây</em>
                  </span>
                </label>
              )}
              <label>
                <span>Seed</span>
                <input type="number" min="0" max="4294967295" step="1" value={config.seed} onChange={(event) => updateConfig({ seed: Number(event.target.value) })} />
              </label>
              <label>
                <span>Ảnh trống</span>
                <span className="dataset-suffix-input">
                  <input type="number" min="0" max="100" step="1" value={config.negativeRatio} aria-invalid={!negativeValid} onChange={(event) => updateConfig({ negativeRatio: Number(event.target.value) })} />
                  <em>%</em>
                </span>
              </label>
            </div>
          </details>
        </div>

        <section className="panel dataset-summary" aria-live="polite">
          <header className="dataset-summary-heading">
            <div>
              <strong className="dataset-total">{report ? included.toLocaleString("vi-VN") : "—"}</strong>
              <span>ảnh sẽ xuất{report ? ` · ${report.annotation_count.toLocaleString("vi-VN")} box` : ""}</span>
            </div>
            <button type="button" className="dataset-icon-button" aria-label="Tính lại" title="Tính lại" disabled={busy !== null} onClick={() => setRefreshToken((value) => value + 1)}>
              {busy === "validate" ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}
            </button>
          </header>

          {report && (
            <>
              <div className="dataset-split-bar" aria-hidden="true">
                {SPLITS.map((split) => included > 0 && report.split_counts[split] > 0 && (
                  <span key={split} className={`split-${split}`} style={{ flexGrow: report.split_counts[split] }} />
                ))}
              </div>
              <div className="dataset-split-legend">
                {SPLITS.map((split) => (
                  <div key={split}><i className={`split-${split}`} /><span>{SPLIT_LABELS[split]}</span><strong>{report.split_counts[split].toLocaleString("vi-VN")}</strong></div>
                ))}
              </div>

              <div className="dataset-class-list">
                {report.class_distribution.map((item) => (
                  <div key={item.class_id}><span>{item.name}</span><strong>{item.box_count.toLocaleString("vi-VN")}</strong></div>
                ))}
                <div><span>Ảnh trống</span><strong>{report.reviewed_negative_count.toLocaleString("vi-VN")}</strong></div>
              </div>

              {excluded.length > 0 && (
                <div className="dataset-excluded">
                  <h3>Không xuất</h3>
                  {excluded.map((item) => (
                    item.filter && onOpenLabelFilter ? (
                      <button
                        type="button"
                        key={item.label}
                        className="dataset-excluded-link"
                        onClick={() => onOpenLabelFilter(item.filter!)}
                      >
                        <strong>{item.count.toLocaleString("vi-VN")}</strong>
                        <span>{item.label}</span>
                        <ArrowUpRight size={12} aria-hidden="true" />
                      </button>
                    ) : (
                      <div key={item.label}><strong>{item.count.toLocaleString("vi-VN")}</strong><span>{item.label}</span></div>
                    )
                  ))}
                </div>
              )}
              {report.errors.length > 0 && <ul className="dataset-findings errors">{report.errors.map((item, index) => <li key={`${index}-${item}`}><AlertCircle size={13} />{item}</li>)}</ul>}
              {report.warnings.length > 0 && (
                <details className="dataset-warnings">
                  <summary><ChevronDown size={13} /> {report.warnings.length} cảnh báo</summary>
                  <ul className="dataset-findings warnings">{report.warnings.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul>
                </details>
              )}
            </>
          )}

          {error && <div className="dataset-message error" role="alert"><AlertCircle size={14} /><span>{error}</span></div>}

          <div className="dataset-export">
            <button type="button" className="dataset-output-button" onClick={() => void pickOutputDirectory()} title={outputDirectory || undefined}>
              <FolderOpen size={14} /><span>{outputDirectory ? shortenMiddlePath(outputDirectory) : "Chọn thư mục lưu"}</span>
            </button>
            <button type="button" className="dataset-export-button" disabled={!exportReady || included === 0} onClick={() => void exportDataset()}>
              {busy === "export" ? <LoaderCircle className="spin" size={16} /> : <Download size={16} />}
              {busy === "export" ? "Đang xuất…" : `Xuất ${included.toLocaleString("vi-VN")} ảnh`}
            </button>
          </div>

          {exported && (
            <div className="dataset-message success" role="status">
              <CheckCircle2 size={15} />
              <div className="dataset-export-result">
                <span>Đã xuất {exported.image_count.toLocaleString("vi-VN")} ảnh<small>{exported.path}</small></span>
                <div className="dataset-export-actions">
                  <button type="button" className="dataset-inline-action" onClick={() => { void openDirectory(exported.path).catch((reason) => setError(errorText(reason))); }}>
                    <FolderOpen size={12} /> Mở thư mục
                  </button>
                  <button type="button" className="dataset-inline-action" onClick={() => {
                    void copyPathToClipboard(exported.path).then((ok) => {
                      if (!ok) return;
                      setCopiedPath(true);
                      window.setTimeout(() => setCopiedPath(false), 1800);
                    });
                  }}>
                    {copiedPath ? <><Check size={12} /> Đã sao chép</> : <><Copy size={12} /> Sao chép đường dẫn</>}
                  </button>
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </section>
  );
}
