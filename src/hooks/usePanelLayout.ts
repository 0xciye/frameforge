import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

export type PanelLayout = { sourceWidth: number; settingsWidth: number; galleryHeight: number };
type ResizeKind = "source" | "settings" | "gallery";
type ResizeDrag = { kind: ResizeKind; startX: number; startY: number; initialValue: number };

const LAYOUT_STORAGE_KEY = "frameforge.extract-layout.v1";
const DEFAULT_PANEL_LAYOUT: PanelLayout = { sourceWidth: 226, settingsWidth: 320, galleryHeight: 174 };

function readPanelLayout(): PanelLayout {
  try {
    const stored = localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (!stored) return DEFAULT_PANEL_LAYOUT;
    const value = JSON.parse(stored) as Partial<PanelLayout>;
    return {
      sourceWidth: Number.isFinite(value.sourceWidth) ? Math.max(180, Math.min(360, value.sourceWidth!)) : DEFAULT_PANEL_LAYOUT.sourceWidth,
      settingsWidth: Number.isFinite(value.settingsWidth) ? Math.max(260, Math.min(440, value.settingsWidth!)) : DEFAULT_PANEL_LAYOUT.settingsWidth,
      galleryHeight: Number.isFinite(value.galleryHeight) ? Math.max(110, Math.min(300, value.galleryHeight!)) : DEFAULT_PANEL_LAYOUT.galleryHeight,
    };
  } catch {
    return DEFAULT_PANEL_LAYOUT;
  }
}

export function usePanelLayout() {
  const [panelLayout, setPanelLayout] = useState(readPanelLayout);
  const resizeDrag = useRef<ResizeDrag | null>(null);
  const sourcePanelRef = useRef<HTMLElement | null>(null);
  const settingsPanelRef = useRef<HTMLElement | null>(null);
  const galleryPanelRef = useRef<HTMLElement | null>(null);

  const sourceResizeMax = Math.min(360, window.innerWidth * (window.innerWidth <= 1240 ? 0.24 : 0.25));
  const settingsResizeMax = Math.min(440, window.innerWidth * 0.31);

  useEffect(() => {
    try {
      localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(panelLayout));
    } catch {
      // Keep the workspace usable when storage is unavailable.
    }
  }, [panelLayout]);

  useEffect(() => {
    const fitPanels = () => {
      const width = window.innerWidth;
      const sourceMax = Math.min(360, width * (width <= 1240 ? 0.24 : 0.25));
      const settingsMax = Math.min(440, width * 0.31);
      setPanelLayout((current) => {
        const sourceWidth = Math.max(180, Math.min(sourceMax, current.sourceWidth));
        const settingsWidth = Math.max(260, Math.min(settingsMax, current.settingsWidth));
        return sourceWidth === current.sourceWidth && settingsWidth === current.settingsWidth
          ? current
          : { ...current, sourceWidth, settingsWidth };
      });
    };
    window.addEventListener("resize", fitPanels);
    return () => window.removeEventListener("resize", fitPanels);
  }, []);

  function beginResize(kind: ResizeKind, event: PointerEvent<HTMLDivElement>) {
    event.preventDefault();
    const initialValue = kind === "source"
      ? sourcePanelRef.current?.getBoundingClientRect().width ?? panelLayout.sourceWidth
      : kind === "settings"
        ? settingsPanelRef.current?.getBoundingClientRect().width ?? panelLayout.settingsWidth
        : galleryPanelRef.current?.getBoundingClientRect().height ?? panelLayout.galleryHeight;
    resizeDrag.current = { kind, startX: event.clientX, startY: event.clientY, initialValue };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function moveResize(event: PointerEvent<HTMLDivElement>) {
    const drag = resizeDrag.current;
    if (!drag) return;
    if (drag.kind === "source") {
      const width = Math.max(180, Math.min(sourceResizeMax, drag.initialValue + event.clientX - drag.startX));
      setPanelLayout((current) => ({ ...current, sourceWidth: width }));
    } else if (drag.kind === "settings") {
      const width = Math.max(260, Math.min(settingsResizeMax, drag.initialValue - (event.clientX - drag.startX)));
      setPanelLayout((current) => ({ ...current, settingsWidth: width }));
    } else {
      const height = Math.max(110, Math.min(300, drag.initialValue + drag.startY - event.clientY));
      setPanelLayout((current) => ({ ...current, galleryHeight: height }));
    }
  }

  function endResize() {
    resizeDrag.current = null;
  }

  function resizeByKeyboard(kind: ResizeKind, event: KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 32 : 12;
    if (kind === "gallery" && (event.key === "ArrowUp" || event.key === "ArrowDown")) {
      event.preventDefault();
      setPanelLayout((current) => ({
        ...current,
        galleryHeight: Math.max(110, Math.min(300, current.galleryHeight + (event.key === "ArrowUp" ? step : -step))),
      }));
    } else if (kind === "source" && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      setPanelLayout((current) => ({
        ...current,
        sourceWidth: Math.max(180, Math.min(sourceResizeMax, current.sourceWidth + (event.key === "ArrowRight" ? step : -step))),
      }));
    } else if (kind === "settings" && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      setPanelLayout((current) => ({
        ...current,
        settingsWidth: Math.max(260, Math.min(settingsResizeMax, current.settingsWidth + (event.key === "ArrowLeft" ? step : -step))),
      }));
    }
  }

  function splitterValue(kind: ResizeKind) {
    if (kind === "source") return { min: 180, max: sourceResizeMax, value: Math.min(panelLayout.sourceWidth, sourceResizeMax) };
    if (kind === "settings") return { min: 260, max: settingsResizeMax, value: Math.min(panelLayout.settingsWidth, settingsResizeMax) };
    return { min: 110, max: 300, value: panelLayout.galleryHeight };
  }

  function splitterProps(kind: ResizeKind, label: string) {
    const limits = splitterValue(kind);
    return {
      role: "separator" as const,
      "aria-orientation": kind === "gallery" ? "horizontal" as const : "vertical" as const,
      "aria-label": label,
      "aria-valuemin": Math.round(limits.min),
      "aria-valuemax": Math.round(limits.max),
      "aria-valuenow": Math.round(limits.value),
      tabIndex: 0,
      onPointerDown: (event: PointerEvent<HTMLDivElement>) => beginResize(kind, event),
      onPointerMove: moveResize,
      onPointerUp: endResize,
      onPointerCancel: endResize,
      onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => resizeByKeyboard(kind, event),
      title: "Kéo hoặc dùng phím mũi tên để chỉnh panel",
    };
  }

  return { panelLayout, sourcePanelRef, settingsPanelRef, galleryPanelRef, splitterProps };
}
