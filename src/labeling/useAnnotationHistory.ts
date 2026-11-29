import { useCallback, useRef } from "react";
import { copyAnnotations, type Annotation, type History, type Snapshot } from "./types";

const MAX_HISTORY_ENTRIES = 100;

export function useAnnotationHistory() {
  const histories = useRef(new Map<string, History>());

  const push = useCallback((path: string, annotations: Annotation[], status: "ready" | "reviewed") => {
    const history = histories.current.get(path) ?? { past: [], future: [] };
    history.past.push({ annotations: copyAnnotations(annotations), status });
    if (history.past.length > MAX_HISTORY_ENTRIES) history.past.shift();
    history.future = [];
    histories.current.set(path, history);
  }, []);

  const popUndo = useCallback((path: string, currentAnnotations: Annotation[], currentStatus: "ready" | "reviewed"): Snapshot | null => {
    const history = histories.current.get(path);
    const snapshot = history?.past.pop();
    if (!history || !snapshot) return null;
    history.future.push({ annotations: copyAnnotations(currentAnnotations), status: currentStatus });
    histories.current.set(path, history);
    return snapshot;
  }, []);

  const popRedo = useCallback((path: string, currentAnnotations: Annotation[], currentStatus: "ready" | "reviewed"): Snapshot | null => {
    const history = histories.current.get(path);
    const snapshot = history?.future.pop();
    if (!history || !snapshot) return null;
    history.past.push({ annotations: copyAnnotations(currentAnnotations), status: currentStatus });
    histories.current.set(path, history);
    return snapshot;
  }, []);

  const deleteForPath = useCallback((path: string) => {
    histories.current.delete(path);
  }, []);

  const clearAll = useCallback(() => {
    histories.current.clear();
  }, []);

  const get = useCallback((path: string | undefined) => (path ? histories.current.get(path) : undefined), []);

  return { push, popUndo, popRedo, deleteForPath, clearAll, get };
}
