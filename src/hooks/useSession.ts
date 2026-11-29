import { useEffect, useRef, useState, type Dispatch, type MutableRefObject, type SetStateAction } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { confirm } from "@tauri-apps/plugin-dialog";
import { engineRequest } from "../engine";
import {
  DEFAULT_OPTIONS,
  PROJECT_SETTINGS_VERSION,
  forgetProject,
  lastProject,
  rememberProject,
  type EngineStatus,
  type ExtractionOptions,
  type ProjectState,
  type SessionSnapshot,
  type WorkspaceTab,
} from "../workspaceTypes";

type UseSessionArgs = {
  setEngineStatus: Dispatch<SetStateAction<EngineStatus>>;
  project: ProjectState;
  setProject: Dispatch<SetStateAction<ProjectState>>;
  projectPath: string | null;
  setProjectPath: Dispatch<SetStateAction<string | null>>;
  dirty: boolean;
  setDirty: Dispatch<SetStateAction<boolean>>;
  options: ExtractionOptions;
  setOptions: Dispatch<SetStateAction<ExtractionOptions>>;
  selectedPaths: string[];
  setSelectedPaths: Dispatch<SetStateAction<string[]>>;
  selectedPath: string | null;
  setSelectedPath: Dispatch<SetStateAction<string | null>>;
  frameIndex: number;
  setFrameIndex: Dispatch<SetStateAction<number>>;
  outputDirectory: string;
  setOutputDirectory: Dispatch<SetStateAction<string>>;
  activeTab: WorkspaceTab;
  setActiveTab: Dispatch<SetStateAction<WorkspaceTab>>;
  setRecentProjects: Dispatch<SetStateAction<string[]>>;
  setGalleryThumbnails: Dispatch<SetStateAction<Record<string, string>>>;
  annotationSaveFailed: MutableRefObject<boolean>;
  backgroundTaskRef: MutableRefObject<boolean>;
  serializeProjectWrite: <T>(operation: () => Promise<T>) => Promise<T>;
  openProjectPath: (path: string) => Promise<void>;
  setError: (value: string | null) => void;
};

export function sessionSaveDebounceMs(imageCount: number, light: boolean): number {
  if (light || imageCount < 2000) return 900;
  if (imageCount < 10000) return 2500;
  return 5000;
}

// Debounce restarts on every change; cap the wait so continuous edits still get a snapshot.
export const SESSION_SAVE_MAX_WAIT_MS = 15000;

export function sessionSaveDelayMs(debounceMs: number, pendingSince: number, now: number): number {
  return Math.max(0, Math.min(debounceMs, pendingSince + SESSION_SAVE_MAX_WAIT_MS - now));
}

export function useSession({
  setEngineStatus,
  project,
  setProject,
  projectPath,
  setProjectPath,
  dirty,
  setDirty,
  options,
  setOptions,
  selectedPaths,
  setSelectedPaths,
  selectedPath,
  setSelectedPath,
  frameIndex,
  setFrameIndex,
  outputDirectory,
  setOutputDirectory,
  activeTab,
  setActiveTab,
  setRecentProjects,
  setGalleryThumbnails,
  annotationSaveFailed,
  backgroundTaskRef,
  serializeProjectWrite,
  openProjectPath,
  setError,
}: UseSessionArgs) {
  const [sessionReady, setSessionReady] = useState(false);
  const sessionSaveErrorShown = useRef(false);
  const sessionSavePendingSince = useRef<number | null>(null);
  const openProjectPathRef = useRef(openProjectPath);
  openProjectPathRef.current = openProjectPath;

  useEffect(() => {
    let alive = true;
    let interacted = false;
    const noteInteraction = () => { interacted = true; };
    window.addEventListener("pointerdown", noteInteraction, true);
    window.addEventListener("keydown", noteInteraction, true);
    if (!isTauri()) {
      setEngineStatus("error");
      setSessionReady(true);
      return () => {
        alive = false;
        window.removeEventListener("pointerdown", noteInteraction, true);
        window.removeEventListener("keydown", noteInteraction, true);
      };
    }
    void (async () => {
      let engineReady = false;
      try {
        await engineRequest<{ status: string }>("health", {});
        if (!alive) return;
        engineReady = true;
        setEngineStatus("ready");
        const snapshot = await engineRequest<SessionSnapshot>("load_session", {});
        if (!alive || interacted) return;
        const snapshotHasWork = Boolean(snapshot.available && snapshot.project && snapshot.session && (
          typeof snapshot.session.project_path === "string"
          || snapshot.project.images.length
          || snapshot.project.sources.length
        ));
        if (!snapshotHasWork) {
          const previous = lastProject();
          if (previous) {
            try {
              await openProjectPathRef.current(previous);
            } catch {
              // The last project moved or was deleted: prune it and start empty.
              setRecentProjects(forgetProject(previous));
            }
          }
          return;
        }
        if (!snapshot.project || !snapshot.session) return;
        if (snapshot.session.light === true && typeof snapshot.session.project_path === "string") {
          if (snapshot.original_project_exists) {
            await openProjectPathRef.current(snapshot.session.project_path);
            if (typeof snapshot.session.output_directory === "string") setOutputDirectory(snapshot.session.output_directory);
          }
          return;
        }

        const settingsMigrated = snapshot.project.settings_migrated === true;
        const restoredProject = {
          ...snapshot.project,
          settings_version: PROJECT_SETTINGS_VERSION,
          settings_migrated: false,
          settings: { ...DEFAULT_OPTIONS, ...(snapshot.project.settings as Partial<ExtractionOptions>) },
        };
        const sourcePaths = new Set(restoredProject.sources.map((source) => source.path));
        const requestedSelectedPaths = snapshot.session.selected_paths;
        const restoredSelectedPaths = Array.isArray(requestedSelectedPaths)
          ? requestedSelectedPaths.filter((path): path is string => typeof path === "string" && sourcePaths.has(path))
          : restoredProject.sources.map((source) => source.path);
        const requestedSelectedPath = snapshot.session.selected_path;
        const restoredSelectedPath = typeof requestedSelectedPath === "string" && sourcePaths.has(requestedSelectedPath)
          ? requestedSelectedPath
          : restoredProject.sources[0]?.path ?? null;
        const selectedSource = restoredProject.sources.find((source) => source.path === restoredSelectedPath);
        const requestedFrame = snapshot.session.frame_index;
        const restoredFrame = typeof requestedFrame === "number" && Number.isFinite(requestedFrame)
          ? Math.max(0, Math.min(selectedSource?.frame_count ? selectedSource.frame_count - 1 : Number.MAX_SAFE_INTEGER, Math.floor(requestedFrame)))
          : 0;
        const requestedProjectPath = snapshot.session.project_path;
        const originalIsSafeToResume = snapshot.original_project_exists === true
          && snapshot.original_project_unchanged === true
          && typeof requestedProjectPath === "string";

        setProject(restoredProject);
        setOptions({ ...DEFAULT_OPTIONS, ...restoredProject.settings });
        setProjectPath(originalIsSafeToResume ? requestedProjectPath : null);
        setDirty(snapshot.session.dirty === true || !originalIsSafeToResume || settingsMigrated);
        setSelectedPaths(restoredSelectedPaths);
        setSelectedPath(restoredSelectedPath);
        setFrameIndex(restoredFrame);
        setOutputDirectory(typeof snapshot.session.output_directory === "string" ? snapshot.session.output_directory : "");
        setActiveTab("extract");
        if (originalIsSafeToResume) setRecentProjects(rememberProject(requestedProjectPath));
        setGalleryThumbnails({});
        annotationSaveFailed.current = false;
      } catch (reason) {
        if (alive && engineReady && !interacted) {
          setError(`Không khôi phục được phiên trước. Mở dự án thủ công để tiếp tục. ${String(reason)}`);
        }
        if (alive && !engineReady) setEngineStatus("error");
      } finally {
        if (alive) setSessionReady(true);
      }
    })();
    return () => {
      alive = false;
      window.removeEventListener("pointerdown", noteInteraction, true);
      window.removeEventListener("keydown", noteInteraction, true);
    };
  }, []);

  useEffect(() => {
    if (!sessionReady || !isTauri()) return;
    const hasSessionState = Boolean(
      projectPath
      || project.sources.length
      || project.images.length
      || outputDirectory
      || JSON.stringify(options) !== JSON.stringify(DEFAULT_OPTIONS),
    );
    if (!hasSessionState) return;
    const light = Boolean(projectPath && !dirty);
    const now = Date.now();
    sessionSavePendingSince.current ??= now;
    const delayMs = sessionSaveDelayMs(sessionSaveDebounceMs(project.images.length, light), sessionSavePendingSince.current, now);
    const timer = window.setTimeout(() => {
      sessionSavePendingSince.current = null;
      // A saved project without unsaved changes is its own state: send no images.
      void serializeProjectWrite(() => engineRequest("save_session", {
        project: light ? { ...project, images: [], sources: [], settings: options } : { ...project, settings: options },
        session: {
          light,
          project_path: projectPath,
          selected_paths: selectedPaths,
          selected_path: selectedPath,
          frame_index: frameIndex,
          output_directory: outputDirectory,
          active_tab: activeTab,
          dirty,
        },
      })).then(() => {
        sessionSaveErrorShown.current = false;
      }).catch((reason) => {
        if (!sessionSaveErrorShown.current) {
          setError(`Không lưu được bản khôi phục phiên: ${String(reason)}`);
          sessionSaveErrorShown.current = true;
        }
      });
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [sessionReady, project, projectPath, selectedPaths, selectedPath, frameIndex, outputDirectory, activeTab, dirty, options, serializeProjectWrite, setError]);

  useEffect(() => {
    if (!isTauri()) return;
    let active = true;
    let dispose: (() => void) | undefined;
    void getCurrentWindow().onCloseRequested(async (event) => {
      if (!backgroundTaskRef.current) return;
      const approved = await confirm(
        "Tác vụ nền đang chạy sẽ bị dừng nếu đóng ứng dụng. Bạn muốn đóng?",
        { title: "Đóng FrameForge", kind: "warning", okLabel: "Đóng", cancelLabel: "Ở lại" },
      );
      if (!approved) event.preventDefault();
    }).then((unlisten) => {
      if (active) dispose = unlisten;
      else unlisten();
    }).catch(() => undefined);
    return () => { active = false; dispose?.(); };
  }, [backgroundTaskRef]);
}
