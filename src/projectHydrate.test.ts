import { describe, expect, it } from "vitest";
import { hydrateLoadedProject } from "./projectHydrate";
import { DEFAULT_OPTIONS, type ProjectState } from "./workspaceTypes";

describe("hydrateLoadedProject (T9)", () => {
  it("passes non-compact projects through unchanged", () => {
    const full: ProjectState = {
      id: "p1",
      name: "Plain",
      settings_version: 1,
      settings: DEFAULT_OPTIONS,
      class_names: ["head"],
      sources: [],
      images: [
        {
          path: "C:\\data\\a.png",
          source_path: "C:\\data\\a.png",
          width: 640,
          height: 640,
          status: "ready",
          annotations: [],
          negative_candidates: [],
          inference_attempts: [],
        },
      ],
    };
    expect(hydrateLoadedProject(full)).toBe(full);
  });

  it("losslessly reconstructs compact-v1 images and compact/full sources", () => {
    const compact = {
      id: "p2",
      name: "Valorant",
      settings_version: 1,
      settings_migrated: false,
      settings: DEFAULT_OPTIONS,
      class_names: ["head", "body"],
      wire_format: "compact-v1",
      path_prefixes: ["C:\\Users\\CiyE\\Desktop\\dataset\\valorant\\"],
      source_ids: ["labelme:valorant:20260728_201"],
      source_paths: ["C:\\Videos\\match.mp4"],
      images: [
        { d: 0, f: "img_001.png", w: 640, h: 640, sid: 0 },
        {
          d: 0,
          f: "frame_042.png",
          sp: 0,
          frame_index: 42,
          timestamp_seconds: 1.4,
          sharpness_score: 215.5,
          w: 320,
          h: 320,
          status: "reviewed",
          annotations: [
            {
              id: "a1",
              class_id: 0,
              x_min: 10,
              y_min: 12,
              x_max: 50,
              y_max: 60,
              source: "manual" as const,
              review_status: "reviewed" as const,
            },
          ],
        },
      ],
      sources: [
        [0, 671062] as [number, number],
        {
          path: "C:\\Videos\\match.mp4",
          name: "match.mp4",
          kind: "video" as const,
          width: 1920,
          height: 1080,
          fps: 60,
          frame_count: 3600,
          duration_seconds: 60,
          size_bytes: 50000000,
        },
      ],
    };

    const hydrated = hydrateLoadedProject(compact);
    expect("wire_format" in hydrated).toBe(false);
    expect(hydrated.images).toHaveLength(2);
    expect(hydrated.images[0]).toEqual({
      path: "C:\\Users\\CiyE\\Desktop\\dataset\\valorant\\img_001.png",
      source_path: "C:\\Users\\CiyE\\Desktop\\dataset\\valorant\\img_001.png",
      source_id: "labelme:valorant:20260728_201",
      width: 640,
      height: 640,
      status: "ready",
      annotations: [],
      negative_candidates: [],
      inference_attempts: [],
    });
    expect(hydrated.images[1].source_path).toBe("C:\\Videos\\match.mp4");
    expect(hydrated.images[1].status).toBe("reviewed");
    expect(hydrated.images[1].frame_index).toBe(42);
    expect(hydrated.images[1].annotations).toHaveLength(1);
    expect(hydrated.images[1].annotations?.[0].confidence).toBeNull();

    expect(hydrated.sources).toHaveLength(2);
    expect(hydrated.sources[0]).toEqual({
      path: "C:\\Users\\CiyE\\Desktop\\dataset\\valorant\\img_001.png",
      name: "img_001.png",
      kind: "image",
      width: 640,
      height: 640,
      fps: null,
      frame_count: 1,
      duration_seconds: 0,
      size_bytes: 671062,
    });
    expect(hydrated.sources[1].kind).toBe("video");
  });
});
