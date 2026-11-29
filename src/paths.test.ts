import { describe, expect, it } from "vitest";
import { shortenMiddlePath, shortenMiddleText } from "./paths";

describe("shortenMiddlePath", () => {
  it("returns short paths unchanged", () => {
    expect(shortenMiddlePath("C:\\datasets\\out", 42)).toBe("C:\\datasets\\out");
  });

  it("preserves Windows drive prefix and trailing folders without RTL flipping", () => {
    const shortened = shortenMiddlePath("C:\\Users\\CiyE\\Documents\\projects\\frameforge\\exports\\dataset_v1", 36);
    expect(shortened).toBe("C:\\…\\exports\\dataset_v1");
    expect(shortened.startsWith("C:\\")).toBe(true);
  });

  it("falls back to keeping the last segment when two trailing segments exceed maxLength", () => {
    const shortened = shortenMiddlePath("C:\\Users\\CiyE\\very_long_intermediate_folder_name\\final_out", 24);
    expect(shortened).toBe("C:\\…\\final_out");
  });

  it("preserves POSIX leading slash", () => {
    const shortened = shortenMiddlePath("/Users/alice/Documents/frameforge/datasets/run_01", 30);
    expect(shortened).toBe("/…/datasets/run_01");
  });

  it("shortens a single very long segment from the middle", () => {
    const shortened = shortenMiddlePath("C:\\a_single_extremely_long_folder_name_that_exceeds_limit", 24);
    expect(shortened.length).toBeLessThanOrEqual(24);
    expect(shortened).toContain("…");
    expect(shortened.endsWith("limit")).toBe(true);
  });
});

describe("shortenMiddleText", () => {
  it("keeps trailing frame index visible in long filenames", () => {
    const name = "train_crop_20260728_201224_932_000088.png";
    const shortened = shortenMiddleText(name, 26);
    expect(shortened.length).toBeLessThanOrEqual(26);
    expect(shortened.startsWith("train_crop")).toBe(true);
    expect(shortened.endsWith("000088.png")).toBe(true);
  });
});
