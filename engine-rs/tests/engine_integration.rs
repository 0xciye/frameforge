use std::fs;
use std::path::Path;

use frameforge_engine::handle_request;
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use tempfile::TempDir;

fn req(command: &str, arguments: Value) -> Value {
    handle_request(
        json!({ "id": "t1", "command": command, "arguments": arguments }),
        None,
    )
}

fn write_test_png(path: &Path, w: u32, h: u32, seed: u8) {
    let mut img = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = (((x * 17 + y * 31) as u32 + seed as u32 * 53) % 256) as u8;
            let checker = if ((x / 8) + (y / 8)) % 2 == 0 {
                220u8
            } else {
                30u8
            };
            img.put_pixel(x, y, Rgb([v, checker, v.wrapping_add(seed)]));
        }
    }
    img.save(path).unwrap();
}

#[test]
fn health_and_protocol_errors() {
    let h = req("health", json!({}));
    assert_eq!(h["ok"], true);
    assert_eq!(h["data"]["status"], "ok");
    assert_eq!(h["data"]["runtime"], "rust");

    let bad = req("does_not_exist", json!({}));
    assert_eq!(bad["ok"], false);
    assert_eq!(bad["error"]["code"], "unknown_command");

    let non_obj = handle_request(json!(123), None);
    assert_eq!(non_obj["ok"], false);
    assert_eq!(non_obj["error"]["code"], "invalid_request");
}

#[test]
fn full_project_extract_label_sidecar_dataset_pipeline() {
    let dir = TempDir::new().unwrap();
    let src1 = dir.path().join("src1.png");
    let src2 = dir.path().join("src2.png");
    write_test_png(&src1, 640, 480, 1);
    write_test_png(&src2, 640, 480, 99);

    // 1. Inspect sources
    let insp = req(
        "inspect_sources",
        json!({ "paths": [src1.to_string_lossy(), src2.to_string_lossy()] }),
    );
    assert_eq!(insp["ok"], true, "{insp}");
    assert_eq!(insp["data"]["sources"].as_array().unwrap().len(), 2);

    // 2. Preview frame (lossless + fingerprint) and center crop
    let prev = req(
        "preview_frame",
        json!({ "path": src1.to_string_lossy(), "frame_index": 0, "lossless": true }),
    );
    assert_eq!(prev["ok"], true, "{prev}");
    assert!(
        prev["data"]["data_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
    assert_eq!(
        prev["data"]["image_fingerprint"].as_str().unwrap().len(),
        64
    );

    let crop_prev = req(
        "preview_center_crop",
        json!({ "path": src1.to_string_lossy(), "frame_index": 0, "width": 320, "height": 320 }),
    );
    assert_eq!(crop_prev["ok"], true, "{crop_prev}");
    assert_eq!(crop_prev["data"]["crop_rect"]["x"], 160);
    assert_eq!(crop_prev["data"]["crop_rect"]["y"], 80);

    // 3. Extract frames (center crop)
    let out_dir = dir.path().join("frames");
    let ext = req(
        "extract_frames",
        json!({
            "paths": [src1.to_string_lossy(), src2.to_string_lossy()],
            "output_dir": out_dir.to_string_lossy(),
            "options": {
                "crop_mode": "center",
                "output_width": 320,
                "output_height": 320,
                "image_format": "png",
                "filter_blurry": false,
                "filter_duplicates": false
            }
        }),
    );
    assert_eq!(ext["ok"], true, "{ext}");
    assert_eq!(ext["data"]["exported_images"], 2);
    let extracted_images = ext["data"]["images"].as_array().unwrap();
    let img0_path = extracted_images[0]["path"].as_str().unwrap().to_string();
    let img1_path = extracted_images[1]["path"].as_str().unwrap().to_string();

    // 4. Create project, save extracted images, set classes
    let proj_path = dir.path().join("demo.ffproj");
    let created = req(
        "create_project",
        json!({ "path": proj_path.to_string_lossy(), "name": "Dự án thử nghiệm" }),
    );
    assert_eq!(created["ok"], true, "{created}");

    let mut project = req(
        "load_project",
        json!({ "path": proj_path.to_string_lossy() }),
    )["data"]
        .clone();
    project["images"] = json!([
        {
            "path": img0_path,
            "source_path": src1.to_string_lossy(),
            "source_id": "src-a",
            "frame_index": 0,
            "width": 320,
            "height": 320,
            "status": "ready",
            "annotations": [],
            "negative_candidates": []
        },
        {
            "path": img1_path,
            "source_path": src2.to_string_lossy(),
            "source_id": "src-b",
            "frame_index": 0,
            "width": 320,
            "height": 320,
            "status": "reviewed",
            "annotations": [],
            "negative_candidates": []
        }
    ]);
    let saved = req(
        "save_project",
        json!({ "path": proj_path.to_string_lossy(), "project": project }),
    );
    assert_eq!(saved["ok"], true, "{saved}");

    let set_cls = req(
        "set_project_classes",
        json!({ "path": proj_path.to_string_lossy(), "class_names": ["head", "body"] }),
    );
    assert_eq!(set_cls["ok"], true, "{set_cls}");

    // 5. Save manual annotation -> sidecar JSON written automatically
    let prev0 = req(
        "preview_frame",
        json!({ "path": img0_path, "frame_index": 0, "lossless": true }),
    );
    let fp0 = prev0["data"]["image_fingerprint"]
        .as_str()
        .unwrap()
        .to_string();
    let save_ann = req(
        "save_annotations",
        json!({
            "path": proj_path.to_string_lossy(),
            "image_path": img0_path,
            "status": "reviewed",
            "image_fingerprint": fp0,
            "annotations": [{
                "class_id": 0,
                "x_min": 40.0,
                "y_min": 50.0,
                "x_max": 120.0,
                "y_max": 160.0,
                "source": "manual",
                "review_status": "reviewed"
            }]
        }),
    );
    assert_eq!(save_ann["ok"], true, "{save_ann}");
    let sidecar_path = Path::new(&img0_path).with_extension("json");
    assert!(sidecar_path.is_file(), "LabelMe JSON sidecar must exist");
    let sidecar_json: Value =
        serde_json::from_str(&fs::read_to_string(&sidecar_path).unwrap()).unwrap();
    assert_eq!(sidecar_json["shapes"].as_array().unwrap().len(), 1);
    assert_eq!(sidecar_json["shapes"][0]["label"], "head");

    // 6. Validate and export YOLO dataset
    let val = req(
        "validate_dataset",
        json!({
            "path": proj_path.to_string_lossy(),
            "split_mode": "source",
            "train_ratio": 0.5,
            "val_ratio": 0.5,
            "test_ratio": 0.0,
            "seed": 42,
            "negative_ratio": 1.0
        }),
    );
    assert_eq!(val["ok"], true, "{val}");
    assert_eq!(val["data"]["valid"], true, "{val}");
    assert_eq!(val["data"]["included_image_count"], 2);

    let export_dir = dir.path().join("exports");
    fs::create_dir_all(&export_dir).unwrap();
    let exp = req(
        "export_yolo_dataset",
        json!({
            "path": proj_path.to_string_lossy(),
            "output_dir": export_dir.to_string_lossy(),
            "split_mode": "source",
            "train_ratio": 0.5,
            "val_ratio": 0.5,
            "test_ratio": 0.0,
            "seed": 42,
            "negative_ratio": 1.0
        }),
    );
    assert_eq!(exp["ok"], true, "{exp}");
    let data_yaml = Path::new(exp["data"]["data_yaml"].as_str().unwrap());
    assert!(data_yaml.is_file());
    let yaml_text = fs::read_to_string(data_yaml).unwrap();
    assert!(yaml_text.contains("head"));
    assert!(yaml_text.contains("body"));

    // 7. Cleanup scan
    let clean = req(
        "find_similar_images",
        json!({
            "path": proj_path.to_string_lossy(),
            "filter_duplicates": true,
            "similarity_threshold": 5,
            "filter_blurry": true,
            "blur_threshold": 60
        }),
    );
    assert_eq!(clean["ok"], true, "{clean}");
    assert_eq!(clean["data"]["scanned_images"], 2);

    // 8. Inference capabilities
    let caps = req("inference_capabilities", json!({}));
    assert_eq!(caps["ok"], true, "{caps}");
    assert!(caps["data"]["providers"].is_array());
}

#[test]
fn validate_dataset_cache_refreshes_when_image_changes() {
    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("sample.png");
    write_test_png(&img_path, 320, 320, 7);
    let img_str = dunce::canonicalize(&img_path)
        .unwrap()
        .to_string_lossy()
        .into_owned();

    let proj_path = dir.path().join("cache_test.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();
    assert_eq!(
        req(
            "create_project",
            json!({ "path": proj_str, "name": "CacheTest" })
        )["ok"],
        true
    );
    assert_eq!(
        req(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head"] })
        )["ok"],
        true
    );
    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = json!([{
        "path": img_str,
        "source_path": img_str,
        "source_id": "s1",
        "frame_index": 0,
        "width": 320,
        "height": 320,
        "status": "reviewed",
        "annotations": [{
            "class_id": 0,
            "x_min": 20.0,
            "y_min": 20.0,
            "x_max": 100.0,
            "y_max": 100.0,
            "source": "manual",
            "review_status": "reviewed"
        }],
        "negative_candidates": []
    }]);
    assert_eq!(
        req(
            "save_project",
            json!({ "path": proj_str, "project": project })
        )["ok"],
        true
    );

    let first = req("validate_dataset", json!({ "path": proj_str }));
    assert_eq!(first["ok"], true, "{first}");
    assert_eq!(first["data"]["valid"], true);

    let second = req("validate_dataset", json!({ "path": proj_str }));
    assert_eq!(second["ok"], true, "{second}");
    assert_eq!(second["data"], first["data"]);

    // Overwrite the image with different dimensions -> cache must invalidate and report mismatch.
    write_test_png(&img_path, 256, 256, 42);
    let after_change = req("validate_dataset", json!({ "path": proj_str }));
    assert_eq!(after_change["ok"], true, "{after_change}");
    assert_eq!(after_change["data"]["valid"], false);
    let errs = after_change["data"]["errors"].as_array().unwrap();
    assert!(
        errs.iter()
            .any(|e| e.as_str().unwrap_or("").contains("Kích thước ảnh đã đổi")),
        "Expected dimension change error, got: {errs:?}"
    );
}

#[test]
fn preview_frame_lossless_png_returns_exact_source_bytes() {
    use base64::Engine as _;

    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("passthrough.png");
    write_test_png(&img_path, 160, 120, 19);
    let raw_bytes = fs::read(&img_path).unwrap();

    let res = req(
        "preview_frame",
        json!({
            "path": img_path.to_string_lossy(),
            "frame_index": 0,
            "max_edge": 1600,
            "lossless": true
        }),
    );
    assert_eq!(res["ok"], true, "{res}");
    assert_eq!(res["data"]["width"], 160);
    assert_eq!(res["data"]["height"], 120);
    assert_eq!(res["data"]["source_width"], 160);
    assert_eq!(res["data"]["source_height"], 120);
    assert!(res["data"]["image_fingerprint"].as_str().unwrap().len() == 64);

    let data_url = res["data"]["data_url"].as_str().unwrap();
    let b64 = data_url
        .strip_prefix("data:image/png;base64,")
        .expect("expected PNG data URL");
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .unwrap();
    assert_eq!(decoded, raw_bytes);
}

#[test]
fn load_project_compact_wire_reconstructs_losslessly() {
    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("frame_001.png");
    write_test_png(&img_path, 320, 240, 11);
    let img_str = dunce::canonicalize(&img_path)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let file_size = fs::metadata(&img_path).unwrap().len() as i64;

    let proj_path = dir.path().join("compact_test.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();
    assert_eq!(
        req(
            "create_project",
            json!({ "path": proj_str, "name": "CompactTest" })
        )["ok"],
        true
    );
    assert_eq!(
        req(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head"] })
        )["ok"],
        true
    );

    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["sources"] = json!([{
        "path": img_str,
        "name": "frame_001.png",
        "kind": "image",
        "width": 320,
        "height": 240,
        "fps": null,
        "frame_count": 1,
        "duration_seconds": 0,
        "size_bytes": file_size
    }]);
    project["images"] = json!([{
        "path": img_str,
        "source_path": img_str,
        "source_id": "src-cluster-1",
        "width": 320,
        "height": 240,
        "status": "ready",
        "annotations": [],
        "negative_candidates": []
    }]);
    assert_eq!(
        req(
            "save_project",
            json!({ "path": proj_str, "project": project })
        )["ok"],
        true
    );

    let full = req("load_project", json!({ "path": proj_str }));
    let compact = req("load_project", json!({ "path": proj_str, "compact": true }));
    assert_eq!(full["ok"], true, "{full}");
    assert_eq!(compact["ok"], true, "{compact}");
    assert_eq!(compact["data"]["wire_format"], "compact-v1");
    assert_eq!(compact["data"]["sources"][0], json!([0, file_size]));
    assert!(compact["data"]["images"][0].get("annotations").is_none());
    assert!(compact["data"]["images"][0].get("source_path").is_none());

    let prefix = compact["data"]["path_prefixes"][0].as_str().unwrap();
    let fname = compact["data"]["images"][0]["f"].as_str().unwrap();
    assert_eq!(format!("{prefix}{fname}"), img_str);
    assert_eq!(
        compact["data"]["source_ids"]
            [compact["data"]["images"][0]["sid"].as_u64().unwrap() as usize],
        "src-cluster-1"
    );
}
