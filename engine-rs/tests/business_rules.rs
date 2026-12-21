use std::collections::HashMap;
use std::fs;
use std::path::Path;

use frameforge_engine::handle_request;
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use tempfile::TempDir;

fn req(command: &str, arguments: Value) -> Value {
    handle_request(
        json!({ "id": "t-biz", "command": command, "arguments": arguments }),
        None,
    )
}

fn write_distinct_png(path: &Path, w: u32, h: u32, seed: u32) {
    let mut img = RgbImage::new(w, h);
    let band = (seed % 7) + 1;
    for y in 0..h {
        for x in 0..w {
            let rx = ((x.wrapping_mul(band * 13 + 5) ^ y.wrapping_mul(seed * 7 + 3)) % 256) as u8;
            let gy = (((x / (band + 1)) + (y / (band + 2)) + seed * 3) % 2 * 200 + 25) as u8;
            let bz = ((x.wrapping_add(y.wrapping_mul(band)) + seed * 41) % 256) as u8;
            img.put_pixel(x, y, Rgb([rx, gy, bz]));
        }
    }
    img.save(path).unwrap();
}

fn canon_str(path: &Path) -> String {
    dunce::canonicalize(path)
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

fn fingerprint(path: &str) -> String {
    frameforge_engine::util::sha256_bytes(&fs::read(path).unwrap())
}

fn make_box_image(path: &str, source_id: &str, frame_index: i64, x_min: f64, x_max: f64) -> Value {
    json!({
        "path": path,
        "source_path": path,
        "source_id": source_id,
        "frame_index": frame_index,
        "width": 128,
        "height": 128,
        "status": "reviewed",
        "annotations": [{
            "class_id": 0,
            "x_min": x_min,
            "y_min": 16.0,
            "x_max": x_max,
            "y_max": 80.0,
            "source": "manual",
            "review_status": "reviewed"
        }],
        "negative_candidates": []
    })
}

#[test]
fn dataset_grouped_split_prevents_source_and_duplicate_leakage() {
    let dir = TempDir::new().unwrap();
    let proj_path = dir.path().join("grouped.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();

    assert_eq!(
        req(
            "create_project",
            json!({ "path": proj_str, "name": "GroupedSplit" })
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

    let v1_a = dir.path().join("v1_a.png");
    let v1_b = dir.path().join("v1_b.png");
    let v2_dup = dir.path().join("v2_dup.png");
    let v3 = dir.path().join("v3.png");
    let v4 = dir.path().join("v4.png");
    let v5 = dir.path().join("v5.png");

    write_distinct_png(&v1_a, 128, 128, 1);
    write_distinct_png(&v1_b, 128, 128, 2);
    // Exact byte copy of v1_a under a different source_id: must stay in the same split as v1_a/v1_b.
    fs::copy(&v1_a, &v2_dup).unwrap();
    write_distinct_png(&v3, 128, 128, 3);
    write_distinct_png(&v4, 128, 128, 4);
    write_distinct_png(&v5, 128, 128, 5);

    let s_v1_a = canon_str(&v1_a);
    let s_v1_b = canon_str(&v1_b);
    let s_v2_dup = canon_str(&v2_dup);
    let s_v3 = canon_str(&v3);
    let s_v4 = canon_str(&v4);
    let s_v5 = canon_str(&v5);

    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = json!([
        make_box_image(&s_v1_a, "video_1", 0, 16.0, 64.0),
        make_box_image(&s_v1_b, "video_1", 1, 20.0, 72.0),
        make_box_image(&s_v2_dup, "video_2", 0, 16.0, 64.0),
        make_box_image(&s_v3, "video_3", 0, 10.0, 60.0),
        make_box_image(&s_v4, "video_4", 0, 24.0, 88.0),
        make_box_image(&s_v5, "video_5", 0, 32.0, 96.0),
    ]);
    assert_eq!(
        req(
            "save_project",
            json!({ "path": proj_str, "project": project })
        )["ok"],
        true
    );

    let export_dir = dir.path().join("exports");
    fs::create_dir_all(&export_dir).unwrap();
    let exp = req(
        "export_yolo_dataset",
        json!({
            "path": proj_str,
            "output_dir": export_dir.to_string_lossy(),
            "split_mode": "source",
            "train_ratio": 0.6,
            "val_ratio": 0.4,
            "test_ratio": 0.0,
            "seed": 42,
            "negative_ratio": 1.0
        }),
    );
    assert_eq!(exp["ok"], true, "{exp}");

    let manifest_path = Path::new(exp["data"]["path"].as_str().unwrap()).join("manifest.json");
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(manifest_path).unwrap()).unwrap();
    let entries = manifest["images"].as_array().unwrap();
    assert_eq!(entries.len(), 6);

    let mut split_by_path: HashMap<String, String> = HashMap::new();
    for e in entries {
        split_by_path.insert(
            e["source_image"].as_str().unwrap().to_lowercase(),
            e["split"].as_str().unwrap().to_string(),
        );
    }

    let split_v1_a = split_by_path.get(&s_v1_a.to_lowercase()).unwrap();
    let split_v1_b = split_by_path.get(&s_v1_b.to_lowercase()).unwrap();
    let split_v2_dup = split_by_path.get(&s_v2_dup.to_lowercase()).unwrap();
    assert_eq!(split_v1_a, split_v1_b, "Same video source split apart!");
    assert_eq!(
        split_v1_a, split_v2_dup,
        "Byte-identical duplicate leaked across splits!"
    );

    let splits_used: std::collections::HashSet<&String> = split_by_path.values().collect();
    assert!(
        splits_used.contains(&"train".to_string()) && splits_used.contains(&"val".to_string()),
        "Expected both train and val to be populated: {split_by_path:?}"
    );
}

#[test]
fn dataset_negative_sampling_is_seeded_and_dedups_near_duplicates() {
    let dir = TempDir::new().unwrap();
    let proj_path = dir.path().join("neg.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();

    assert_eq!(
        req(
            "create_project",
            json!({ "path": proj_str, "name": "NegSampling" })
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

    let mut images = Vec::new();
    // 8 positive reviewed images
    for i in 0..8u32 {
        let p = dir.path().join(format!("pos_{i}.png"));
        write_distinct_png(&p, 128, 128, i + 10);
        images.push(make_box_image(
            &canon_str(&p),
            &format!("pos_src_{i}"),
            0,
            16.0,
            64.0,
        ));
    }
    // 5 distinct negative reviewed images + 1 exact duplicate negative
    let mut first_neg_path = None;
    for i in 0..5u32 {
        let p = dir.path().join(format!("neg_{i}.png"));
        write_distinct_png(&p, 128, 128, i + 100);
        if i == 0 {
            first_neg_path = Some(p.clone());
        }
        let s = canon_str(&p);
        images.push(json!({
            "path": s,
            "source_path": s,
            "source_id": format!("neg_src_{i}"),
            "frame_index": 0,
            "width": 128,
            "height": 128,
            "status": "reviewed",
            "annotations": [],
            "negative_candidates": []
        }));
    }
    let dup_neg = dir.path().join("neg_dup.png");
    fs::copy(first_neg_path.unwrap(), &dup_neg).unwrap();
    let dup_s = canon_str(&dup_neg);
    images.push(json!({
        "path": dup_s,
        "source_path": dup_s,
        "source_id": "neg_src_dup",
        "frame_index": 0,
        "width": 128,
        "height": 128,
        "status": "reviewed",
        "annotations": [],
        "negative_candidates": []
    }));

    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = Value::Array(images);
    assert_eq!(
        req(
            "save_project",
            json!({ "path": proj_str, "project": project })
        )["ok"],
        true
    );

    let r1 = req(
        "validate_dataset",
        json!({ "path": proj_str, "seed": 123, "negative_ratio": 0.2 }),
    );
    let r2 = req(
        "validate_dataset",
        json!({ "path": proj_str, "seed": 123, "negative_ratio": 0.2 }),
    );
    assert_eq!(r1["ok"], true, "{r1}");
    assert_eq!(
        r1["data"], r2["data"],
        "Seeded sampling must be deterministic"
    );
    assert_eq!(r1["data"]["positive_image_count"], 8);
    assert!(
        r1["data"]["reviewed_negative_count"].as_u64().unwrap() == 1,
        "20% of 8 boxed images is at most 1 empty image: {r1}"
    );

    // The cap is relative to boxed images, and a cap above the empty images keeps them all,
    // exact duplicates included.
    let half = req(
        "validate_dataset",
        json!({ "path": proj_str, "seed": 123, "negative_ratio": 0.5 }),
    );
    assert_eq!(half["data"]["negative_sample_target_count"], 4, "{half}");
    assert_eq!(half["data"]["reviewed_negative_count"], 4, "{half}");
    assert_eq!(half["data"]["negative_ratio_actual"], 0.5, "{half}");
    let few = req(
        "validate_dataset",
        json!({ "path": proj_str, "seed": 123, "negative_ratio": 0.8 }),
    );
    assert_eq!(few["data"]["reviewed_negative_count"], 6, "{few}");
    assert_eq!(few["data"]["negative_samples_excluded_count"], 0, "{few}");

    // 0% negative ratio excludes all negatives
    let r0 = req(
        "validate_dataset",
        json!({ "path": proj_str, "seed": 123, "negative_ratio": 0.0 }),
    );
    assert_eq!(r0["ok"], true, "{r0}");
    assert_eq!(r0["data"]["reviewed_negative_count"], 0);
    assert_eq!(r0["data"]["included_image_count"], 8);

    // 100% negative ratio keeps all eligible negatives
    let r100 = req(
        "validate_dataset",
        json!({ "path": proj_str, "seed": 123, "negative_ratio": 1.0 }),
    );
    assert_eq!(r100["ok"], true, "{r100}");
    assert_eq!(r100["data"]["reviewed_negative_count"], 6);
}

#[test]
fn dataset_excludes_pending_ai_and_unconfirmed_negatives() {
    let dir = TempDir::new().unwrap();
    let proj_path = dir.path().join("pending.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();

    assert_eq!(
        req(
            "create_project",
            json!({ "path": proj_str, "name": "PendingAI" })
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

    let p_ok = dir.path().join("ok.png");
    let p_pending_ai = dir.path().join("pending_ai.png");
    let p_pending_neg = dir.path().join("pending_neg.png");
    write_distinct_png(&p_ok, 128, 128, 1);
    write_distinct_png(&p_pending_ai, 128, 128, 2);
    write_distinct_png(&p_pending_neg, 128, 128, 3);

    let s_ok = canon_str(&p_ok);
    let s_pending_ai = canon_str(&p_pending_ai);
    let s_pending_neg = canon_str(&p_pending_neg);
    let fake_sha = "a".repeat(64);

    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = json!([
        make_box_image(&s_ok, "s1", 0, 16.0, 64.0),
        {
            // Marked reviewed, but has a pending AI suggestion -> must NOT export as negative!
            "path": s_pending_ai,
            "source_path": s_pending_ai,
            "source_id": "s2",
            "frame_index": 0,
            "width": 128,
            "height": 128,
            "status": "reviewed",
            "annotations": [{
                "class_id": 0,
                "x_min": 20.0,
                "y_min": 20.0,
                "x_max": 70.0,
                "y_max": 70.0,
                "source": "ai",
                "review_status": "needs_review",
                "source_model_id": "m1",
                "checkpoint_sha256": fake_sha,
                "confidence": 0.72
            }],
            "negative_candidates": []
        },
        {
            // Empty image with an unconfirmed AI negative candidate -> must be excluded!
            "path": s_pending_neg,
            "source_path": s_pending_neg,
            "source_id": "s3",
            "frame_index": 0,
            "width": 128,
            "height": 128,
            "status": "ready",
            "annotations": [],
            "negative_candidates": [{
                "id": "cand-1",
                "image_fingerprint": "b".repeat(64),
                "source_model_id": "m1",
                "checkpoint_sha256": fake_sha,
                "review_status": "needs_review",
                "created_at": "2026-11-29T00:00:00Z"
            }]
        }
    ]);
    assert_eq!(
        req(
            "save_project",
            json!({ "path": proj_str, "project": project })
        )["ok"],
        true
    );

    let val = req(
        "validate_dataset",
        json!({ "path": proj_str, "negative_ratio": 1.0 }),
    );
    assert_eq!(val["ok"], true, "{val}");
    assert_eq!(val["data"]["included_image_count"], 1, "{val}");
    assert_eq!(val["data"]["reviewed_negative_count"], 0, "{val}");
    assert_eq!(val["data"]["pending_ai_image_excluded_count"], 1, "{val}");
    assert_eq!(val["data"]["candidate_negative_excluded_count"], 1, "{val}");
}

#[test]
fn sidecar_external_edit_wins_and_preserves_unknown_shapes() {
    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("scene.png");
    let json_path = dir.path().join("scene.json");
    write_distinct_png(&img_path, 128, 128, 9);
    let img_str = canon_str(&img_path);

    let proj_path = dir.path().join("sidecar.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();
    assert_eq!(
        req(
            "create_project",
            json!({ "path": proj_str, "name": "Sidecar" })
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
    project["images"] = json!([make_box_image(&img_str, "s1", 0, 10.0, 50.0)]);
    assert_eq!(
        req(
            "save_project",
            json!({ "path": proj_str, "project": project })
        )["ok"],
        true
    );
    assert!(json_path.is_file(), "Sidecar JSON should be created");

    // External tool edits the JSON: moves box to x=[30, 90] and adds a polygon shape.
    let mut sidecar: Value =
        serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    sidecar["shapes"] = json!([
        {
            "label": "head",
            "points": [[30.0, 16.0], [90.0, 80.0]],
            "group_id": null,
            "shape_type": "rectangle",
            "flags": {}
        },
        {
            "label": "custom_poly",
            "points": [[5.0, 5.0], [15.0, 5.0], [10.0, 15.0]],
            "group_id": null,
            "shape_type": "polygon",
            "flags": {}
        }
    ]);
    fs::write(&json_path, serde_json::to_string_pretty(&sidecar).unwrap()).unwrap();

    // load_project must sync from external JSON (external edit wins!)
    let loaded = req("load_project", json!({ "path": proj_str }));
    assert_eq!(loaded["ok"], true, "{loaded}");
    let anns = loaded["data"]["images"][0]["annotations"]
        .as_array()
        .unwrap();
    assert_eq!(anns.len(), 1);
    assert!((anns[0]["x_min"].as_f64().unwrap() - 30.0).abs() < 1e-3);
    assert!((anns[0]["x_max"].as_f64().unwrap() - 90.0).abs() < 1e-3);

    // Save a new manual box via save_annotations -> unknown polygon must stay in sidecar JSON!
    let fp = fingerprint(&img_str);
    let saved = req(
        "save_annotations",
        json!({
            "path": proj_str,
            "image_path": img_str,
            "image_fingerprint": fp,
            "status": "reviewed",
            "annotations": [{
                "class_id": 0,
                "x_min": 35.0,
                "y_min": 20.0,
                "x_max": 95.0,
                "y_max": 85.0,
                "source": "manual",
                "review_status": "reviewed"
            }]
        }),
    );
    assert_eq!(saved["ok"], true, "{saved}");

    let updated: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    let shapes = updated["shapes"].as_array().unwrap();
    assert!(
        shapes
            .iter()
            .any(|s| s["shape_type"] == "polygon" && s["label"] == "custom_poly"),
        "Unknown polygon shape must be preserved: {shapes:?}"
    );
}

#[test]
fn set_project_classes_allows_replace_before_labels_and_append_only_after() {
    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("c.png");
    write_distinct_png(&img_path, 128, 128, 4);
    let img_str = canon_str(&img_path);

    let proj_path = dir.path().join("classes.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();
    assert_eq!(
        req(
            "create_project",
            json!({ "path": proj_str, "name": "Classes" })
        )["ok"],
        true
    );

    // Before labels: free replacement allowed
    assert_eq!(
        req(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["a", "b"] })
        )["ok"],
        true
    );
    assert_eq!(
        req(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head", "body"] })
        )["ok"],
        true
    );

    // Add a labeled image
    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = json!([make_box_image(&img_str, "s1", 0, 10.0, 50.0)]);
    assert_eq!(
        req(
            "save_project",
            json!({ "path": proj_str, "project": project })
        )["ok"],
        true
    );

    // After labels: renaming existing class must fail
    let bad = req(
        "set_project_classes",
        json!({ "path": proj_str, "class_names": ["renamed", "body"] }),
    );
    assert_eq!(
        bad["ok"], false,
        "Renaming existing class after labels should fail"
    );

    // Appending a new class at the end must succeed and preserve IDs
    let ok = req(
        "set_project_classes",
        json!({ "path": proj_str, "class_names": ["head", "body", "weapon"] }),
    );
    assert_eq!(ok["ok"], true, "{ok}");
}

#[test]
fn import_onnx_rejects_untrusted_and_invalid_files_and_caps_never_claim_cpu() {
    let dir = TempDir::new().unwrap();
    let bogus = dir.path().join("bogus.onnx");
    fs::write(&bogus, b"not a valid onnx protobuf").unwrap();

    let untrusted = req(
        "import_yolo_checkpoint",
        json!({ "path": bogus.to_string_lossy(), "trust_source": false }),
    );
    assert_eq!(untrusted["ok"], false);

    let invalid = req(
        "import_yolo_checkpoint",
        json!({ "path": bogus.to_string_lossy(), "trust_source": true }),
    );
    assert_eq!(invalid["ok"], false);

    let caps = req("inference_capabilities", json!({}));
    assert_eq!(caps["ok"], true, "{caps}");
    let pref = &caps["data"]["preferred_device"];
    assert!(
        pref.is_null() || pref.as_str() == Some("directml"),
        "preferred_device must never be cpu: {caps}"
    );
}

#[test]
fn one_object_keeps_one_box_when_saving_reviewing_and_exporting() {
    let dir = TempDir::new().unwrap();
    let proj_str = dir.path().join("one.ffproj").to_string_lossy().into_owned();
    req(
        "create_project",
        json!({ "path": proj_str, "name": "Một box" }),
    );
    req(
        "set_project_classes",
        json!({ "path": proj_str, "class_names": ["head", "body"] }),
    );
    let images: Vec<String> = (0..2)
        .map(|i| {
            let file = dir.path().join(format!("{i}.png"));
            write_distinct_png(&file, 128, 128, 20 + i);
            canon_str(&file)
        })
        .collect();
    let ai = |id: &str, class_id: i64, b: [f64; 4], confidence: f64| {
        json!({
            "id": id, "class_id": class_id, "x_min": b[0], "y_min": b[1], "x_max": b[2], "y_max": b[3],
            "confidence": confidence, "source": "ai", "review_status": "needs_review",
            "source_model_id": "m", "checkpoint_sha256": "a".repeat(64),
        })
    };
    let manual = |id: &str, b: [f64; 4]| {
        json!({
            "id": id, "class_id": 0, "x_min": b[0], "y_min": b[1], "x_max": b[2], "y_max": b[3],
            "source": "manual", "review_status": "reviewed",
        })
    };
    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = json!([
        { "path": images[0], "source_id": "v0", "width": 128, "height": 128, "status": "ready", "annotations": [
            ai("body", 1, [20.0, 20.0, 60.0, 110.0], 0.9),
            ai("head-low", 0, [22.0, 24.0, 32.0, 36.0], 0.4),
            ai("head-high", 0, [40.0, 22.0, 52.0, 36.0], 0.8),
        ], "negative_candidates": [] },
        { "path": images[1], "source_id": "v1", "width": 128, "height": 128, "status": "reviewed", "annotations": [
            manual("old", [20.0, 20.0, 40.0, 40.0]),
            manual("dup", [22.0, 20.0, 42.0, 40.0]),
        ], "negative_candidates": [] },
    ]);
    let saved = req(
        "save_project",
        json!({ "path": proj_str, "project": project }),
    );
    assert_eq!(saved["ok"], true, "{saved}");

    let reviewed = req(
        "review_images",
        json!({ "path": proj_str, "image_paths": [images[0]] }),
    );
    assert_eq!(reviewed["ok"], true, "{reviewed}");
    let loaded = req("load_project", json!({ "path": proj_str }))["data"].clone();
    let status_of = |id: &str| {
        loaded["images"][0]["annotations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["id"] == id)
            .unwrap()["review_status"]
            .clone()
    };
    assert_eq!(status_of("head-high"), "reviewed");
    assert_eq!(status_of("head-low"), "rejected");
    assert_eq!(loaded["images"][0]["status"], "reviewed");

    // Labels that were already doubled on disk never reach the dataset twice.
    let report = req(
        "validate_dataset",
        json!({ "path": proj_str, "split_mode": "source", "train_ratio": 0.5, "val_ratio": 0.5, "test_ratio": 0.0 }),
    );
    assert_eq!(report["ok"], true, "{report}");
    let boxes: i64 = report["data"]["class_distribution"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["box_count"].as_i64().unwrap())
        .sum();
    assert_eq!(boxes, 3, "{report}");

    let response = req(
        "save_annotations",
        json!({
            "path": proj_str, "image_path": images[1], "status": "reviewed",
            "image_fingerprint": fingerprint(&images[1]),
            "annotations": [
                manual("old", [20.0, 20.0, 40.0, 40.0]),
                manual("new", [21.0, 21.0, 41.0, 41.0]),
                manual("other", [90.0, 20.0, 110.0, 40.0]),
            ],
        }),
    );
    let kept: Vec<&str> = response["data"]["annotations"]
        .as_array()
        .unwrap_or_else(|| panic!("{response}"))
        .iter()
        .map(|a| a["id"].as_str().unwrap())
        .collect();
    assert_eq!(kept, ["new", "other"]);
}

#[test]
fn bulk_review_includes_empty_images_that_are_safe_to_call_empty() {
    let dir = TempDir::new().unwrap();
    let proj_path = dir.path().join("bulk.ffproj");
    let proj_str = proj_path.to_string_lossy().into_owned();
    for (command, args) in [
        (
            "create_project",
            json!({ "path": proj_str, "name": "Bulk" }),
        ),
        (
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head"] }),
        ),
    ] {
        assert_eq!(req(command, args)["ok"], true);
    }
    let names = ["box", "plain", "cand", "changed", "edge", "not_empty"];
    let paths: Vec<String> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let p = dir.path().join(format!("{name}.png"));
            write_distinct_png(&p, 128, 128, i as u32 + 1);
            canon_str(&p)
        })
        .collect();
    let sha = "a".repeat(64);
    let image = |i: usize, candidates: Value| {
        json!({
            "path": paths[i], "source_path": paths[i], "source_id": names[i],
            "width": 128, "height": 128, "status": "ready", "annotations": [],
            "negative_candidates": candidates,
        })
    };
    let candidate = |i: usize, fp: String, status: &str| {
        json!([{
            "id": format!("cand-{i}"), "image_fingerprint": fp, "source_model_id": "m1",
            "checkpoint_sha256": sha, "review_status": status,
            "created_at": "2026-11-30T00:00:00Z",
            "reviewed_at": (status != "needs_review").then_some("2026-11-30T00:00:00Z"),
        }])
    };
    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = json!([
        make_box_image(&paths[0], "box", 0, 16.0, 64.0),
        image(1, json!([])),
        image(2, candidate(2, fingerprint(&paths[2]), "needs_review")),
        image(3, candidate(3, "b".repeat(64), "needs_review")),
        image(4, json!([])),
        image(5, candidate(5, fingerprint(&paths[5]), "rejected")),
    ]);
    let saved = req(
        "save_project",
        json!({ "path": proj_str, "project": project }),
    );
    assert_eq!(saved["ok"], true, "{saved}");
    rusqlite::Connection::open(&proj_path)
        .unwrap()
        .execute(
            "INSERT INTO ai_inference_attempts VALUES(?1, 'm1', ?2, ?3, 1, '2026-11-30T00:00:00Z')",
            rusqlite::params![paths[4], sha, fingerprint(&paths[4])],
        )
        .unwrap();

    let reviewed = req(
        "review_images",
        json!({ "path": proj_str, "image_paths": paths }),
    );
    assert_eq!(reviewed["ok"], true, "{reviewed}");
    assert_eq!(reviewed["data"]["reviewed_empty_count"], 2, "{reviewed}");
    assert_eq!(reviewed["data"]["skipped_changed_count"], 1, "{reviewed}");
    assert_eq!(reviewed["data"]["skipped_not_empty_count"], 2, "{reviewed}");

    let loaded = req("load_project", json!({ "path": proj_str }))["data"].clone();
    let statuses: HashMap<String, String> = loaded["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            (
                i["source_id"].as_str().unwrap().to_owned(),
                i["status"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    for (name, expected) in [
        ("box", "reviewed"),
        ("plain", "reviewed"),
        ("cand", "reviewed"),
        ("changed", "ready"),
        ("edge", "ready"),
        ("not_empty", "ready"),
    ] {
        assert_eq!(statuses[name], expected, "{name}");
    }
    let confirmed = loaded["images"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["source_id"] == "cand")
        .unwrap();
    assert_eq!(
        confirmed["negative_candidates"][0]["review_status"],
        "confirmed_negative"
    );

    let report = req(
        "validate_dataset",
        json!({ "path": proj_str, "negative_ratio": 1.0 }),
    );
    assert_eq!(report["data"]["reviewed_negative_count"], 2, "{report}");
}

#[test]
fn a_folder_is_the_project_and_follows_its_files() {
    let dir = TempDir::new().unwrap();
    let folder = dir.path().join("anh");
    fs::create_dir(&folder).unwrap();
    let folder_str = canon_str(&folder);
    for i in 0..3u32 {
        write_distinct_png(&folder.join(format!("a{i}.png")), 64, 64, i + 1);
    }
    let opened = req("open_workspace", json!({ "path": folder_str }));
    assert_eq!(opened["ok"], true, "{opened}");
    assert_eq!(opened["data"]["created"], true);
    let project = opened["data"]["project_path"].as_str().unwrap().to_owned();
    assert!(Path::new(&project).is_file());
    let visible: Vec<_> = fs::read_dir(&folder)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| !n.ends_with(".png"))
        .collect();
    assert_eq!(visible, [".frameforge"]);

    let sync = || req("sync_workspace", json!({ "path": project }))["data"].clone();
    let first = sync();
    assert_eq!(first["added_images"], 3, "{first}");
    assert_eq!(first["added_sources"], 3, "{first}");
    assert_eq!(sync()["changed"], false);

    // Label one image, then paste, move and delete files.
    assert_eq!(
        req(
            "set_project_classes",
            json!({ "path": project, "class_names": ["head"] })
        )["ok"],
        true
    );
    let a0 = canon_str(&folder.join("a0.png"));
    let labeled = req(
        "save_annotations",
        json!({
            "path": project, "image_path": a0, "status": "reviewed",
            "image_fingerprint": fingerprint(&a0),
            "annotations": [{ "id": "b", "class_id": 0, "x_min": 4.0, "y_min": 4.0, "x_max": 30.0,
                "y_max": 30.0, "source": "manual", "review_status": "reviewed" }],
        }),
    );
    assert_eq!(labeled["ok"], true, "{labeled}");
    write_distinct_png(&folder.join("moi.png"), 64, 64, 50);
    fs::create_dir(folder.join("con")).unwrap();
    fs::rename(folder.join("a0.png"), folder.join("con").join("a0.png")).unwrap();
    fs::remove_file(folder.join("a1.png")).unwrap();
    // Exported datasets and hidden folders inside the workspace are not new images.
    let export = folder.join("frameforge_dataset_1");
    fs::create_dir(&export).unwrap();
    fs::write(export.join("data.yaml"), "x").unwrap();
    fs::write(export.join("manifest.json"), "{}").unwrap();
    write_distinct_png(&export.join("a1.png"), 64, 64, 60);

    let second = sync();
    assert_eq!(second["added_images"], 1, "{second}");
    assert_eq!(second["removed_images"], 1, "{second}");
    assert_eq!(second["relocated_images"], 1, "{second}");
    let loaded = req("load_project", json!({ "path": project }))["data"].clone();
    let mut names: Vec<String> = loaded["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["path"].as_str().unwrap()[folder_str.len() + 1..].to_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["a2.png", "con\\a0.png", "moi.png"]);
    let moved = loaded["images"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["path"].as_str().unwrap().ends_with("a0.png"))
        .unwrap();
    assert_eq!(moved["annotations"].as_array().unwrap().len(), 1);
    assert_eq!(loaded["sources"].as_array().unwrap().len(), 3);

    // Settings are saved without touching the sources that follow the folder.
    let outside = dir.path().join("ngoai.png");
    write_distinct_png(&outside, 64, 64, 70);
    let external = json!({ "path": canon_str(&outside), "name": "ngoai.png", "kind": "image",
        "width": 64, "height": 64, "size_bytes": 1 });
    let saved = req(
        "save_workspace",
        json!({ "path": project, "settings": { "interval": 5 }, "sources": [external] }),
    );
    assert_eq!(saved["ok"], true, "{saved}");
    assert_eq!(sync()["changed"], false);
    let loaded = req("load_project", json!({ "path": project }))["data"].clone();
    assert_eq!(loaded["sources"].as_array().unwrap().len(), 4);
    assert_eq!(loaded["settings"]["interval"], 5);

    // An edited JSON file wins.
    let json_path = folder.join("con").join("a0.json");
    if !json_path.is_file() {
        fs::rename(folder.join("a0.json"), &json_path).unwrap();
        sync();
    }
    let text = fs::read_to_string(&json_path).unwrap();
    fs::write(&json_path, text.replace("30.0", "31.0")).unwrap();
    assert_eq!(sync()["updated_labels"], 1);
}

#[test]
fn an_old_project_file_becomes_the_folder_database() {
    let dir = TempDir::new().unwrap();
    let folder = dir.path().join("cu");
    fs::create_dir(&folder).unwrap();
    write_distinct_png(&folder.join("a.png"), 64, 64, 1);
    let old = folder.join("cu.ffproj");
    let old_str = old.to_string_lossy().into_owned();
    req("create_project", json!({ "path": old_str, "name": "cu" }));
    req(
        "set_project_classes",
        json!({ "path": old_str, "class_names": ["body", "head"] }),
    );
    req(
        "import_images",
        json!({ "path": old_str, "paths": [canon_str(&folder)] }),
    );

    let opened = req("open_workspace", json!({ "path": canon_str(&folder) }));
    assert_eq!(opened["ok"], true, "{opened}");
    assert_eq!(opened["data"]["created"], false);
    assert!(opened["data"]["adopted_from"].is_string());
    assert!(!old.exists());
    let project = opened["data"]["project_path"].as_str().unwrap();
    let synced = req("sync_workspace", json!({ "path": project }));
    assert_eq!(synced["data"]["added_images"], 0, "{synced}");
    let loaded = req("load_project", json!({ "path": project }))["data"].clone();
    assert_eq!(loaded["class_names"], json!(["body", "head"]));
    assert_eq!(loaded["images"].as_array().unwrap().len(), 1);
    // Opening the project file or the hidden folder itself lands in the same workspace.
    let again = req("open_workspace", json!({ "path": project }));
    assert_eq!(again["data"]["project_path"], project, "{again}");
}

#[test]
fn automatic_split_gives_every_split_images_even_from_one_short_video() {
    let dir = TempDir::new().unwrap();
    let proj_str = dir.path().join("one.ffproj").to_string_lossy().into_owned();
    req("create_project", json!({ "path": proj_str, "name": "One" }));
    req(
        "set_project_classes",
        json!({ "path": proj_str, "class_names": ["head"] }),
    );
    let images = |sources: &[&str]| -> Vec<Value> {
        (0..12)
            .map(|k| {
                let path = dir.path().join(format!("{k}.png"));
                write_distinct_png(&path, 128, 128, k + 1);
                let source = sources[k as usize % sources.len()];
                let mut image = make_box_image(&canon_str(&path), source, k as i64, 16.0, 64.0);
                image["timestamp_seconds"] = json!(k as f64 * 2.0);
                image
            })
            .collect()
    };
    let check = |images: Vec<Value>| {
        let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
        project["images"] = Value::Array(images);
        let saved = req(
            "save_project",
            json!({ "path": proj_str, "project": project }),
        );
        assert_eq!(saved["ok"], true, "{saved}");
        req(
            "validate_dataset",
            json!({ "path": proj_str, "split_mode": "auto" }),
        )["data"]
            .clone()
    };
    // 24 seconds of one video: pieces of 30 seconds would put everything in Train.
    let one = check(images(&["video"]));
    assert_eq!(one["split_mode"], "segment");
    assert_eq!(one["segment_seconds"], 7.5);
    for split in ["train", "val", "test"] {
        assert!(one["split_counts"][split].as_u64().unwrap() > 0, "{one}");
    }
    let many = check(images(&["a", "b", "c"]));
    assert_eq!(many["split_mode"], "source");
}
