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

#[test]
fn images_without_a_video_split_by_neighbours_looks_and_size() {
    let dir = TempDir::new().unwrap();
    let proj_str = dir
        .path()
        .join("loose.ffproj")
        .to_string_lossy()
        .into_owned();
    req(
        "create_project",
        json!({ "path": proj_str, "name": "Loose" }),
    );
    req(
        "set_project_classes",
        json!({ "path": proj_str, "class_names": ["body", "head"] }),
    );
    // Unpadded names: `shot9` and `shot10` are neighbours. Shots 3 and 150 show the same picture.
    let images: Vec<Value> = (0..200u32)
        .map(|k| {
            let look = if k == 150 { 3 } else { k };
            let side = if k < 150 { 36 } else { 72 };
            let picture = RgbImage::from_fn(side, side, |x, y| {
                let cell = (y * 8 / side) * 9 + x * 9 / side;
                let digest = fingerprint_of(&[look as u8, cell as u8]);
                Rgb([digest, digest, digest])
            });
            let path = dir.path().join(format!("shot{k}.png"));
            picture.save(&path).unwrap();
            let mut image = make_box_image(&canon_str(&path), "", 0, 4.0, 30.0);
            image["source_id"] = Value::Null;
            image["source_path"] = Value::Null;
            image["width"] = json!(side);
            image["height"] = json!(side);
            image["annotations"][0]["class_id"] = json!(u32::from(k % 40 >= 30));
            image["annotations"][0]["y_max"] = json!(30.0);
            image
        })
        .collect();
    let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
    project["images"] = Value::Array(images);
    let saved = req(
        "save_project",
        json!({ "path": proj_str, "project": project }),
    );
    assert_eq!(saved["ok"], true, "{saved}");
    let exported = req(
        "export_yolo_dataset",
        json!({ "path": proj_str, "output_dir": dir.path().to_string_lossy(), "split_mode": "auto" }),
    );
    assert_eq!(exported["ok"], true, "{exported}");

    let folder = Path::new(exported["data"]["path"].as_str().unwrap());
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(folder.join("manifest.json")).unwrap()).unwrap();
    let mut splits = vec![String::new(); 200];
    for entry in manifest["images"].as_array().unwrap() {
        let name = Path::new(entry["source_image"].as_str().unwrap()).file_stem();
        let shot = name.unwrap().to_string_lossy().to_lowercase();
        let k: usize = shot.trim_start_matches("shot").parse().unwrap();
        splits[k] = entry["split"].as_str().unwrap().to_owned();
    }
    // Blocks of 4: only the last image of a block may have its neighbour elsewhere.
    for k in (0..200).filter(|k| k % 4 != 3 && ![2, 3, 149, 150].contains(k)) {
        assert_eq!(splits[k], splits[k + 1], "shot {k} left its neighbour");
    }
    assert_eq!(splits[3], splits[150], "the same picture is in two splits");
    for split in ["train", "val", "test"] {
        for sizes in [0..150, 150..200] {
            assert!(
                splits[sizes.clone()].iter().any(|s| s == split),
                "{split} has no image from {sizes:?}"
            );
        }
        let share = splits.iter().filter(|s| *s == split).count();
        let wanted = if split == "train" { 160 } else { 20 };
        assert!(share.abs_diff(wanted) <= 8, "{split} got {share} images");
    }
}

#[test]
fn images_exported_before_keep_their_split() {
    let dir = TempDir::new().unwrap();
    let proj_str = dir
        .path()
        .join("keep.ffproj")
        .to_string_lossy()
        .into_owned();
    req(
        "create_project",
        json!({ "path": proj_str, "name": "Keep" }),
    );
    req(
        "set_project_classes",
        json!({ "path": proj_str, "class_names": ["body"] }),
    );
    let draw = |name: &str, look: u16| {
        let [low, high] = look.to_le_bytes();
        let picture = RgbImage::from_fn(36, 32, |x, y| {
            let digest = fingerprint_of(&[low, high, (y / 4 * 9 + x / 4) as u8]);
            Rgb([digest, digest, digest])
        });
        let path = dir.path().join(format!("{name}.png"));
        picture.save(&path).unwrap();
        let mut image = make_box_image(&canon_str(&path), "", 0, 4.0, 30.0);
        image["width"] = json!(36);
        image["height"] = json!(32);
        image["annotations"][0]["y_max"] = json!(30.0);
        image["source_path"] = Value::Null;
        image
    };
    let photo = |name: &str, look: u16| {
        let mut image = draw(name, look);
        image["source_id"] = Value::Null;
        image
    };
    let frame = |video: &str, second: u16, look: u16| {
        let mut image = draw(&format!("{video}_{second}"), look);
        image["source_id"] = json!(video);
        image["timestamp_seconds"] = json!(second);
        image
    };
    let export = |images: &[Value], keep: bool| -> HashMap<String, String> {
        let mut project = req("load_project", json!({ "path": proj_str }))["data"].clone();
        project["images"] = json!(images);
        let saved = req(
            "save_project",
            json!({ "path": proj_str, "project": project }),
        );
        assert_eq!(saved["ok"], true, "{saved}");
        let exported = req(
            "export_yolo_dataset",
            json!({ "path": proj_str, "output_dir": dir.path().to_string_lossy(), "split_mode": "auto", "keep_splits": keep }),
        );
        assert_eq!(exported["ok"], true, "{exported}");
        let folder = Path::new(exported["data"]["path"].as_str().unwrap());
        let manifest = fs::read_to_string(folder.join("manifest.json")).unwrap();
        let manifest: Value = serde_json::from_str(&manifest).unwrap();
        let entries = manifest["images"].as_array().unwrap().iter();
        entries
            .map(|entry| {
                let name = Path::new(entry["source_image"].as_str().unwrap()).file_stem();
                let name = name.unwrap().to_string_lossy().to_lowercase();
                (name, entry["split"].as_str().unwrap().to_owned())
            })
            .collect()
    };

    let mut images: Vec<Value> = (0..200)
        .filter(|k| !(61..63).contains(k))
        .map(|k| photo(&format!("shot{k}"), k))
        .collect();
    images.extend((0..40).map(|k| frame("match", k * 10, 300 + k)));
    let first = export(&images, true);
    let held_out = (0..200).find(|k| first.get(&format!("shot{k}")).is_some_and(|s| s == "test"));
    let held_out = held_out.unwrap();

    // The second round adds a gap in the series, a batch, a look-alike and frames in between, and
    // edits an image that is in Test.
    images.extend((61..63).map(|k| photo(&format!("shot{k}"), k)));
    images.extend((0..200).map(|k| photo(&format!("later{k}"), 1000 + k)));
    images.push(photo("copy", held_out));
    images.extend((0..40).map(|k| frame("match", k * 10 + 1, 400 + k)));
    let edited = photo(&format!("shot{held_out}"), 2000);
    images.retain(|image| image["path"] != edited["path"]);
    images.push(edited);
    let second = export(&images, true);
    for (name, split) in &first {
        assert_eq!(&second[name], split, "{name} moved");
    }
    assert_eq!(second["shot61"], second["shot60"]);
    assert_eq!(second["shot62"], second["shot60"]);
    assert_eq!(second["copy"], "test");
    for k in 0..40 {
        let (old, new) = (k * 10, k * 10 + 1);
        assert_eq!(
            second[&format!("match_{new}")],
            second[&format!("match_{old}")]
        );
    }
    for (split, wanted) in [("train", 160usize), ("val", 20), ("test", 20)] {
        let later = second.iter().filter(|(name, _)| name.starts_with("later"));
        let share = later.filter(|(_, s)| *s == split).count();
        assert!(
            share.abs_diff(wanted) <= 10,
            "{split} got {share} new images"
        );
    }
    // A third round without new images changes nothing.
    assert_eq!(export(&images, true), second);

    // Sharing everything out again is remembered in turn.
    let again = export(&images, false);
    assert_ne!(again, second);
    assert_eq!(export(&images, true), again);
}

/// One stable pseudo-random byte.
fn fingerprint_of(bytes: &[u8]) -> u8 {
    let hex = frameforge_engine::util::sha256_bytes(bytes);
    u8::from_str_radix(&hex[..2], 16).unwrap()
}

#[test]
fn deleting_a_class_clears_its_shapes_and_leaves_other_json_files_alone() {
    let dir = TempDir::new().unwrap();
    let proj = dir.path().join("classes.ffproj");
    let proj = proj.to_string_lossy().into_owned();
    assert_eq!(
        req("create_project", json!({ "path": proj, "name": "Lớp" }))["ok"],
        true
    );
    // "unused" sits before "tm", so deleting it also shifts the class IDs of existing boxes.
    let classes = json!(["head", "unused", "tm"]);
    assert_eq!(
        req(
            "set_project_classes",
            json!({ "path": proj, "class_names": classes })
        )["ok"],
        true
    );

    // JSON made by another tool, in its own layout.
    let shape = |label: &str, x: f64| {
        json!({
            "label": label,
            "points": [[x, 16.0], [x + 30.0, 80.0]],
            "shape_type": "rectangle",
            "flags": {}
        })
    };
    let write_image = |name: &str, seed: u32, shapes: Value| {
        let image = dir.path().join(format!("{name}.png"));
        write_distinct_png(&image, 128, 128, seed);
        let json_path = dir.path().join(format!("{name}.json"));
        let doc = json!({ "imageWidth": 128, "imageHeight": 128, "shapes": shapes });
        fs::write(&json_path, doc.to_string()).unwrap();
        (canon_str(&image), json_path)
    };
    let (plain, plain_json) = write_image("plain", 1, json!([shape("head", 5.0)]));
    let (mixed, mixed_json) = write_image(
        "mixed",
        2,
        json!([shape("head", 5.0), shape("tm", 60.0), shape("other", 90.0)]),
    );
    let imported = req(
        "import_images",
        json!({ "path": proj, "paths": [plain, mixed], "mark_reviewed": true, "dry_run": false }),
    );
    assert_eq!(imported["ok"], true, "{imported}");
    let plain_before = fs::read(&plain_json).unwrap();
    let mixed_before = fs::read(&mixed_json).unwrap();

    let delete = |class_id: usize| {
        frameforge_engine::project_store::delete_project_class(&proj, class_id, None).unwrap()
    };
    assert_eq!(delete(1)["deleted_boxes"], 0);
    // A later write of every image must not rewrite them for the changed class list either.
    frameforge_engine::sidecar::write_project(&proj, None, None).unwrap();
    assert_eq!(fs::read(&plain_json).unwrap(), plain_before);
    assert_eq!(fs::read(&mixed_json).unwrap(), mixed_before);

    let deleted = delete(1);
    assert_eq!(deleted["deleted_class"], "tm");
    assert_eq!(deleted["deleted_boxes"], 1);
    assert_eq!(deleted["json_errors"], json!([]));
    assert_eq!(fs::read(&plain_json).unwrap(), plain_before);
    let doc: Value = serde_json::from_slice(&fs::read(&mixed_json).unwrap()).unwrap();
    let labels: Vec<&str> = doc["shapes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["label"].as_str().unwrap())
        .collect();
    assert_eq!(labels.len(), 2, "{labels:?}");
    assert!(labels.contains(&"head") && labels.contains(&"other"));

    // Adding the class again must not bring its old boxes back.
    let added = req(
        "set_project_classes",
        json!({ "path": proj, "class_names": ["head", "tm"] }),
    );
    assert_eq!(added["ok"], true, "{added}");
    let loaded = req("load_project", json!({ "path": proj }));
    for image in loaded["data"]["images"].as_array().unwrap() {
        assert_eq!(image["annotations"].as_array().unwrap().len(), 1);
    }
}

#[test]
fn writing_many_label_files_keeps_the_old_one_when_it_cannot_be_replaced() {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;

    let dir = TempDir::new().unwrap();
    let proj = dir.path().join("many.ffproj");
    let proj = proj.to_string_lossy().into_owned();
    req("create_project", json!({ "path": proj, "name": "Nhiều" }));
    req(
        "set_project_classes",
        json!({ "path": proj, "class_names": ["head"] }),
    );
    let images: Vec<Value> = (0..6)
        .map(|i| {
            let image = dir.path().join(format!("img{i}.png"));
            write_distinct_png(&image, 128, 128, i);
            make_box_image(&canon_str(&image), "s", i64::from(i), 10.0, 50.0)
        })
        .collect();

    let mut project = req("load_project", json!({ "path": proj }))["data"].clone();
    project["images"] = json!(images);
    let save = |project: &Value| req("save_project", json!({ "path": proj, "project": project }));
    let saved = save(&project);
    assert_eq!(saved["ok"], true, "{saved}");
    assert!(saved["data"].get("json_errors").is_none(), "{saved}");
    let json_of = |i: usize| fs::read(dir.path().join(format!("img{i}.json"))).unwrap();
    let before: Vec<Vec<u8>> = (0..6).map(json_of).collect();

    // Another program reads img3.json and does not let anyone replace it.
    let lock = fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(dir.path().join("img3.json"))
        .unwrap();
    for image in project["images"].as_array_mut().unwrap() {
        image["annotations"][0]["x_max"] = json!(60.0);
    }
    let saved = save(&project);
    assert_eq!(saved["ok"], true, "{saved}");
    let errors = saved["data"]["json_errors"].as_array().unwrap();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0]["path"].as_str().unwrap().ends_with("img3.json"));
    for (i, old) in before.iter().enumerate() {
        assert_eq!(json_of(i) == *old, i == 3, "img{i}.json");
        serde_json::from_slice::<Value>(&json_of(i)).unwrap();
    }
    let leftovers = fs::read_dir(dir.path())
        .unwrap()
        .filter(|e| {
            let name = e.as_ref().unwrap().file_name();
            name.to_string_lossy().ends_with(".tmp")
        })
        .count();
    assert_eq!(leftovers, 0);

    // Reviewing them all reports how far it is, up to the last image.
    let mut seen: Vec<(u64, u64)> = Vec::new();
    let paths: Vec<Value> = images.iter().map(|image| image["path"].clone()).collect();
    let mut report = |event: Value| {
        let count = |key: &str| event[key].as_u64().unwrap();
        seen.push((count("completed_images"), count("total_images")));
    };
    let reviewed = handle_request(
        json!({ "id": "r", "command": "review_images", "arguments": { "path": proj, "image_paths": paths } }),
        Some(&mut report),
    );
    assert_eq!(reviewed["ok"], true, "{reviewed}");
    assert_eq!(seen.last(), Some(&(6, 6)));

    // The next save, once the file is free, catches up.
    drop(lock);
    let saved = save(&project);
    assert!(saved["data"].get("json_errors").is_none(), "{saved}");
    assert_ne!(json_of(3), before[3]);
}

/// Boxes of each image by file name, as (x_min, x_max), after opening the folder again.
fn boxes_after_reopening(proj: &str) -> std::collections::BTreeMap<String, Vec<(i64, i64)>> {
    let loaded = req("load_project", json!({ "path": proj }));
    assert_eq!(loaded["ok"], true, "{loaded}");
    let images = loaded["data"]["images"].as_array().unwrap();
    images
        .iter()
        .map(|image| {
            let path = Path::new(image["path"].as_str().unwrap());
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let boxes = image["annotations"].as_array().unwrap();
            let edge = |b: &Value, key: &str| b[key].as_f64().unwrap().round() as i64;
            let boxes = boxes.iter().map(|b| (edge(b, "x_min"), edge(b, "x_max")));
            (name, boxes.collect())
        })
        .collect()
}

fn folder_with_head_class(dir: &TempDir) -> String {
    let opened = req("open_workspace", json!({ "path": canon_str(dir.path()) }));
    assert_eq!(opened["ok"], true, "{opened}");
    let proj = opened["data"]["project_path"].as_str().unwrap().to_owned();
    let classes = json!({ "path": proj, "class_names": ["head"] });
    assert_eq!(req("set_project_classes", classes)["ok"], true);
    proj
}

fn save_box(proj: &str, image: &str, x_max: f64) {
    let saved = req(
        "save_annotations",
        json!({
            "path": proj,
            "image_path": image,
            "image_fingerprint": fingerprint(image),
            "status": "reviewed",
            "annotations": [{
                "class_id": 0, "x_min": 10.0, "y_min": 16.0, "x_max": x_max, "y_max": 80.0,
                "source": "manual", "review_status": "reviewed"
            }]
        }),
    );
    assert_eq!(saved["ok"], true, "{saved}");
}

#[test]
fn images_that_differ_only_by_extension_keep_their_own_boxes() {
    // Above 64 images the folder is listed once instead of looking at each JSON.
    for extra in [0, 70] {
        let dir = TempDir::new().unwrap();
        let png = dir.path().join("a.png");
        write_distinct_png(&png, 128, 128, 1);
        for i in 0..extra {
            fs::copy(&png, dir.path().join(format!("other{i}.png"))).unwrap();
        }
        let proj = folder_with_head_class(&dir);
        let sync = || {
            let synced = req("sync_workspace", json!({ "path": proj, "labels": true }));
            assert_eq!(synced["ok"], true, "{synced}");
        };
        sync();
        let png = canon_str(&png);
        save_box(&proj, &png, 50.0);
        let first_json = fs::read(dir.path().join("a.json")).unwrap();

        // A second image of that name arrives later; "a.bmp" even sorts before "a.png".
        let bmp = dir.path().join("a.bmp");
        image::open(&png).unwrap().save(&bmp).unwrap();
        let bmp = canon_str(&bmp);
        sync();
        assert_eq!(boxes_after_reopening(&proj)["a.bmp"], []);
        save_box(&proj, &bmp, 60.0);
        assert_eq!(fs::read(dir.path().join("a.json")).unwrap(), first_json);
        assert!(dir.path().join("a.bmp.frameforge.json").is_file());

        let mut project = req("load_project", json!({ "path": proj }))["data"].clone();
        for image in project["images"].as_array_mut().unwrap() {
            image["status"] = json!("ready");
        }
        let saved = req("save_project", json!({ "path": proj, "project": project }));
        assert_eq!(saved["ok"], true, "{saved}");
        sync();
        let boxes = boxes_after_reopening(&proj);
        assert_eq!(boxes["a.png"], [(10, 50)]);
        assert_eq!(boxes["a.bmp"], [(10, 60)]);

        // Everything is still there when the database is lost and only the JSON files are left.
        fs::remove_dir_all(dir.path().join(".frameforge")).unwrap();
        let proj = folder_with_head_class(&dir);
        let synced = req("sync_workspace", json!({ "path": proj, "labels": true }));
        assert_eq!(synced["ok"], true, "{synced}");
        let boxes = boxes_after_reopening(&proj);
        assert_eq!(boxes["a.png"], [(10, 50)]);
        assert_eq!(boxes["a.bmp"], [(10, 60)]);
    }
}

#[test]
fn a_folder_already_saved_with_a_shared_json_opens_again_without_losing_boxes() {
    let dir = TempDir::new().unwrap();
    let png = dir.path().join("a.png");
    write_distinct_png(&png, 128, 128, 1);
    let bmp = dir.path().join("a.bmp");
    image::open(&png).unwrap().save(&bmp).unwrap();
    let proj = folder_with_head_class(&dir);
    let mut project = req("load_project", json!({ "path": proj }))["data"].clone();
    project["images"] = json!([
        make_box_image(&canon_str(&png), "s", 0, 10.0, 50.0),
        make_box_image(&canon_str(&bmp), "s", 1, 10.0, 60.0),
    ]);
    req("save_project", json!({ "path": proj, "project": project }));
    // What older versions left behind: one JSON, holding the boxes of the image written last.
    let own = dir.path().join("a.png.frameforge.json");
    assert!(own.is_file());
    fs::remove_file(own).unwrap();

    for _ in 0..2 {
        let boxes = boxes_after_reopening(&proj);
        assert_eq!(boxes["a.png"], [(10, 50)]);
        assert_eq!(boxes["a.bmp"], [(10, 60)]);
    }
}

#[test]
fn an_image_copied_together_with_its_json_opens_and_keeps_its_boxes() {
    let dir = TempDir::new().unwrap();
    let first = dir.path().join("a.png");
    write_distinct_png(&first, 128, 128, 1);
    let proj = folder_with_head_class(&dir);
    req("sync_workspace", json!({ "path": proj, "labels": true }));
    save_box(&proj, &canon_str(&first), 50.0);

    // A field only another tool uses must survive on the copy too.
    let mut doc: Value =
        serde_json::from_slice(&fs::read(dir.path().join("a.json")).unwrap()).unwrap();
    doc["shapes"][0]["description"] = json!("note");
    fs::write(dir.path().join("b.json"), doc.to_string()).unwrap();
    let copy = dir.path().join("b.png");
    fs::copy(&first, &copy).unwrap();
    let synced = req("sync_workspace", json!({ "path": proj, "labels": true }));
    assert_eq!(synced["ok"], true, "{synced}");
    let boxes = boxes_after_reopening(&proj);
    assert_eq!(boxes["a.png"], [(10, 50)]);
    assert_eq!(boxes["b.png"], [(10, 50)]);

    let mut project = req("load_project", json!({ "path": proj }))["data"].clone();
    for image in project["images"].as_array_mut().unwrap() {
        image["status"] = json!("ready");
    }
    req("save_project", json!({ "path": proj, "project": project }));
    let doc: Value = serde_json::from_slice(&fs::read(dir.path().join("b.json")).unwrap()).unwrap();
    assert_eq!(doc["shapes"].as_array().unwrap().len(), 1);
    assert_eq!(doc["shapes"][0]["description"], "note");
}
