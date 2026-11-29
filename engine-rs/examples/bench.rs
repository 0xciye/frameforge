use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

struct Config {
    engine: Option<PathBuf>,
    project: Option<PathBuf>,
    video: Option<PathBuf>,
    model: Option<PathBuf>,
    include_extract: bool,
    only: Option<Vec<String>>,
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        engine: None,
        project: None,
        video: None,
        model: None,
        include_extract: false,
        only: None,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--engine" => {
                cfg.engine = Some(PathBuf::from(args.next().ok_or("Missing --engine value")?))
            }
            "--project" => {
                cfg.project = Some(PathBuf::from(args.next().ok_or("Missing --project value")?))
            }
            "--video" => {
                cfg.video = Some(PathBuf::from(args.next().ok_or("Missing --video value")?))
            }
            "--model" => {
                cfg.model = Some(PathBuf::from(args.next().ok_or("Missing --model value")?))
            }
            "--extract" => cfg.include_extract = true,
            "--only" => {
                let raw = args.next().ok_or("Missing --only value")?;
                cfg.only = Some(raw.split(',').map(|s| s.trim().to_string()).collect());
            }
            "--help" | "-h" => {
                return Err(
                    "Usage: bench --project <file.ffproj> [--model <file.onnx>] [--video <file.mp4> [--extract]] [--engine <exe>] [--only a,b]"
                        .to_string(),
                );
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

fn should_run(cfg: &Config, name: &str) -> bool {
    match &cfg.only {
        None => true,
        Some(list) => list.iter().any(|s| s == name),
    }
}

fn find_engine_exe(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("Engine executable not found: {}", p.display()));
    }
    let current_exe = env::current_exe().map_err(|e| e.to_string())?;
    // target/release/examples/bench.exe -> target/release/frameforge-engine.exe
    if let Some(examples_dir) = current_exe.parent() {
        if let Some(profile_dir) = examples_dir.parent() {
            let candidate = profile_dir.join("frameforge-engine.exe");
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    for rel in [
        "target/release/frameforge-engine.exe",
        "engine-rs/target/release/frameforge-engine.exe",
        "engine/dist/frameforge-engine/frameforge-engine.exe",
    ] {
        let p = PathBuf::from(rel);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(
        "Could not locate release frameforge-engine.exe. Build it first or pass --engine."
            .to_string(),
    )
}

struct EngineProc {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

struct CallResult {
    elapsed: Duration,
    response_bytes: usize,
    event_count: usize,
    first_event_ms: Option<f64>,
    data: Value,
}

impl EngineProc {
    fn spawn(exe: &Path, app_data: &Path) -> Result<(Self, Duration), String> {
        let t0 = Instant::now();
        let mut child = Command::new(exe)
            .env("FRAMEFORGE_APP_DATA", app_data)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("Failed to spawn {}: {e}", exe.display()))?;
        let stdin = child.stdin.take().ok_or("Missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("Missing stdout")?);
        let mut proc = Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        };
        let _ = proc.call("health", json!({}))?;
        let startup_plus_health = t0.elapsed();
        Ok((proc, startup_plus_health))
    }

    fn call(&mut self, command: &str, arguments: Value) -> Result<CallResult, String> {
        let id = format!("bench-{}", self.next_id);
        self.next_id += 1;
        let req = json!({ "id": id, "command": command, "arguments": arguments });
        let req_line = serde_json::to_string(&req).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        writeln!(self.stdin, "{req_line}").map_err(|e| format!("Write failed: {e}"))?;
        self.stdin
            .flush()
            .map_err(|e| format!("Flush failed: {e}"))?;

        let mut line = String::new();
        let mut event_count = 0usize;
        let mut first_event_ms: Option<f64> = None;
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("Read failed: {e}"))?;
            if n == 0 {
                return Err(format!("Engine exited unexpectedly during {command}"));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("Invalid JSON from engine during {command}: {e}"))?;
            if parsed.get("event").is_some() {
                if first_event_ms.is_none() {
                    first_event_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                event_count += 1;
                continue;
            }
            let elapsed = t0.elapsed();
            if parsed.get("ok").and_then(Value::as_bool) != Some(true) {
                return Err(format!("Command {command} failed: {parsed}"));
            }
            return Ok(CallResult {
                elapsed,
                response_bytes: trimmed.len(),
                event_count,
                first_event_ms,
                data: parsed.get("data").cloned().unwrap_or(Value::Null),
            });
        }
    }
}

impl Drop for EngineProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn fmt_bytes(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn fmt_ms(d: Duration) -> String {
    let ms = d.as_secs_f64() * 1000.0;
    if ms >= 10_000.0 {
        format!("{:.2} s ({:.0} ms)", ms / 1000.0, ms)
    } else {
        format!("{:.1} ms", ms)
    }
}

fn main() -> Result<(), String> {
    let cfg = parse_args()?;
    let exe = find_engine_exe(cfg.engine.clone())?;
    let tmp = TempDir::new().map_err(|e| e.to_string())?;
    let app_data = tmp.path().join("appdata");
    fs::create_dir_all(&app_data).map_err(|e| e.to_string())?;

    println!("Engine: {}", exe.display());
    println!("Temp AppData: {}", app_data.display());
    println!();
    println!("| Lệnh | Thời gian | Dữ liệu trả về / Ghi chú |");
    println!("|---|---:|---|");

    let (mut engine, startup_health) = EngineProc::spawn(&exe, &app_data)?;
    let warm_health = engine.call("health", json!({}))?;
    println!(
        "| Khởi động tiến trình + `health` | {} | riêng `health`: {} |",
        fmt_ms(startup_health),
        fmt_ms(warm_health.elapsed)
    );

    let mut image_paths: Vec<String> = Vec::new();
    let mut project_copy_path: Option<PathBuf> = None;

    if let Some(proj_src) = &cfg.project {
        let copy = tmp.path().join("project_copy.ffproj");
        fs::copy(proj_src, &copy).map_err(|e| format!("Failed to copy project: {e}"))?;
        let copy_str = copy.to_string_lossy().into_owned();
        project_copy_path = Some(copy.clone());

        let loaded = engine.call("load_project", json!({ "path": copy_str }))?;
        if let Some(arr) = loaded.data.get("images").and_then(Value::as_array) {
            for img in arr {
                if let Some(p) = img.get("path").and_then(Value::as_str) {
                    image_paths.push(p.to_string());
                }
            }
        }
        if should_run(&cfg, "load_project") {
            println!(
                "| `load_project` full ({} ảnh) | {} | {} JSON |",
                image_paths.len(),
                fmt_ms(loaded.elapsed),
                fmt_bytes(loaded.response_bytes)
            );
            let loaded_compact =
                engine.call("load_project", json!({ "path": copy_str, "compact": true }))?;
            println!(
                "| `load_project` compact ({} ảnh) | {} | {} JSON |",
                image_paths.len(),
                fmt_ms(loaded_compact.elapsed),
                fmt_bytes(loaded_compact.response_bytes)
            );
        }

        if should_run(&cfg, "preview_frame") && !image_paths.is_empty() {
            let res = engine.call(
                "preview_frame",
                json!({ "path": image_paths[0], "frame_index": 0, "lossless": true }),
            )?;
            println!(
                "| `preview_frame` `lossless: true` | {} | {} |",
                fmt_ms(res.elapsed),
                fmt_bytes(res.response_bytes)
            );
        }

        if should_run(&cfg, "image_thumbnails") && !image_paths.is_empty() {
            let batch: Vec<String> = image_paths.iter().take(64).cloned().collect();
            let res1 = engine.call("image_thumbnails", json!({ "paths": batch }))?;
            println!(
                "| `image_thumbnails` ×{} (lần 1) | {} | {} |",
                batch.len(),
                fmt_ms(res1.elapsed),
                fmt_bytes(res1.response_bytes)
            );
            let res2 = engine.call("image_thumbnails", json!({ "paths": batch }))?;
            println!(
                "| `image_thumbnails` ×{} (lần 2) | {} | {} |",
                batch.len(),
                fmt_ms(res2.elapsed),
                fmt_bytes(res2.response_bytes)
            );
        }

        if should_run(&cfg, "save_session") {
            let res = engine.call(
                "save_session",
                json!({
                    "project": {
                        "id": loaded.data.get("id").cloned().unwrap_or(Value::Null),
                        "name": loaded.data.get("name").cloned().unwrap_or(json!("Bench")),
                        "sources": [],
                        "settings": loaded.data.get("settings").cloned().unwrap_or(json!({})),
                        "images": [],
                        "class_names": loaded.data.get("class_names").cloned().unwrap_or(json!([])),
                    },
                    "session": {
                        "project_path": copy.to_string_lossy(),
                        "light": true,
                    }
                }),
            )?;
            println!("| `save_session` (light) | {} | |", fmt_ms(res.elapsed));
        }

        if should_run(&cfg, "validate_dataset") {
            let copy_str = copy.to_string_lossy().into_owned();
            let res1 = engine.call("validate_dataset", json!({ "path": copy_str }))?;
            println!(
                "| `validate_dataset` (lần 1) | {} | included={} |",
                fmt_ms(res1.elapsed),
                res1.data["included_image_count"]
            );
            let res2 = engine.call("validate_dataset", json!({ "path": copy_str }))?;
            println!(
                "| `validate_dataset` (lần 2) | {} | included={} |",
                fmt_ms(res2.elapsed),
                res2.data["included_image_count"]
            );
        }

        if should_run(&cfg, "find_similar_images") {
            let copy_str = copy.to_string_lossy().into_owned();
            let res = engine.call(
                "find_similar_images",
                json!({
                    "path": copy_str,
                    "filter_duplicates": true,
                    "similarity_threshold": 5,
                    "filter_blurry": true,
                    "blur_threshold": 60
                }),
            )?;
            println!(
                "| `find_similar_images` ({} ảnh) | {} | {} events (đầu tiên tại {:.0} ms), groups={}, blurry={} |",
                image_paths.len(),
                fmt_ms(res.elapsed),
                res.event_count,
                res.first_event_ms.unwrap_or(0.0),
                res.data["groups"].as_array().map(|a| a.len()).unwrap_or(0),
                res.data["blurry_count"]
            );
        }
    }

    if let Some(model_path) = &cfg.model {
        let run_import =
            should_run(&cfg, "import_yolo_checkpoint") || should_run(&cfg, "predict_crops");
        if run_import {
            let imp = engine.call(
                "import_yolo_checkpoint",
                json!({ "path": model_path.to_string_lossy(), "trust_source": true }),
            )?;
            if should_run(&cfg, "import_yolo_checkpoint") {
                println!(
                    "| `import_yolo_checkpoint` | {} | {} |",
                    fmt_ms(imp.elapsed),
                    imp.data["model"].as_str().unwrap_or("")
                );
            }
            if should_run(&cfg, "predict_crops") && !image_paths.is_empty() {
                let ckpt = imp.data["checkpoint_path"].as_str().unwrap_or("");
                let batch20: Vec<String> = image_paths.iter().take(20).cloned().collect();
                let res20 = engine.call(
                    "predict_crops",
                    json!({
                        "checkpoint": ckpt,
                        "images": batch20,
                        "confidence_threshold": 0.35
                    }),
                )?;
                println!(
                    "| `predict_crops` ×{} | {} | {:.1} ms/ảnh, device={} |",
                    batch20.len(),
                    fmt_ms(res20.elapsed),
                    res20.elapsed.as_secs_f64() * 1000.0 / batch20.len() as f64,
                    res20.data["device_actual"].as_str().unwrap_or("")
                );

                let batch200: Vec<String> = image_paths.iter().take(200).cloned().collect();
                let res200 = engine.call(
                    "predict_crops",
                    json!({
                        "checkpoint": ckpt,
                        "images": batch200,
                        "confidence_threshold": 0.35
                    }),
                )?;
                let det_hash = {
                    let s = serde_json::to_string(&res200.data["results"]).unwrap_or_default();
                    let mut h = Sha256::new();
                    h.update(s.as_bytes());
                    hex::encode(h.finalize())
                };
                println!(
                    "| `predict_crops` ×{} | {} | {:.1} ms/ảnh, results_sha256={} |",
                    batch200.len(),
                    fmt_ms(res200.elapsed),
                    res200.elapsed.as_secs_f64() * 1000.0 / batch200.len() as f64,
                    &det_hash[..12]
                );
            }
        }
    }

    if should_run(&cfg, "review_images") {
        // Synthetic 10,000-image project in temp dir so we never touch user image folders.
        let synth_proj = tmp.path().join("review_10k.ffproj");
        let synth_str = synth_proj.to_string_lossy().into_owned();
        engine.call(
            "create_project",
            json!({ "path": synth_str, "name": "Review10k" }),
        )?;
        let fake_paths: Vec<String> = (0..10_000)
            .map(|i| {
                tmp.path()
                    .join(format!("fake_{i:05}.png"))
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        let res = engine.call(
            "review_images",
            json!({ "path": synth_str, "image_paths": fake_paths }),
        )?;
        println!(
            "| `review_images` (10.000 đường dẫn) | {} | requested={} |",
            fmt_ms(res.elapsed),
            res.data["requested_count"]
        );
    }

    if cfg.include_extract && should_run(&cfg, "extract_frames") {
        if let Some(video_path) = &cfg.video {
            let out_dir = tmp.path().join("extracted");
            let res = engine.call(
                "extract_frames",
                json!({
                    "paths": [video_path.to_string_lossy()],
                    "output_dir": out_dir.to_string_lossy(),
                    "options": {
                        "crop_mode": "center",
                        "output_width": 320,
                        "output_height": 320,
                        "interval_unit": "seconds",
                        "interval": 1,
                        "image_format": "png",
                        "filter_blurry": false,
                        "filter_duplicates": false
                    }
                }),
            )?;
            println!(
                "| `extract_frames` (1 crop/s, center 320) | {} | exported={} |",
                fmt_ms(res.elapsed),
                res.data["exported_images"]
            );
        }
    }

    let _ = project_copy_path;
    Ok(())
}
