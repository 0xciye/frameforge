use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use frameforge_engine::handle_request;
use image::{Rgb, RgbImage};
use serde_json::json;

// NTFS caps hard links per file at 1,023; shard templates every 1,000 links.
const MAX_LINKS_PER_TEMPLATE: usize = 1000;
const FILES_PER_SUBDIR: usize = 10_000;

struct Config {
    count: usize,
    out_dir: PathBuf,
    cleanup: bool,
}

fn parse_args() -> Result<Config, String> {
    let mut count = 100_000usize;
    let mut out_dir: Option<PathBuf> = None;
    let mut cleanup = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--count" => {
                let raw = args.next().ok_or("Missing value for --count")?;
                count = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --count: {raw}"))?;
                if count == 0 || count > 100_000 {
                    return Err("--count must be in 1..=100000".into());
                }
            }
            "--out" => {
                let raw = args.next().ok_or("Missing value for --out")?;
                out_dir = Some(PathBuf::from(raw));
            }
            "--cleanup" => cleanup = true,
            "-h" | "--help" => {
                println!(
                    "Usage: make_big_project [--count N] [--out DIR] [--cleanup]\n\
                     Creates a synthetic project of N hard-linked 640x640 PNGs in a temp folder."
                );
                std::process::exit(0);
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    let out_dir =
        out_dir.unwrap_or_else(|| env::temp_dir().join(format!("frameforge-big-{count}")));
    Ok(Config {
        count,
        out_dir,
        cleanup,
    })
}

fn write_template_png(path: &Path) -> Result<(), String> {
    let mut img = RgbImage::new(640, 640);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let tile = (((x / 32) + (y / 32)) % 2) as u8;
        let base = if tile == 0 { 42 } else { 58 };
        *px = Rgb([base, base + 4, base + 10]);
    }
    img.save(path)
        .map_err(|e| format!("Save template failed: {e}"))
}

fn main() -> Result<(), String> {
    let cfg = parse_args()?;
    if cfg.out_dir.exists() {
        fs::remove_dir_all(&cfg.out_dir)
            .map_err(|e| format!("Failed to clean {}: {e}", cfg.out_dir.display()))?;
    }

    let templates_dir = cfg.out_dir.join("templates");
    let images_dir = cfg.out_dir.join("images");
    let app_data_dir = cfg.out_dir.join("appdata");
    fs::create_dir_all(&templates_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&images_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&app_data_dir).map_err(|e| e.to_string())?;

    // Isolate AppData so the generator never touches the user's registry or session files.
    unsafe {
        env::set_var("FRAMEFORGE_APP_DATA", &app_data_dir);
    }

    let t_total = Instant::now();
    let base_template = templates_dir.join("tpl_000.png");
    write_template_png(&base_template)?;
    let template_bytes = fs::read(&base_template).map_err(|e| e.to_string())?;
    let template_count = cfg.count.div_ceil(MAX_LINKS_PER_TEMPLATE);
    let mut templates = Vec::with_capacity(template_count);
    templates.push(base_template);
    for t in 1..template_count {
        let p = templates_dir.join(format!("tpl_{t:03}.png"));
        fs::write(&p, &template_bytes).map_err(|e| e.to_string())?;
        templates.push(p);
    }

    let t_links = Instant::now();
    for i in 0..cfg.count {
        let subdir = images_dir.join(format!("chunk_{:02}", i / FILES_PER_SUBDIR));
        if i % FILES_PER_SUBDIR == 0 {
            fs::create_dir_all(&subdir).map_err(|e| e.to_string())?;
        }
        let target = subdir.join(format!("synthetic_20261130_060000_{i:06}.png"));
        let tpl = &templates[i / MAX_LINKS_PER_TEMPLATE];
        fs::hard_link(tpl, &target).map_err(|e| format!("hard_link failed at {i}: {e}"))?;
    }
    let links_ms = t_links.elapsed().as_secs_f64() * 1000.0;

    let project_path = cfg.out_dir.join("big_project.ffproj");
    let project_str = project_path.to_string_lossy().into_owned();
    let images_str = images_dir.to_string_lossy().into_owned();

    let created = handle_request(
        json!({
            "id": "make-1",
            "command": "create_project",
            "arguments": { "path": project_str, "name": format!("Synthetic {}", cfg.count) }
        }),
        None,
    );
    if created.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err(format!("create_project failed: {created}"));
    }

    let t_import = Instant::now();
    let imported = handle_request(
        json!({
            "id": "make-2",
            "command": "import_images",
            "arguments": {
                "path": project_str,
                "paths": [images_str],
                "mark_reviewed": false,
                "dry_run": false
            }
        }),
        None,
    );
    let import_ms = t_import.elapsed().as_secs_f64() * 1000.0;
    if imported.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err(format!("import_images failed: {imported}"));
    }

    let db_bytes = fs::metadata(&project_path).map(|m| m.len()).unwrap_or(0);
    let imported_count = imported["data"]["imported_images"].as_u64().unwrap_or(0);
    println!(
        "Project: {}\nImages: {} (hard_link: {:.1} ms, import_images: {:.1} ms, total: {:.1} ms)\nDB size: {:.2} MB",
        project_path.display(),
        imported_count,
        links_ms,
        import_ms,
        t_total.elapsed().as_secs_f64() * 1000.0,
        db_bytes as f64 / (1024.0 * 1024.0),
    );

    if cfg.cleanup {
        fs::remove_dir_all(&cfg.out_dir).map_err(|e| e.to_string())?;
    }
    Ok(())
}
