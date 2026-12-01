use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::params;
use serde_json::{Value, json};

use crate::error::{EngineError, EngineResult};
use crate::project_schema::{connect, is_frameforge_project, migrate};
use crate::sidecar::ensure_state;
use crate::util::{has_ext, resolve_existing};
use crate::workspace::{is_skipped_dir, workspace_root};

pub const IMAGE_EXTENSIONS: &[&str] = &[".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"];
const MAX_INDEXED_FILES: usize = 2_000_000;
const PATH_TABLES: &[&str] = &[
    "annotations",
    "ai_negative_candidates",
    "ai_inference_attempts",
    "sidecar_state",
];

fn is_image_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    IMAGE_EXTENSIONS.iter().any(|ext| lower.ends_with(ext))
}

fn find_missing(paths: &[String]) -> Vec<String> {
    let mut by_folder: HashMap<String, Vec<String>> = HashMap::new();
    for p in paths {
        let parent = Path::new(p)
            .parent()
            .map(|d| d.to_string_lossy().into_owned())
            .unwrap_or_default();
        by_folder.entry(parent).or_default().push(p.clone());
    }
    let mut missing = Vec::new();
    for (folder, items) in by_folder {
        let Ok(entries) = fs::read_dir(&folder) else {
            missing.extend(items);
            continue;
        };
        let names: HashSet<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_lowercase())
            .collect();
        for p in items {
            let fname = Path::new(&p)
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if !names.contains(&fname) {
                missing.push(p);
            }
        }
    }
    missing
}

fn index_folder(root: &Path) -> HashMap<String, Vec<String>> {
    let mut index: HashMap<String, Vec<String>> = HashMap::new();
    let mut count = 0usize;
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(folder) = stack.pop() {
        if count >= MAX_INDEXED_FILES {
            break;
        }
        let Ok(entries) = fs::read_dir(&folder) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_dir() && !ft.is_symlink() {
                if !is_skipped_dir(&entry.path()) {
                    stack.push(entry.path());
                }
            } else if ft.is_file() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if is_image_name(&name) {
                    let path_str = entry.path().to_string_lossy().into_owned();
                    index.entry(name.to_lowercase()).or_default().push(path_str);
                    count += 1;
                    if count >= MAX_INDEXED_FILES {
                        break;
                    }
                }
            }
        }
    }
    index
}

fn split_parts_lower(path: &str) -> Vec<String> {
    path.replace('\\', "/")
        .split('/')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect()
}

fn pick_best(old: &str, candidates: &[String]) -> Option<String> {
    if candidates.len() == 1 {
        return Some(candidates[0].clone());
    }
    let old_parts = split_parts_lower(old);
    let old_parents = if old_parts.len() > 1 {
        &old_parts[..old_parts.len() - 1]
    } else {
        &[]
    };

    let mut scored: Vec<(usize, &String)> = candidates
        .iter()
        .map(|cand| {
            let new_parts = split_parts_lower(cand);
            let new_parents = if new_parts.len() > 1 {
                &new_parts[..new_parts.len() - 1]
            } else {
                &[]
            };
            let mut shared = 0usize;
            let limit = old_parents.len().min(new_parents.len());
            while shared < limit
                && old_parents[old_parents.len() - 1 - shared]
                    == new_parents[new_parents.len() - 1 - shared]
            {
                shared += 1;
            }
            (shared, cand)
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(a.1)));
    if scored[0].0 > scored[1].0 {
        Some(scored[0].1.clone())
    } else {
        None
    }
}

pub fn relocate_images(project_value: &str, root: Option<&str>) -> EngineResult<Value> {
    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() || !is_frameforge_project(&project)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    let search_root = match root.filter(|s| !s.is_empty()) {
        Some(r) => resolve_existing(r)?,
        None => {
            workspace_root(&project).ok_or_else(|| EngineError::msg("Thư mục ảnh không hợp lệ."))?
        }
    };
    if !search_root.is_dir() {
        return Err(EngineError::msg("Thư mục ảnh không hợp lệ."));
    }

    let mut conn = connect(&project)?;
    migrate(&conn)?;
    ensure_state(&conn)?;
    crate::project_schema::ensure_image_digest_cache(&conn)?;

    let paths: Vec<String> = {
        let mut stmt = conn.prepare("SELECT path FROM images")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    let missing = find_missing(&paths);
    if missing.is_empty() {
        return Ok(json!({
            "image_count": paths.len(),
            "missing_count": 0,
            "relocated_count": 0,
            "still_missing_count": 0,
            "ambiguous_count": 0,
            "root": search_root.to_string_lossy(),
        }));
    }

    let index = index_folder(&search_root);
    let mut known: HashSet<String> = paths.iter().cloned().collect();
    let mut moves: Vec<(String, String)> = Vec::new();
    let mut ambiguous = 0usize;

    for old in &missing {
        let fname = Path::new(old)
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let Some(cands_all) = index.get(&fname) else {
            continue;
        };
        let cands: Vec<String> = cands_all
            .iter()
            .filter(|p| !known.contains(*p))
            .cloned()
            .collect();
        if cands.is_empty() {
            continue;
        }
        match pick_best(old, &cands) {
            Some(new_path) => {
                known.insert(new_path.clone());
                moves.push((new_path, old.clone()));
            }
            None => ambiguous += 1,
        }
    }

    if !moves.is_empty() {
        conn.execute_batch("PRAGMA foreign_keys = OFF;")?;
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare("UPDATE images SET path = ?1 WHERE path = ?2")?;
            for (new_p, old_p) in &moves {
                stmt.execute(params![new_p, old_p])?;
            }
        }
        for table in PATH_TABLES {
            let mut stmt = tx.prepare(&format!(
                "UPDATE {table} SET image_path = ?1 WHERE image_path = ?2"
            ))?;
            for (new_p, old_p) in &moves {
                stmt.execute(params![new_p, old_p])?;
            }
        }
        {
            let mut stmt = tx.prepare("UPDATE image_digest_cache SET path = ?1 WHERE path = ?2")?;
            for (new_p, old_p) in &moves {
                stmt.execute(params![new_p, old_p])?;
            }
        }
        tx.commit()?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
    }

    Ok(json!({
        "image_count": paths.len(),
        "missing_count": missing.len(),
        "relocated_count": moves.len(),
        "still_missing_count": missing.len() - moves.len(),
        "ambiguous_count": ambiguous,
        "root": search_root.to_string_lossy(),
    }))
}
