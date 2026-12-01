//! A folder of images is the project. FrameForge keeps its database inside the folder, in the hidden
//! `.frameforge` directory, and follows the files the user adds, moves or removes.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rayon::prelude::*;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use crate::deletion::forget_images;
use crate::error::{EngineError, EngineResult};
use crate::labelme::import_new_images;
use crate::media::{is_image_ext, is_video_ext, probe_media};
use crate::project_schema::{connect, ensure_image_digest_cache, is_frameforge_project, migrate};
use crate::project_store::create_project;
use crate::relocate::relocate_images;
use crate::sidecar::{self, ensure_state};
use crate::util::{has_ext, norm_case, resolve_existing};

pub const STATE_DIR: &str = ".frameforge";
const STATE_FILE: &str = "project.ffproj";
const MAX_FILES: usize = 500_000;

/// Folder the project's images live in.
pub fn workspace_root(project: &Path) -> Option<PathBuf> {
    let parent = project.parent()?;
    if is_state_dir(parent) {
        parent.parent().map(Path::to_path_buf)
    } else {
        Some(parent.to_path_buf())
    }
}

fn is_state_dir(dir: &Path) -> bool {
    dir.file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case(STATE_DIR))
}

/// Hidden directories and datasets FrameForge exported into the folder are not part of the workspace.
pub(crate) fn is_skipped_dir(dir: &Path) -> bool {
    dir.file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with('.'))
        || (dir.join("data.yaml").is_file() && dir.join("manifest.json").is_file())
}

pub struct MediaFile {
    pub path: PathBuf,
    pub size: u64,
}

/// Every image and video under `root`, in folder then name order.
pub fn list_media(root: &Path) -> EngineResult<(Vec<MediaFile>, Vec<MediaFile>)> {
    let mut images = Vec::new();
    let mut videos = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if dir == root => return Err(EngineError::Io(err)),
            Err(_) => continue,
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        let mut folders = Vec::new();
        for entry in entries {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if kind.is_dir() && !kind.is_symlink() {
                if !is_skipped_dir(&path) {
                    folders.push(path);
                }
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let target = if is_image_ext(&path) {
                &mut images
            } else if is_video_ext(&path) {
                &mut videos
            } else {
                continue;
            };
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            target.push(MediaFile { path, size });
        }
        if images.len() + videos.len() > MAX_FILES {
            return Err(EngineError::msg(format!(
                "Thư mục có hơn {MAX_FILES} ảnh và video; hãy chọn thư mục nhỏ hơn."
            )));
        }
        folders.reverse();
        pending.extend(folders);
    }
    Ok((images, videos))
}

#[cfg(windows)]
fn hide(dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::{FILE_ATTRIBUTE_HIDDEN, SetFileAttributesW};
    use windows::core::PCWSTR;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: `wide` is a NUL-terminated path that outlives the call.
    let _ = unsafe { SetFileAttributesW(PCWSTR(wide.as_ptr()), FILE_ATTRIBUTE_HIDDEN) };
}

#[cfg(not(windows))]
fn hide(_dir: &Path) {}

/// Project file from an older version lying in the folder: the one named after it, else the newest.
fn legacy_project(folder: &Path) -> Option<PathBuf> {
    let mut found: Vec<(bool, SystemTime, PathBuf)> = fs::read_dir(folder)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !has_ext(&path, ".ffproj") || !is_frameforge_project(&path).unwrap_or(false) {
                return None;
            }
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            let same_name = path.file_stem() == folder.file_name();
            Some((same_name, modified, path))
        })
        .collect();
    found.sort();
    found.pop().map(|(_, _, path)| path)
}

/// Opens a folder as a workspace, creating its database or adopting an older `.ffproj` on first use.
pub fn open_workspace(path_value: &str) -> EngineResult<Value> {
    let given = resolve_existing(path_value)
        .map_err(|_| EngineError::msg(format!("Không tìm thấy thư mục: {path_value}")))?;
    let (folder, explicit) = if given.is_dir() {
        if is_state_dir(&given) {
            (given.parent().map(Path::to_path_buf), None)
        } else {
            (Some(given), None)
        }
    } else if has_ext(&given, ".ffproj") {
        let inside = given.parent().is_some_and(is_state_dir);
        (workspace_root(&given), (!inside).then_some(given))
    } else {
        return Err(EngineError::msg("Hãy chọn một thư mục ảnh."));
    };
    let Some(folder) = folder.filter(|f| f.parent().is_some()) else {
        return Err(EngineError::msg(
            "Hãy chọn một thư mục ảnh, không chọn cả ổ đĩa.",
        ));
    };
    let name = folder
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "FrameForge".to_owned());

    let state_dir = folder.join(STATE_DIR);
    let project = state_dir.join(STATE_FILE);
    let mut adopted_from = None;
    let mut created = false;
    if project.is_file() {
        if !is_frameforge_project(&project)? {
            return Err(EngineError::msg(
                "Dữ liệu FrameForge trong thư mục bị hỏng (.frameforge).",
            ));
        }
    } else {
        fs::create_dir_all(&state_dir)?;
        hide(&state_dir);
        match explicit.or_else(|| legacy_project(&folder)) {
            Some(legacy) => {
                if !is_frameforge_project(&legacy)? {
                    return Err(EngineError::msg(
                        "Tệp đã chọn không phải là dự án FrameForge hợp lệ.",
                    ));
                }
                // Opening once rolls back an interrupted write before the single file is moved.
                migrate(&connect(&legacy)?)?;
                fs::rename(&legacy, &project).map_err(|err| {
                    EngineError::msg(format!(
                        "Không chuyển được dự án cũ {}: {err}",
                        legacy.to_string_lossy()
                    ))
                })?;
                adopted_from = Some(legacy.to_string_lossy().into_owned());
            }
            None => {
                create_project(&project.to_string_lossy(), &name)?;
                created = true;
            }
        }
    }
    Ok(json!({
        "project_path": project.to_string_lossy(),
        "folder": folder.to_string_lossy(),
        "name": name,
        "created": created,
        "adopted_from": adopted_from,
    }))
}

fn open_project(project_value: &str) -> EngineResult<(PathBuf, PathBuf, Connection)> {
    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() || !is_frameforge_project(&project)? {
        return Err(EngineError::msg("Thư mục chưa được mở bằng FrameForge."));
    }
    let root =
        workspace_root(&project).ok_or_else(|| EngineError::msg("Thư mục ảnh không hợp lệ."))?;
    let conn = connect(&project)?;
    migrate(&conn)?;
    ensure_state(&conn)?;
    ensure_image_digest_cache(&conn)?;
    Ok((project, root, conn))
}

fn root_prefix(root: &Path) -> String {
    let mut prefix = norm_case(&root.to_string_lossy());
    if !prefix.ends_with('\\') {
        prefix.push('\\');
    }
    prefix
}

fn image_paths(conn: &Connection) -> EngineResult<Vec<String>> {
    let mut stmt = conn.prepare("SELECT path FROM images")?;
    Ok(stmt
        .query_map([], |r| r.get(0))?
        .collect::<Result<Vec<_>, _>>()?)
}

/// Brings the database in line with the files in the folder. `labels` also re-reads the JSON files
/// other tools may have edited.
pub fn sync_workspace(project_value: &str, labels: bool) -> EngineResult<Value> {
    let (project, root, mut conn) = open_project(project_value)?;
    let prefix = root_prefix(&root);
    let (images, videos) = list_media(&root)?;
    let on_disk: HashSet<String> = images
        .iter()
        .map(|f| norm_case(&f.path.to_string_lossy()))
        .collect();
    let missing_in_folder = |paths: &[String]| -> Vec<String> {
        paths
            .iter()
            .filter(|p| {
                let key = norm_case(p);
                key.starts_with(&prefix) && !on_disk.contains(&key)
            })
            .cloned()
            .collect()
    };

    let mut known = image_paths(&conn)?;
    let mut relocated = 0;
    if labels || !missing_in_folder(&known).is_empty() {
        let moved = relocate_images(&project.to_string_lossy(), None)?;
        relocated = moved["relocated_count"].as_u64().unwrap_or(0);
        if relocated > 0 {
            known = image_paths(&conn)?;
        }
    }

    let removed = missing_in_folder(&known);
    if !removed.is_empty() {
        let tx = conn.transaction()?;
        forget_images(&tx, &removed)?;
        tx.commit()?;
        let gone: HashSet<&String> = removed.iter().collect();
        known.retain(|p| !gone.contains(p));
    }

    let known_keys: HashSet<String> = known.iter().map(|p| norm_case(p)).collect();
    let new_images: Vec<PathBuf> = images
        .iter()
        .filter(|f| !known_keys.contains(&norm_case(&f.path.to_string_lossy())))
        .map(|f| f.path.clone())
        .collect();
    let imported = import_new_images(&mut conn, &new_images, false)?;

    let mut updated_labels = 0;
    if labels {
        let synced = sidecar::sync_conn(&mut conn, None, false, &[])?;
        updated_labels = synced["read_images"].as_array().map_or(0, Vec::len);
    }

    let (added_sources, removed_sources, source_errors) =
        sync_sources(&mut conn, &prefix, &images, &videos)?;

    let mut errors = imported.errors;
    errors.extend(source_errors);
    let error_count = errors.len();
    errors.truncate(50);
    let added = imported.imported.len();
    Ok(json!({
        "image_count": known.len() + added,
        "added_images": added,
        "labeled_images": imported.labeled_images,
        "removed_images": removed.len(),
        "relocated_images": relocated,
        "updated_labels": updated_labels,
        "added_sources": added_sources,
        "removed_sources": removed_sources,
        "changed": added > 0
            || !removed.is_empty()
            || relocated > 0
            || updated_labels > 0
            || added_sources > 0
            || removed_sources > 0,
        "errors": errors,
        "error_count": error_count,
    }))
}

/// The source list mirrors the folder; sources elsewhere are kept as the user added them.
fn sync_sources(
    conn: &mut Connection,
    prefix: &str,
    images: &[MediaFile],
    videos: &[MediaFile],
) -> EngineResult<(usize, usize, Vec<Value>)> {
    let sizes: HashMap<String, (i64, i64)> = {
        let mut stmt = conn.prepare("SELECT path, width, height FROM images")?;
        stmt.query_map([], |r| {
            Ok((norm_case(&r.get::<_, String>(0)?), (r.get(1)?, r.get(2)?)))
        })?
        .collect::<Result<_, _>>()?
    };
    let stored: Vec<String> = {
        let mut stmt = conn.prepare("SELECT path FROM sources")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    let on_disk: HashSet<String> = images
        .iter()
        .chain(videos)
        .map(|f| norm_case(&f.path.to_string_lossy()))
        .collect();
    let gone: Vec<&String> = stored
        .iter()
        .filter(|p| {
            let key = norm_case(p);
            key.starts_with(prefix) && !on_disk.contains(&key)
        })
        .collect();
    let stored_keys: HashSet<String> = stored.iter().map(|p| norm_case(p)).collect();

    let mut errors = Vec::new();
    let mut added: Vec<Value> = Vec::new();
    let probed: Vec<(String, EngineResult<Value>)> = videos
        .par_iter()
        .map(|f| f.path.to_string_lossy().into_owned())
        .filter(|p| !stored_keys.contains(&norm_case(p)))
        .map(|p| {
            let info = probe_media(&p);
            (p, info)
        })
        .collect();
    for (path, info) in probed {
        match info {
            Ok(info) => added.push(info),
            Err(err) => errors.push(json!({ "path": path, "message": err.to_string() })),
        }
    }
    for file in images {
        let path = file.path.to_string_lossy();
        let key = norm_case(&path);
        if stored_keys.contains(&key) {
            continue;
        }
        let Some(&(width, height)) = sizes.get(&key) else {
            continue;
        };
        added.push(json!({
            "path": path,
            "name": file.path.file_name().map(|n| n.to_string_lossy()),
            "kind": "image",
            "width": width,
            "height": height,
            "fps": Value::Null,
            "frame_count": 1,
            "duration_seconds": 0,
            "size_bytes": file.size,
        }));
    }
    if gone.is_empty() && added.is_empty() {
        return Ok((0, 0, errors));
    }

    let tx = conn.transaction()?;
    {
        let mut delete = tx.prepare("DELETE FROM sources WHERE path = ?1")?;
        for path in &gone {
            delete.execute(params![path])?;
        }
        let mut position: i64 =
            tx.query_row("SELECT COALESCE(MAX(position), -1) FROM sources", [], |r| {
                r.get(0)
            })?;
        let mut insert = tx.prepare(
            "INSERT OR REPLACE INTO sources(path, position, kind, metadata_json) VALUES(?1, ?2, ?3, ?4)",
        )?;
        for source in &added {
            position += 1;
            insert.execute(params![
                source["path"].as_str(),
                position,
                source["kind"].as_str(),
                serde_json::to_string(source)?
            ])?;
        }
    }
    tx.commit()?;
    Ok((added.len(), gone.len(), errors))
}

/// Saves the extraction settings and the sources outside the folder; the rest follows the folder.
pub fn save_workspace(
    project_value: &str,
    settings: &Value,
    sources: &Value,
) -> EngineResult<Value> {
    let (Some(settings), Some(sources)) = (settings.as_object(), sources.as_array()) else {
        return Err(EngineError::msg("Cài đặt thư mục không hợp lệ."));
    };
    let (_, root, mut conn) = open_project(project_value)?;
    let prefix = root_prefix(&root);
    let stored: Vec<String> = {
        let mut stmt = conn.prepare("SELECT path FROM sources")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    let outside = |path: &str| !norm_case(path).starts_with(&prefix);

    let tx = conn.transaction()?;
    tx.execute("DELETE FROM project_settings", [])?;
    for (key, value) in settings {
        tx.execute(
            "INSERT INTO project_settings(key, value_json) VALUES(?1, ?2)",
            params![key, serde_json::to_string(value)?],
        )?;
    }
    for path in stored.iter().filter(|p| outside(p)) {
        tx.execute("DELETE FROM sources WHERE path = ?1", params![path])?;
    }
    let mut position: i64 =
        tx.query_row("SELECT COALESCE(MAX(position), -1) FROM sources", [], |r| {
            r.get(0)
        })?;
    for source in sources {
        let Some(path) = source["path"]
            .as_str()
            .filter(|p| !p.is_empty() && outside(p))
        else {
            continue;
        };
        position += 1;
        tx.execute(
            "INSERT OR REPLACE INTO sources(path, position, kind, metadata_json) VALUES(?1, ?2, ?3, ?4)",
            params![
                path,
                position,
                source["kind"].as_str().unwrap_or("unknown"),
                serde_json::to_string(source)?
            ],
        )?;
    }
    tx.commit()?;
    Ok(json!({ "saved": true }))
}
