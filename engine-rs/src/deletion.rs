use std::collections::HashSet;
use std::path::{Path, PathBuf};

use rusqlite::{Transaction, params};
use serde_json::{Value, json};

use crate::error::{EngineError, EngineResult};
use crate::project_schema::{connect, is_frameforge_project, migrate};
use crate::sidecar::{ensure_state, json_path_for};
use crate::util::{has_ext, resolve_existing};

pub const MAX_DELETE: usize = 10_000;

#[cfg(windows)]
pub fn move_to_trash(paths: &[PathBuf]) -> EngineResult<()> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::UI::Shell::{
        FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT, SHFILEOPSTRUCTW,
        SHFileOperationW,
    };
    use windows::core::PCWSTR;

    let existing: Vec<&PathBuf> = paths.iter().filter(|p| p.exists()).collect();
    if existing.is_empty() {
        return Ok(());
    }

    let mut wide: Vec<u16> = Vec::new();
    for p in existing {
        let os: &OsStr = p.as_os_str();
        wide.extend(os.encode_wide());
        wide.push(0);
    }
    wide.push(0); // double null terminator

    let mut op = SHFILEOPSTRUCTW {
        hwnd: Default::default(),
        wFunc: FO_DELETE,
        pFrom: PCWSTR(wide.as_ptr()),
        pTo: PCWSTR::null(),
        fFlags: (FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI).0 as u16,
        fAnyOperationsAborted: Default::default(),
        hNameMappings: std::ptr::null_mut(),
        lpszProgressTitle: PCWSTR::null(),
    };

    let result = unsafe { SHFileOperationW(&mut op) };
    if result != 0 || op.fAnyOperationsAborted.as_bool() {
        return Err(EngineError::msg(format!(
            "Không chuyển được tệp vào Thùng rác (mã {result})."
        )));
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn move_to_trash(_paths: &[PathBuf]) -> EngineResult<()> {
    Err(EngineError::msg(
        "FrameForge chỉ hỗ trợ xóa vào Thùng rác trên Windows.",
    ))
}

/// Drops images and everything stored about them; boxes and candidates cascade.
pub(crate) fn forget_images(tx: &Transaction<'_>, image_paths: &[String]) -> EngineResult<()> {
    for sql in [
        "DELETE FROM images WHERE path = ?1",
        "DELETE FROM ai_inference_attempts WHERE image_path = ?1",
        "DELETE FROM sidecar_state WHERE image_path = ?1",
        "DELETE FROM image_digest_cache WHERE path = ?1",
    ] {
        let mut stmt = tx.prepare(sql)?;
        for path in image_paths {
            stmt.execute(params![path])?;
        }
    }
    Ok(())
}

pub fn delete_images(project_value: &str, image_paths_val: &Value) -> EngineResult<Value> {
    let Some(arr) = image_paths_val.as_array() else {
        return Err(EngineError::msg(format!(
            "Hãy chọn từ 1 đến {MAX_DELETE} ảnh để xóa."
        )));
    };
    if arr.is_empty() || arr.len() > MAX_DELETE {
        return Err(EngineError::msg(format!(
            "Hãy chọn từ 1 đến {MAX_DELETE} ảnh để xóa."
        )));
    }
    let mut image_paths = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str().filter(|s| !s.is_empty()) else {
            return Err(EngineError::msg("Đường dẫn ảnh không hợp lệ."));
        };
        image_paths.push(s.to_string());
    }

    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() || !is_frameforge_project(&project)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }

    let mut conn = connect(&project)?;
    migrate(&conn)?;
    ensure_state(&conn)?;
    crate::project_schema::ensure_image_digest_cache(&conn)?;

    let known: HashSet<String> = if image_paths.len() <= 500 {
        let marks = vec!["?"; image_paths.len()].join(",");
        let params_ref: Vec<&dyn rusqlite::ToSql> = image_paths
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&format!("SELECT path FROM images WHERE path IN ({marks})"))?;
        stmt.query_map(params_ref.as_slice(), |r| r.get(0))?
            .filter_map(Result::ok)
            .collect()
    } else {
        let mut stmt = conn.prepare("SELECT path FROM images")?;
        stmt.query_map([], |r| r.get(0))?
            .filter_map(Result::ok)
            .collect()
    };

    for p in &image_paths {
        if !known.contains(p) {
            return Err(EngineError::msg(format!(
                "Ảnh không thuộc dự án hiện tại: {p}"
            )));
        }
    }

    let mut files = Vec::with_capacity(image_paths.len() * 2);
    for p in &image_paths {
        files.push(Path::new(p).to_path_buf());
        files.push(json_path_for(p));
    }
    move_to_trash(&files)?;

    let tx = conn.transaction()?;
    forget_images(&tx, &image_paths)?;
    tx.commit()?;

    Ok(json!({
        "deleted": image_paths,
        "deleted_count": image_paths.len(),
    }))
}
