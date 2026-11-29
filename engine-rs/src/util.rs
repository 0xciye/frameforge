use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use chrono::Utc;
use sha2::{Digest, Sha256};

use crate::error::{EngineError, EngineResult};

pub fn utc_now_iso() -> String {
    Utc::now().to_rfc3339()
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

pub fn sha256_file(path: &Path) -> EngineResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn expand_user(value: &str) -> PathBuf {
    if let Some(rest) = value
        .strip_prefix("~/")
        .or_else(|| value.strip_prefix("~\\"))
    {
        if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
            return PathBuf::from(home).join(rest);
        }
    } else if value == "~" {
        if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(value)
}

pub fn resolve_existing(value: &str) -> EngineResult<PathBuf> {
    let expanded = expand_user(value);
    dunce::canonicalize(&expanded).map_err(EngineError::Io)
}

pub fn resolve_path(value: &str) -> EngineResult<PathBuf> {
    let expanded = expand_user(value);
    if let Ok(c) = dunce::canonicalize(&expanded) {
        return Ok(c);
    }
    let abs = if expanded.is_absolute() {
        expanded
    } else {
        std::env::current_dir()?.join(expanded)
    };
    if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
        if let Ok(canon_parent) = dunce::canonicalize(parent) {
            return Ok(canon_parent.join(name));
        }
    }
    Ok(abs)
}

pub fn app_data_dir() -> PathBuf {
    if let Some(configured) = std::env::var_os("FRAMEFORGE_APP_DATA") {
        if !configured.is_empty() {
            let s = configured.to_string_lossy();
            if let Ok(p) = resolve_path(&s) {
                return p;
            }
            return PathBuf::from(configured);
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("com.frameforge.desktop");
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join("AppData")
        .join("Local")
        .join("com.frameforge.desktop")
}

pub fn norm_case(s: &str) -> String {
    s.to_lowercase()
}

pub fn has_ext(path: &Path, expected_lower: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_lowercase()) == expected_lower)
        .unwrap_or(false)
}
