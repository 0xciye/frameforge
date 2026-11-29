#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

pub const MAX_BULK_PATHS: usize = 10_000;

pub fn validate_extension(path: &Path, expected_ext: &str) -> Result<(), String> {
    let ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(expected_ext));
    if ok {
        Ok(())
    } else {
        Err(format!("Tệp phải có phần mở rộng .{expected_ext}."))
    }
}

pub fn validate_path_limit(paths: &[PathBuf]) -> Result<(), String> {
    if paths.is_empty() || paths.len() > MAX_BULK_PATHS {
        return Err(format!(
            "Chỉ cho phép từ 1 đến {MAX_BULK_PATHS} đường dẫn mỗi lượt."
        ));
    }
    Ok(())
}

pub fn canonical_allowed_directory(
    dir: &Path,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, String> {
    if !dir.is_absolute() {
        return Err("Thư mục cần mở phải là đường dẫn tuyệt đối.".to_owned());
    }
    let canonical = dunce::canonicalize(dir)
        .map_err(|err| format!("Thư mục không tồn tại hoặc không truy cập được: {err}"))?;
    if !canonical.is_dir() {
        return Err("Đường dẫn không phải là thư mục hợp lệ.".to_owned());
    }
    let allowed = allowed_roots.iter().any(|root| {
        dunce::canonicalize(root).is_ok_and(|canon_root| canonical.starts_with(&canon_root))
    });
    if !allowed {
        return Err(
            "Chỉ cho phép mở thư mục nằm trong thư mục dự án hoặc thư mục xuất.".to_owned(),
        );
    }
    Ok(canonical)
}

#[allow(dead_code)]
pub fn open_directory_in_explorer(dir: &Path, allowed_roots: &[PathBuf]) -> Result<(), String> {
    let canonical = canonical_allowed_directory(dir, allowed_roots)?;
    Command::new("explorer.exe")
        .arg(&canonical)
        .spawn()
        .map_err(|err| format!("Không mở được Explorer: {err}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_directory_rejects_outside_allowed_roots() {
        let allowed_root = tempfile::TempDir::new().unwrap();
        let outside_root = tempfile::TempDir::new().unwrap();
        let sub = allowed_root.path().join("exports");
        std::fs::create_dir_all(&sub).unwrap();

        let ok = canonical_allowed_directory(&sub, &[allowed_root.path().to_path_buf()]);
        assert!(ok.is_ok());
        assert!(!ok.unwrap().to_string_lossy().starts_with(r"\\?\"));

        let err =
            canonical_allowed_directory(outside_root.path(), &[allowed_root.path().to_path_buf()]);
        assert!(err.is_err());
    }

    #[test]
    fn extension_and_path_limit_checks_enforce_rules() {
        assert!(validate_extension(Path::new("model.onnx"), "onnx").is_ok());
        assert!(validate_extension(Path::new("model.pt"), "onnx").is_err());
        assert!(validate_extension(Path::new("demo.ffproj"), "ffproj").is_ok());
        assert!(validate_extension(Path::new("demo.db"), "ffproj").is_err());

        assert!(validate_path_limit(&[]).is_err());
        let ok_list = vec![PathBuf::from("a.png"); 10];
        assert!(validate_path_limit(&ok_list).is_ok());
        let too_many = vec![PathBuf::from("a.png"); MAX_BULK_PATHS + 1];
        assert!(validate_path_limit(&too_many).is_err());
    }
}
