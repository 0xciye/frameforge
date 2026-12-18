use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::state::keymap::Keymap;
use crate::theme::DEFAULT_UI_SCALE;

const MAX_RECENT_FOLDERS: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiPrefs {
    #[serde(default, alias = "recent_projects")]
    pub recent_folders: Vec<String>,
    #[serde(default)]
    pub last_image_by_project: HashMap<String, String>,
    #[serde(default)]
    pub export_dir_by_project: HashMap<String, String>,
    #[serde(default = "default_source_width")]
    pub source_width: f32,
    #[serde(default = "default_settings_width")]
    pub settings_width: f32,
    #[serde(default = "default_gallery_height")]
    pub gallery_height: f32,
    #[serde(default = "default_label_list_width")]
    pub label_list_width: f32,
    #[serde(default = "default_true")]
    pub ai_panel_open: bool,
    #[serde(default = "default_ui_scale")]
    pub ui_scale: f32,
    #[serde(default)]
    pub keymap: Keymap,
}

fn default_source_width() -> f32 {
    226.0
}
fn default_settings_width() -> f32 {
    320.0
}
fn default_gallery_height() -> f32 {
    174.0
}
fn default_label_list_width() -> f32 {
    240.0
}
fn default_true() -> bool {
    true
}
fn default_ui_scale() -> f32 {
    DEFAULT_UI_SCALE
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            recent_folders: Vec::new(),
            last_image_by_project: HashMap::new(),
            export_dir_by_project: HashMap::new(),
            source_width: default_source_width(),
            settings_width: default_settings_width(),
            gallery_height: default_gallery_height(),
            label_list_width: default_label_list_width(),
            ai_panel_open: true,
            ui_scale: DEFAULT_UI_SCALE,
            keymap: Keymap::default(),
        }
    }
}

fn folder_of(path: &str) -> String {
    let p = Path::new(path);
    let is_file = p
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ffproj"));
    match p.parent() {
        Some(parent) if is_file => parent.to_string_lossy().into_owned(),
        _ => path.to_owned(),
    }
}

impl UiPrefs {
    pub fn prefs_path(app_data_dir: &Path) -> PathBuf {
        app_data_dir.join("ui-prefs.json")
    }

    pub fn load(app_data_dir: &Path) -> Self {
        let path = Self::prefs_path(app_data_dir);
        fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<UiPrefs>(&raw).ok())
            .map(UiPrefs::with_folder_keys)
            .unwrap_or_default()
    }

    /// Preferences written when a project was a `.ffproj` file now belong to the folder it was in.
    fn with_folder_keys(mut self) -> Self {
        let mut recent: Vec<String> = Vec::new();
        for path in std::mem::take(&mut self.recent_folders) {
            let folder = folder_of(&path);
            if !recent.iter().any(|r| r.eq_ignore_ascii_case(&folder)) {
                recent.push(folder);
            }
        }
        self.recent_folders = recent;
        for map in [
            &mut self.last_image_by_project,
            &mut self.export_dir_by_project,
        ] {
            for (key, value) in std::mem::take(map) {
                map.entry(folder_of(&key)).or_insert(value);
            }
        }
        self
    }

    pub fn save(&self, app_data_dir: &Path) {
        let path = Self::prefs_path(app_data_dir);
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let Ok(bytes) = serde_json::to_vec_pretty(self) else {
            return;
        };
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        if fs::write(&tmp, bytes).is_ok() && fs::rename(&tmp, &path).is_err() {
            let _ = fs::copy(&tmp, &path);
            let _ = fs::remove_file(&tmp);
        }
    }

    pub fn remember_folder(&mut self, folder: &str) {
        self.forget_folder(folder);
        self.recent_folders.insert(0, folder.to_owned());
        self.recent_folders.truncate(MAX_RECENT_FOLDERS);
    }

    pub fn forget_folder(&mut self, folder: &str) {
        let norm = folder.to_lowercase();
        self.recent_folders.retain(|p| p.to_lowercase() != norm);
    }

    pub fn set_last_image(&mut self, folder: &str, image_path: &str) {
        self.last_image_by_project
            .insert(folder.to_lowercase(), image_path.to_owned());
    }

    pub fn last_image(&self, folder: &str) -> Option<&str> {
        self.last_image_by_project
            .get(&folder.to_lowercase())
            .map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefs_remember_caps_at_8_and_persists_atomically() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut prefs = UiPrefs::default();
        for i in 0..10 {
            prefs.remember_folder(&format!(r"C:\anh\p{i}"));
        }
        assert_eq!(prefs.recent_folders.len(), 8);
        assert_eq!(prefs.recent_folders[0], r"C:\anh\p9");

        prefs.remember_folder(r"C:\ANH\P5");
        assert_eq!(prefs.recent_folders.len(), 8);
        assert_eq!(prefs.recent_folders[0], r"C:\ANH\P5");

        prefs.set_last_image(r"C:\anh\p9", r"C:\img\01.png");
        prefs.save(dir.path());

        let reloaded = UiPrefs::load(dir.path());
        assert_eq!(reloaded.recent_folders, prefs.recent_folders);
        assert_eq!(reloaded.last_image(r"C:\ANH\P9"), Some(r"C:\img\01.png"));
    }

    #[test]
    fn preferences_of_old_project_files_move_to_their_folder() {
        let dir = tempfile::TempDir::new().unwrap();
        fs::write(
            UiPrefs::prefs_path(dir.path()),
            r#"{"recent_projects":["C:\\anh\\anh.ffproj","C:\\anh"],
                "last_image_by_project":{"c:\\anh\\anh.ffproj":"C:\\anh\\1.png"}}"#,
        )
        .unwrap();
        let prefs = UiPrefs::load(dir.path());
        assert_eq!(prefs.recent_folders, [r"C:\anh"]);
        assert_eq!(prefs.last_image(r"C:\anh"), Some(r"C:\anh\1.png"));
    }
}
