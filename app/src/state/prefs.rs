use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::theme::DEFAULT_UI_SCALE;

const MAX_RECENT_PROJECTS: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiPrefs {
    #[serde(default)]
    pub recent_projects: Vec<String>,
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
            recent_projects: Vec::new(),
            last_image_by_project: HashMap::new(),
            export_dir_by_project: HashMap::new(),
            source_width: default_source_width(),
            settings_width: default_settings_width(),
            gallery_height: default_gallery_height(),
            label_list_width: default_label_list_width(),
            ai_panel_open: true,
            ui_scale: DEFAULT_UI_SCALE,
        }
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
            .unwrap_or_default()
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

    pub fn remember_project(&mut self, project_path: &str) {
        let norm = project_path.to_lowercase();
        self.recent_projects.retain(|p| p.to_lowercase() != norm);
        self.recent_projects.insert(0, project_path.to_owned());
        self.recent_projects.truncate(MAX_RECENT_PROJECTS);
    }

    pub fn forget_project(&mut self, project_path: &str) {
        let norm = project_path.to_lowercase();
        self.recent_projects.retain(|p| p.to_lowercase() != norm);
    }

    #[allow(dead_code)]
    pub fn set_last_image(&mut self, project_path: &str, image_path: &str) {
        self.last_image_by_project
            .insert(project_path.to_lowercase(), image_path.to_owned());
    }

    #[allow(dead_code)]
    pub fn last_image(&self, project_path: &str) -> Option<&str> {
        self.last_image_by_project
            .get(&project_path.to_lowercase())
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
            prefs.remember_project(&format!(r"C:\proj\p{i}.ffproj"));
        }
        assert_eq!(prefs.recent_projects.len(), 8);
        assert_eq!(prefs.recent_projects[0], r"C:\proj\p9.ffproj");

        prefs.remember_project(r"C:\PROJ\P5.ffproj");
        assert_eq!(prefs.recent_projects.len(), 8);
        assert_eq!(prefs.recent_projects[0], r"C:\PROJ\P5.ffproj");

        prefs.set_last_image(r"C:\proj\p9.ffproj", r"C:\img\01.png");
        prefs.save(dir.path());

        let reloaded = UiPrefs::load(dir.path());
        assert_eq!(reloaded.recent_projects, prefs.recent_projects);
        assert_eq!(
            reloaded.last_image(r"C:\PROJ\P9.ffproj"),
            Some(r"C:\img\01.png")
        );
    }
}
