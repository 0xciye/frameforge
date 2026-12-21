use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const PROJECT_SETTINGS_VERSION: i64 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Annotation {
    pub id: String,
    pub class_id: usize,
    pub x_min: f64,
    pub y_min: f64,
    pub x_max: f64,
    pub y_max: f64,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default = "default_manual_source")]
    pub source: String,
    #[serde(default = "default_reviewed")]
    pub review_status: String,
    #[serde(default)]
    pub source_model_id: Option<String>,
    #[serde(default)]
    pub checkpoint_sha256: Option<String>,
}

fn default_manual_source() -> String {
    "manual".to_owned()
}

fn default_reviewed() -> String {
    "reviewed".to_owned()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NegativeCandidate {
    pub id: String,
    pub source_model_id: String,
    pub checkpoint_sha256: String,
    pub image_fingerprint: String,
    pub review_status: String,
    pub created_at: String,
    #[serde(default)]
    pub reviewed_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceAttempt {
    pub source_model_id: String,
    pub checkpoint_sha256: String,
    pub image_fingerprint: String,
    pub skipped_large_objects: i64,
    #[serde(default)]
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropRect {
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaSource {
    pub path: String,
    pub name: String,
    pub kind: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub fps: Option<f64>,
    #[serde(default)]
    pub frame_count: Option<u64>,
    #[serde(default)]
    pub duration_seconds: Option<f64>,
    #[serde(default)]
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectImage {
    pub path: String,
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub frame_index: Option<i64>,
    #[serde(default)]
    pub timestamp_seconds: Option<f64>,
    #[serde(default)]
    pub crop_rect: Option<CropRect>,
    #[serde(default)]
    pub sharpness_score: Option<f64>,
    #[serde(default)]
    pub extraction_settings: Option<Value>,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_ready")]
    pub status: String,
    #[serde(default)]
    pub annotations: Vec<Annotation>,
    #[serde(default)]
    pub negative_candidates: Vec<NegativeCandidate>,
    #[serde(default)]
    pub inference_attempts: Vec<InferenceAttempt>,
}

fn default_ready() -> String {
    "ready".to_owned()
}

impl Annotation {
    /// An AI suggestion nobody has approved or rejected yet.
    pub fn is_pending_ai(&self) -> bool {
        self.source == "ai" && self.review_status == "needs_review"
    }
}

impl ProjectImage {
    /// The video this image was cut from; `None` for pictures put into the folder by hand.
    pub fn video_source(&self) -> Option<&str> {
        self.source_path
            .as_deref()
            .filter(|source| *source != self.path)
            .filter(|source| frameforge_engine::media::is_video_ext(std::path::Path::new(source)))
    }

    pub fn file_name(&self) -> &str {
        let p = self.path.as_str();
        let sep = p.rfind(['\\', '/']);
        sep.map_or(p, |i| &p[i + 1..])
    }

    pub fn has_pending_ai(&self) -> bool {
        self.annotations.iter().any(Annotation::is_pending_ai)
    }

    pub fn has_pending_negative(&self) -> bool {
        self.negative_candidates
            .iter()
            .any(|c| c.review_status == "needs_review")
    }

    pub fn active_box_count(&self) -> usize {
        self.annotations
            .iter()
            .filter(|a| a.review_status != "rejected")
            .count()
    }

    /// Boxes the user drew or approved, i.e. work an AI overwrite would destroy.
    pub fn human_box_count(&self) -> usize {
        self.annotations
            .iter()
            .filter(|a| match a.source.as_str() {
                "ai" => a.review_status == "reviewed",
                _ => true,
            })
            .count()
    }

    pub fn is_todo(&self) -> bool {
        self.status != "reviewed" || self.has_pending_ai() || self.has_pending_negative()
    }

    pub fn is_reviewed_clean(&self) -> bool {
        self.status == "reviewed" && !self.has_pending_ai() && !self.has_pending_negative()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectState {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default = "default_project_name")]
    pub name: String,
    #[serde(default = "default_settings_version")]
    pub settings_version: i64,
    #[serde(default)]
    pub settings_migrated: bool,
    #[serde(default)]
    pub sources: Vec<MediaSource>,
    #[serde(default = "default_settings_obj")]
    pub settings: Value,
    #[serde(default)]
    pub images: Vec<ProjectImage>,
    #[serde(default)]
    pub class_names: Vec<String>,
}

fn default_project_name() -> String {
    "Chưa mở thư mục".to_owned()
}

fn default_settings_version() -> i64 {
    PROJECT_SETTINGS_VERSION
}

fn default_settings_obj() -> Value {
    json!({})
}

impl Default for ProjectState {
    fn default() -> Self {
        Self {
            id: None,
            name: default_project_name(),
            settings_version: PROJECT_SETTINGS_VERSION,
            settings_migrated: false,
            sources: Vec::new(),
            settings: json!({}),
            images: Vec::new(),
            class_names: Vec::new(),
        }
    }
}

impl ProjectState {
    pub fn todo_count(&self) -> usize {
        self.images.iter().filter(|img| img.is_todo()).count()
    }

    pub fn reviewed_count(&self) -> usize {
        self.images
            .iter()
            .filter(|img| img.is_reviewed_clean())
            .count()
    }

    pub fn has_any_labels_or_candidates(&self) -> bool {
        self.images
            .iter()
            .any(|img| !img.annotations.is_empty() || !img.negative_candidates.is_empty())
    }
}

#[derive(Debug, Default)]
pub struct MergedExtraction {
    /// Images whose file was replaced, so anything cached for them is stale.
    pub overwritten: Vec<String>,
    /// How many of those lost labels or a review.
    pub overwritten_labeled: usize,
}

impl ProjectState {
    pub fn video_paths(&self) -> Vec<&str> {
        self.sources
            .iter()
            .filter(|s| s.kind == "video")
            .map(|s| s.path.as_str())
            .collect()
    }

    /// Adds the images an extraction wrote. A replaced file loses the labels of its old picture.
    pub fn merge_extracted(&mut self, report: &Value) -> MergedExtraction {
        let settings = report.get("extraction_settings");
        let mut known: HashMap<String, usize> = self
            .images
            .iter()
            .enumerate()
            .map(|(i, img)| (img.path.clone(), i))
            .collect();
        let mut merged = MergedExtraction::default();
        let written = report.get("images").and_then(Value::as_array);
        for item in written.into_iter().flatten() {
            let Ok(mut image) = serde_json::from_value::<ProjectImage>(item.clone()) else {
                continue;
            };
            image.extraction_settings = settings.cloned();
            let overwritten = item.get("overwritten").and_then(Value::as_bool) == Some(true);
            let previous = known.get(&image.path).map(|&idx| &mut self.images[idx]);
            if overwritten {
                merged.overwritten.push(image.path.clone());
            }
            match previous {
                Some(slot) if overwritten => {
                    if !slot.annotations.is_empty()
                        || !slot.negative_candidates.is_empty()
                        || slot.status == "reviewed"
                    {
                        merged.overwritten_labeled += 1;
                    }
                    *slot = image;
                }
                Some(slot) => {
                    image.status = std::mem::take(&mut slot.status);
                    image.annotations = std::mem::take(&mut slot.annotations);
                    image.negative_candidates = std::mem::take(&mut slot.negative_candidates);
                    image.inference_attempts = std::mem::take(&mut slot.inference_attempts);
                    *slot = image;
                }
                None => {
                    known.insert(image.path.clone(), self.images.len());
                    self.images.push(image);
                }
            }
        }
        merged
    }
}

/// File name of `path`, with its folder in front when another of `paths` has the same name.
pub fn telling_name<'a>(path: &'a str, paths: impl Iterator<Item = &'a str>) -> &'a str {
    let name = |path: &'a str| path.rsplit(['\\', '/']).next().unwrap_or(path);
    let own = name(path);
    let shared = { paths }.any(|other| other != path && name(other).eq_ignore_ascii_case(own));
    if !shared {
        return own;
    }
    let folder = path[..path.len() - own.len()].trim_end_matches(['\\', '/']);
    &path[folder.len() - name(folder).len()..]
}

/// Where frames of the open folder's videos go unless another directory is chosen.
pub fn default_frames_dir(folder: &str) -> String {
    Path::new(folder)
        .join(format!("{}_frames", folder_name(folder)))
        .to_string_lossy()
        .into_owned()
}

/// Whether `path` lies inside `folder`; Windows paths compare without case.
pub fn is_inside(folder: &str, path: &str) -> bool {
    let folder = folder.trim_end_matches(['\\', '/']).to_lowercase();
    path.to_lowercase()
        .strip_prefix(&folder)
        .is_some_and(|rest| rest.starts_with(['\\', '/']))
}

pub fn folder_name(folder: &str) -> String {
    Path::new(folder)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(folder)
        .to_owned()
}

pub fn shorten_middle(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars || max_chars < 6 {
        return text.to_owned();
    }
    let keep = max_chars - 1;
    let head = keep / 2;
    let tail = keep - head;
    let mut out = String::with_capacity(max_chars + 4);
    out.extend(&chars[..head]);
    out.push('…');
    out.extend(&chars[chars.len() - tail..]);
    out
}

pub fn format_vi_count(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, &b) in bytes.iter().enumerate() {
        if idx > 0 && (bytes.len() - idx).is_multiple_of(3) {
            out.push('.');
        }
        out.push(b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_paths_and_number_formatting() {
        assert_eq!(folder_name(r"C:\data\valorant"), "valorant");
        assert!(is_inside(
            r"C:\data\valorant",
            r"c:\Data\valorant\con\a.png"
        ));
        assert!(!is_inside(r"C:\data\valorant", r"C:\data\valorant2\a.png"));
        assert_eq!(format_vi_count(4215), "4.215");
        assert_eq!(format_vi_count(100000), "100.000");
        assert_eq!(format_vi_count(95), "95");
    }

    #[test]
    fn files_with_the_same_name_show_their_folder() {
        let paths = [r"C:\g\a\clip.mp4", r"C:\g\b\Clip.mp4", r"C:\g\x.mp4"];
        let names = paths.map(|path| telling_name(path, paths.into_iter()));
        assert_eq!(names, [r"a\clip.mp4", r"b\Clip.mp4", "x.mp4"]);
    }
}
