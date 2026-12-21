use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ui::label::model_panel::{DEFAULT_CONFIDENCE_PERCENT, RegisteredModel};

pub const UHD_WIDTH: u32 = 3840;
pub const UHD_HEIGHT: u32 = 2160;
/// Only drops nearly empty crops; smears from mouse drags are found by the engine itself.
pub const DEFAULT_SHARPNESS_THRESHOLD: u32 = 20;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionOptions {
    #[serde(default = "default_interval")]
    pub interval: f64,
    #[serde(default = "default_interval_unit")]
    pub interval_unit: String,
    #[serde(default)]
    pub start_seconds: f64,
    #[serde(default)]
    pub end_seconds: Option<f64>,
    #[serde(default)]
    pub max_frames: u32,
    #[serde(default = "default_true")]
    pub filter_duplicates: bool,
    #[serde(default = "default_similarity")]
    pub similarity_threshold: f64,
    #[serde(default = "default_true")]
    pub filter_blurry: bool,
    #[serde(default = "default_true")]
    pub pick_sharpest_in_window: bool,
    #[serde(default = "default_blur")]
    pub blur_threshold: f64,
    /// Writes only the pictures in which the model sees an object.
    #[serde(default)]
    pub ai_filter: bool,
    #[serde(default)]
    pub ai_checkpoint: String,
    #[serde(default = "default_ai_confidence")]
    pub ai_confidence: f64,
    /// Objects to look for; empty means any class of the model.
    #[serde(default)]
    pub ai_class_names: Vec<String>,
    /// Smaller objects do not count, by the shorter side in pixels; models take crosshairs for
    /// distant people.
    #[serde(default)]
    pub ai_min_size: u32,
    #[serde(default = "default_crop_mode")]
    pub crop_mode: String,
    #[serde(default = "default_size")]
    pub output_width: u32,
    #[serde(default = "default_size")]
    pub output_height: u32,
    #[serde(default = "default_overlap")]
    pub overlap_x: f64,
    #[serde(default = "default_overlap")]
    pub overlap_y: f64,
    #[serde(default = "default_padding")]
    pub padding_color: String,
    #[serde(default = "default_format")]
    pub image_format: String,
    #[serde(default = "default_quality")]
    pub jpeg_quality: u32,
    #[serde(default = "default_existing")]
    pub existing_file_behavior: String,
}

fn default_interval() -> f64 {
    10.0
}
fn default_interval_unit() -> String {
    "frames".to_owned()
}
fn default_true() -> bool {
    true
}
fn default_similarity() -> f64 {
    5.0
}
fn default_blur() -> f64 {
    DEFAULT_SHARPNESS_THRESHOLD as f64
}
fn default_ai_confidence() -> f64 {
    DEFAULT_CONFIDENCE_PERCENT as f64 / 100.0
}
fn default_crop_mode() -> String {
    "center".to_owned()
}
fn default_size() -> u32 {
    320
}
fn default_overlap() -> f64 {
    0.2
}
fn default_padding() -> String {
    "#000000".to_owned()
}
fn default_format() -> String {
    "png".to_owned()
}
fn default_quality() -> u32 {
    92
}
fn default_existing() -> String {
    "skip".to_owned()
}

impl Default for ExtractionOptions {
    fn default() -> Self {
        Self {
            interval: default_interval(),
            interval_unit: default_interval_unit(),
            start_seconds: 0.0,
            end_seconds: None,
            max_frames: 0,
            filter_duplicates: true,
            similarity_threshold: default_similarity(),
            filter_blurry: true,
            pick_sharpest_in_window: true,
            blur_threshold: default_blur(),
            ai_filter: false,
            ai_checkpoint: String::new(),
            ai_confidence: default_ai_confidence(),
            ai_class_names: Vec::new(),
            ai_min_size: 0,
            crop_mode: default_crop_mode(),
            output_width: default_size(),
            output_height: default_size(),
            overlap_x: default_overlap(),
            overlap_y: default_overlap(),
            padding_color: default_padding(),
            image_format: default_format(),
            jpeg_quality: default_quality(),
            existing_file_behavior: default_existing(),
        }
    }
}

impl ExtractionOptions {
    pub fn from_project_settings(value: &Value) -> Self {
        serde_json::from_value::<Self>(value.clone()).unwrap_or_default()
    }

    pub fn to_json_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| json!({}))
    }

    /// The chosen filter model, or the first usable one when it is not set or was deleted.
    pub fn ai_model<'a>(&self, models: &'a [RegisteredModel]) -> Option<&'a RegisteredModel> {
        let mut usable = models.iter().filter(|m| m.is_usable());
        usable
            .clone()
            .find(|m| m.checkpoint_path.as_deref() == Some(self.ai_checkpoint.as_str()))
            .or_else(|| usable.next())
    }

    /// Points the filter at `model`, dropping wanted classes it does not know.
    pub fn use_ai_model(&mut self, model: &RegisteredModel) {
        self.ai_checkpoint = model.checkpoint_path.clone().unwrap_or_default();
        self.ai_class_names
            .retain(|name| model.class_names.contains(name));
    }

    pub fn min_output_size(&self) -> u32 {
        if self.crop_mode == "center" { 1 } else { 16 }
    }

    pub fn is_crop_size_valid(&self) -> bool {
        let min = self.min_output_size();
        self.output_width >= min
            && self.output_width <= UHD_WIDTH
            && self.output_height >= min
            && self.output_height <= UHD_HEIGHT
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ExtractionProgress {
    #[serde(default)]
    pub source_index: usize,
    #[serde(default)]
    pub source_total: usize,
    #[serde(default)]
    pub source_name: String,
    #[serde(default)]
    pub frame_index: i64,
    #[serde(default)]
    pub frame_start: Option<i64>,
    #[serde(default)]
    pub frame_end: Option<i64>,
    #[serde(default)]
    pub exported_images: usize,
    #[serde(default)]
    pub duplicate_crops: usize,
    #[serde(default)]
    pub blurry_crops: usize,
    #[serde(default)]
    pub empty_crops: usize,
    #[serde(default)]
    pub skipped_files: usize,
}

impl ExtractionProgress {
    pub fn fraction(&self) -> f32 {
        if self.source_total == 0 {
            return 0.0;
        }
        let completed = self.source_index.saturating_sub(1) as f32;
        let source_frac = if self.frame_index < 0 {
            1.0
        } else if let Some(end) = self.frame_end {
            let start = self.frame_start.unwrap_or(0);
            let span = end - start;
            if span > 0 {
                ((self.frame_index - start) as f32 / span as f32).clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        ((completed + source_frac) / (self.source_total as f32)).clamp(0.0, 1.0)
    }
}
