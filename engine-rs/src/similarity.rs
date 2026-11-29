use image::{GrayImage, RgbImage, imageops};
use serde_json::Value;

use crate::error::{EngineError, EngineResult};

pub const SIGNATURE_SIZE: u32 = 32;
pub const DEFAULT_SIMILARITY_THRESHOLD: f64 = 5.0;

fn reflect101(idx: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    while i < 0 || i >= len {
        if i < 0 {
            i = -i;
        }
        if i >= len {
            i = 2 * len - 2 - i;
        }
    }
    i as usize
}

/// Variance of the 3x3 Laplacian (OpenCV CV_16S kernel [0,1,0; 1,-4,1; 0,1,0] with BORDER_REFLECT_101).
pub fn gray_sharpness(gray: &GrayImage) -> f64 {
    let w = gray.width() as usize;
    let h = gray.height() as usize;
    let n = w * h;
    if n == 0 {
        return 0.0;
    }
    let raw = gray.as_raw();
    let wi = w as isize;
    let hi = h as isize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for y in 0..h {
        let ym1 = reflect101(y as isize - 1, hi) * w;
        let y0 = y * w;
        let yp1 = reflect101(y as isize + 1, hi) * w;
        for x in 0..w {
            let xm1 = reflect101(x as isize - 1, wi);
            let xp1 = reflect101(x as isize + 1, wi);
            let c = raw[y0 + x] as i32;
            let lap = (raw[ym1 + x] as i32)
                + (raw[yp1 + x] as i32)
                + (raw[y0 + xm1] as i32)
                + (raw[y0 + xp1] as i32)
                - 4 * c;
            let v = lap as f64;
            sum += v;
            sum_sq += v * v;
        }
    }
    let mean = sum / (n as f64);
    (sum_sq / (n as f64) - mean * mean).max(0.0)
}

/// Exact OpenCV-compatible RGB -> Gray conversion (0.299*R + 0.587*G + 0.114*B).
pub fn rgb_to_gray(rgb: &RgbImage) -> GrayImage {
    let (w, h) = rgb.dimensions();
    let mut out = GrayImage::new(w, h);
    let src = rgb.as_raw();
    let dst = out.as_mut();
    for (i, chunk) in src.chunks_exact(3).enumerate() {
        let r = chunk[0] as f32;
        let g = chunk[1] as f32;
        let b = chunk[2] as f32;
        dst[i] = (0.299 * r + 0.587 * g + 0.114 * b)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    out
}

/// 32x32 zero-mean grayscale thumbnail signature.
pub fn gray_signature(gray: &GrayImage) -> Vec<f32> {
    let small = imageops::resize(
        gray,
        SIGNATURE_SIZE,
        SIGNATURE_SIZE,
        imageops::FilterType::Triangle,
    );
    let raw = small.as_raw();
    let mean = raw.iter().map(|&v| v as f32).sum::<f32>() / (raw.len() as f32);
    raw.iter().map(|&v| (v as f32) - mean).collect()
}

pub fn rgb_signature(rgb: &RgbImage) -> Vec<f32> {
    gray_signature(&rgb_to_gray(rgb))
}

/// Mean absolute pixel change between two signatures, as a percentage of the 0-255 range.
pub fn difference_percent(first: &[f32], second: &[f32]) -> f64 {
    if first.is_empty() || first.len() != second.len() {
        return 100.0;
    }
    let sum: f64 = first
        .iter()
        .zip(second.iter())
        .map(|(&a, &b)| ((a - b).abs()) as f64)
        .sum();
    (sum / (first.len() as f64)) / 255.0 * 100.0
}

pub fn similarity_threshold(value: Option<&Value>) -> EngineResult<f64> {
    let threshold = match value {
        None => DEFAULT_SIMILARITY_THRESHOLD,
        Some(v) if v.is_boolean() => {
            return Err(EngineError::msg("Độ khác biệt tối thiểu phải là số."));
        }
        Some(v) => v
            .as_f64()
            .ok_or_else(|| EngineError::msg("Độ khác biệt tối thiểu phải là số."))?,
    };
    if !threshold.is_finite() || !(0.0..=100.0).contains(&threshold) {
        return Err(EngineError::msg(
            "Độ khác biệt tối thiểu phải nằm trong khoảng 0–100%.",
        ));
    }
    Ok(threshold)
}
