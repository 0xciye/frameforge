use image::{GrayImage, RgbImage};
use serde_json::Value;

use crate::error::{EngineError, EngineResult};

pub const SIGNATURE_SIZE: u32 = 32;
pub const DEFAULT_SIMILARITY_THRESHOLD: f64 = 5.0;

#[inline]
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
/// Interior pixels run branchless with integer i64 accumulation; borders use reflect101.
pub fn gray_sharpness(gray: &GrayImage) -> f64 {
    let w = gray.width() as usize;
    let h = gray.height() as usize;
    let n = w * h;
    if n == 0 {
        return 0.0;
    }
    let raw = gray.as_raw();
    let mut sum: i64 = 0;
    let mut sum_sq: i64 = 0;

    if w >= 3 && h >= 3 {
        // Interior: no reflect101 branches
        for y in 1..h - 1 {
            let row_up = &raw[(y - 1) * w..y * w];
            let row_mid = &raw[y * w..(y + 1) * w];
            let row_dn = &raw[(y + 1) * w..(y + 2) * w];
            for x in 1..w - 1 {
                let lap = (row_up[x] as i32)
                    + (row_dn[x] as i32)
                    + (row_mid[x - 1] as i32)
                    + (row_mid[x + 1] as i32)
                    - 4 * (row_mid[x] as i32);
                let v = lap as i64;
                sum += v;
                sum_sq += v * v;
            }
        }

        let wi = w as isize;
        let hi = h as isize;
        // Top and bottom rows
        for &y in &[0usize, h - 1] {
            let ym1 = reflect101(y as isize - 1, hi) * w;
            let y0 = y * w;
            let yp1 = reflect101(y as isize + 1, hi) * w;
            for x in 0..w {
                let xm1 = reflect101(x as isize - 1, wi);
                let xp1 = reflect101(x as isize + 1, wi);
                let lap = (raw[ym1 + x] as i32)
                    + (raw[yp1 + x] as i32)
                    + (raw[y0 + xm1] as i32)
                    + (raw[y0 + xp1] as i32)
                    - 4 * (raw[y0 + x] as i32);
                let v = lap as i64;
                sum += v;
                sum_sq += v * v;
            }
        }
        // Left and right columns (excluding corners already handled)
        for y in 1..h - 1 {
            let ym1 = (y - 1) * w;
            let y0 = y * w;
            let yp1 = (y + 1) * w;
            for &x in &[0usize, w - 1] {
                let xm1 = reflect101(x as isize - 1, wi);
                let xp1 = reflect101(x as isize + 1, wi);
                let lap = (raw[ym1 + x] as i32)
                    + (raw[yp1 + x] as i32)
                    + (raw[y0 + xm1] as i32)
                    + (raw[y0 + xp1] as i32)
                    - 4 * (raw[y0 + x] as i32);
                let v = lap as i64;
                sum += v;
                sum_sq += v * v;
            }
        }
    } else {
        let wi = w as isize;
        let hi = h as isize;
        for y in 0..h {
            let ym1 = reflect101(y as isize - 1, hi) * w;
            let y0 = y * w;
            let yp1 = reflect101(y as isize + 1, hi) * w;
            for x in 0..w {
                let xm1 = reflect101(x as isize - 1, wi);
                let xp1 = reflect101(x as isize + 1, wi);
                let lap = (raw[ym1 + x] as i32)
                    + (raw[yp1 + x] as i32)
                    + (raw[y0 + xm1] as i32)
                    + (raw[y0 + xp1] as i32)
                    - 4 * (raw[y0 + x] as i32);
                let v = lap as i64;
                sum += v;
                sum_sq += v * v;
            }
        }
    }

    let nf = n as f64;
    let mean = (sum as f64) / nf;
    ((sum_sq as f64) / nf - mean * mean).max(0.0)
}

/// Motion-blur-aware sharpness score: computes separate horizontal and vertical 1D second
/// derivatives (`I[x-1] + I[x+1] - 2*I[x]` and `I[y-1] + I[y+1] - 2*I[y]`), clamps extreme
/// spikes (such as a crisp 2 px crosshair or static HUD bar on a blurred frame), and returns
/// `2.0 * min(var_x, var_y)`. Horizontal or vertical camera flicks collapse one axis and drop
/// this score sharply even when orthogonal edges stay crisp.
pub fn directional_sharpness(gray: &GrayImage) -> f64 {
    let w = gray.width() as usize;
    let h = gray.height() as usize;
    if w < 3 || h < 3 {
        return gray_sharpness(gray);
    }
    let raw = gray.as_raw();
    let mut sum_x: i64 = 0;
    let mut sum_sq_x: i64 = 0;
    let mut sum_y: i64 = 0;
    let mut sum_sq_y: i64 = 0;
    let count = (w - 2) * (h - 2);

    const CLAMP: i32 = 64;
    for y in 1..h - 1 {
        let row_up = &raw[(y - 1) * w..y * w];
        let row_mid = &raw[y * w..(y + 1) * w];
        let row_dn = &raw[(y + 1) * w..(y + 2) * w];
        for x in 1..w - 1 {
            let c2 = 2 * (row_mid[x] as i32);
            let lx = ((row_mid[x - 1] as i32) + (row_mid[x + 1] as i32) - c2).clamp(-CLAMP, CLAMP)
                as i64;
            let ly = ((row_up[x] as i32) + (row_dn[x] as i32) - c2).clamp(-CLAMP, CLAMP) as i64;
            sum_x += lx;
            sum_sq_x += lx * lx;
            sum_y += ly;
            sum_sq_y += ly * ly;
        }
    }

    let nf = count as f64;
    let mean_x = (sum_x as f64) / nf;
    let var_x = ((sum_sq_x as f64) / nf - mean_x * mean_x).max(0.0);
    let mean_y = (sum_y as f64) / nf;
    let var_y = ((sum_sq_y as f64) / nf - mean_y * mean_y).max(0.0);
    2.0 * var_x.min(var_y)
}

/// OpenCV `COLOR_RGB2GRAY` for 8-bit images: fixed-point BT.601 weights with a 14-bit shift
/// (R2Y 4899, G2Y 9617, B2Y 1868), so sharpness and signatures match `cv2.cvtColor`.
#[inline]
pub fn gray_pixel(r: u8, g: u8, b: u8) -> u8 {
    ((4899 * r as u32 + 9617 * g as u32 + 1868 * b as u32 + (1 << 13)) >> 14) as u8
}

pub fn rgb_to_gray(rgb: &RgbImage) -> GrayImage {
    let (w, h) = rgb.dimensions();
    let mut out = GrayImage::new(w, h);
    let src = rgb.as_raw();
    let dst = out.as_mut();
    for (d, px) in dst.iter_mut().zip(src.chunks_exact(3)) {
        *d = gray_pixel(px[0], px[1], px[2]);
    }
    out
}

/// Area-average downsample to `dst_w x dst_h` (matches OpenCV `cv2.INTER_AREA`).
fn area_downsample_gray(gray: &GrayImage, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let src_w = gray.width() as usize;
    let src_h = gray.height() as usize;
    let raw = gray.as_raw();
    let mut out = vec![0.0f32; dst_w * dst_h];
    if src_w == 0 || src_h == 0 {
        return out;
    }

    // Fast path: exact integer block size (e.g. 640x640 -> 20x20, 320x320 -> 10x10).
    if src_w >= dst_w && src_h >= dst_h && src_w % dst_w == 0 && src_h % dst_h == 0 {
        let bx = src_w / dst_w;
        let by = src_h / dst_h;
        let inv_area = 1.0f32 / ((bx * by) as f32);
        for ty in 0..dst_h {
            let sy0 = ty * by;
            for tx in 0..dst_w {
                let sx0 = tx * bx;
                let mut acc: u32 = 0;
                for dy in 0..by {
                    let row = &raw[(sy0 + dy) * src_w + sx0..(sy0 + dy) * src_w + sx0 + bx];
                    for &px in row {
                        acc += px as u32;
                    }
                }
                out[ty * dst_w + tx] = (acc as f32) * inv_area;
            }
        }
        return out;
    }

    // General area-average path for arbitrary aspect ratios and non-divisible sizes.
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    for ty in 0..dst_h {
        let fy0 = ty as f32 * scale_y;
        let fy1 = ((ty + 1) as f32 * scale_y).min(src_h as f32);
        let sy0 = fy0.floor() as usize;
        let sy1 = (fy1.ceil() as usize).min(src_h);
        for tx in 0..dst_w {
            let fx0 = tx as f32 * scale_x;
            let fx1 = ((tx + 1) as f32 * scale_x).min(src_w as f32);
            let sx0 = fx0.floor() as usize;
            let sx1 = (fx1.ceil() as usize).min(src_w);
            let mut acc = 0.0f32;
            let mut weight_sum = 0.0f32;
            for sy in sy0..sy1 {
                let wy = ((sy + 1) as f32).min(fy1) - (sy as f32).max(fy0);
                if wy <= 0.0 {
                    continue;
                }
                let row_off = sy * src_w;
                for sx in sx0..sx1 {
                    let wx = ((sx + 1) as f32).min(fx1) - (sx as f32).max(fx0);
                    if wx <= 0.0 {
                        continue;
                    }
                    let w = wx * wy;
                    acc += raw[row_off + sx] as f32 * w;
                    weight_sum += w;
                }
            }
            out[ty * dst_w + tx] = if weight_sum > 0.0 {
                acc / weight_sum
            } else {
                0.0
            };
        }
    }
    out
}

/// 32x32 zero-mean grayscale thumbnail signature using area-averaging (matches `cv2.INTER_AREA`).
pub fn gray_signature(gray: &GrayImage) -> Vec<f32> {
    let size = SIGNATURE_SIZE as usize;
    let mut vals = area_downsample_gray(gray, size, size);
    if vals.is_empty() {
        return vals;
    }
    let mean = vals.iter().copied().sum::<f32>() / (vals.len() as f32);
    for v in &mut vals {
        *v -= mean;
    }
    vals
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

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn gray_pixel_matches_opencv_rgb2gray() {
        // Values produced by cv2.cvtColor(..., cv2.COLOR_RGB2GRAY) on uint8 pixels.
        assert_eq!(gray_pixel(255, 0, 0), 76);
        assert_eq!(gray_pixel(0, 255, 0), 150);
        assert_eq!(gray_pixel(0, 0, 255), 29);
        assert_eq!(gray_pixel(255, 255, 255), 255);
        assert_eq!(gray_pixel(0, 0, 0), 0);
        assert_eq!(gray_pixel(128, 128, 128), 128);
    }

    #[test]
    fn sharpness_and_signature_are_deterministic_on_synthetic_image() {
        // 64x64 checkerboard with 4x4 squares: high sharpness, zero-mean signature.
        let mut img = GrayImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let v = if ((x / 4) + (y / 4)) % 2 == 0 {
                    200u8
                } else {
                    40u8
                };
                img.put_pixel(x, y, Luma([v]));
            }
        }
        let sharp = gray_sharpness(&img);
        assert!(sharp > 10_000.0, "expected high sharpness, got {sharp}");

        // Flat image must have 0 sharpness and all-zero signature.
        let flat = GrayImage::from_pixel(64, 64, Luma([128u8]));
        assert_eq!(gray_sharpness(&flat), 0.0);
        let flat_sig = gray_signature(&flat);
        assert_eq!(flat_sig.len(), 32 * 32);
        assert!(flat_sig.iter().all(|&v| v.abs() < 1e-6));

        // Left half 0, right half 200 -> signature has -100 on left 16 cols, +100 on right 16 cols.
        let mut split = GrayImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                split.put_pixel(x, y, Luma([if x < 32 { 0 } else { 200 }]));
            }
        }
        let sig = gray_signature(&split);
        assert!((sig[0] - (-100.0)).abs() < 1e-4);
        assert!((sig[16] - 100.0).abs() < 1e-4);

        // Brightness shift by +30 does not change the zero-mean signature.
        let mut shifted = GrayImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                shifted.put_pixel(x, y, Luma([if x < 32 { 30 } else { 230 }]));
            }
        }
        let diff = difference_percent(&sig, &gray_signature(&shifted));
        assert!(
            diff < 1e-5,
            "global brightness shift should have ~0 diff, got {diff}"
        );
    }

    #[test]
    fn directional_sharpness_catches_horizontal_flick_blur_and_ignores_crosshair() {
        // Textured 128x128 frame with 16x16 blocks (realistic object-edge scale) in both axes.
        let mut sharp = GrayImage::new(128, 128);
        for y in 0u32..128 {
            for x in 0u32..128 {
                let v = if ((x / 16) + (y / 16)) % 2 == 0 {
                    180u8
                } else {
                    60u8
                };
                sharp.put_pixel(x, y, Luma([v]));
            }
        }
        let sharp_score = directional_sharpness(&sharp);

        // Simulate horizontal mouse flick (9-px horizontal box blur).
        let mut hblur = GrayImage::new(128, 128);
        for y in 0u32..128 {
            for x in 0u32..128 {
                let x0 = x.saturating_sub(4);
                let x1 = (x + 4).min(127);
                let mut acc = 0u32;
                let mut n = 0u32;
                for sx in x0..=x1 {
                    acc += sharp.get_pixel(sx, y)[0] as u32;
                    n += 1;
                }
                hblur.put_pixel(x, y, Luma([(acc / n) as u8]));
            }
        }
        let hblur_dir = directional_sharpness(&hblur);
        let hblur_iso = gray_sharpness(&hblur);
        assert!(
            hblur_dir < sharp_score * 0.15,
            "horizontal flick should collapse directional sharpness: sharp={sharp_score}, hblur={hblur_dir}"
        );
        assert!(
            hblur_iso > hblur_dir * 3.0,
            "isotropic Laplacian is fooled by surviving horizontal edges (iso={hblur_iso}, dir={hblur_dir})"
        );

        // Adding a crisp 2-px crosshair on a completely blurry frame must not fake sharpness.
        let mut blurry_with_crosshair = GrayImage::from_pixel(128, 128, Luma([90u8]));
        for d in 56..72 {
            blurry_with_crosshair.put_pixel(d, 64, Luma([255u8]));
            blurry_with_crosshair.put_pixel(64, d, Luma([255u8]));
        }
        assert!(
            directional_sharpness(&blurry_with_crosshair) < 40.0,
            "crosshair alone must not pass blur threshold, got {}",
            directional_sharpness(&blurry_with_crosshair)
        );
    }
}
