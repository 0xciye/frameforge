use image::{GrayImage, RgbImage};
use rayon::prelude::*;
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

/// Side of the blocks `edge_crispness` judges separately.
const CRISP_BLOCK: usize = 40;
/// Gray levels an edge must rise; smaller ones are noise.
const CRISP_MIN_RISE: u32 = 12;
/// Edges a block needs before it says anything.
const CRISP_MIN_EDGES: u32 = 10;
const CRISP_BINS: usize = 64;

/// A stretch of pixels that only gets brighter or only darker: one edge, however wide.
#[derive(Clone, Copy, Default)]
struct Edge {
    sign: i32,
    rise: u32,
    /// Largest step between two neighbours, and where it is.
    peak: u32,
    at: usize,
}

impl Edge {
    /// Adds the step at `at`; returns the edge that ended there, if any.
    #[inline]
    fn step(&mut self, from: u8, to: u8, at: usize) -> Option<Self> {
        let change = to as i32 - from as i32;
        let (sign, size) = (change.signum(), change.unsigned_abs());
        if sign == self.sign {
            self.rise += size;
            if size > self.peak {
                (self.peak, self.at) = (size, at);
            }
            return None;
        }
        let ended = *self;
        *self = Self {
            sign,
            rise: size,
            peak: size,
            at,
        };
        (ended.rise >= CRISP_MIN_RISE).then_some(ended)
    }
}

/// How crisp the *scene* is, whatever its contrast and texture: the share of an edge's rise that
/// happens between two neighbouring pixels. A crisp edge needs one or two pixels, one smeared over
/// `n` pixels about `n`. Only the crispest tenth of each 40 px block counts, so concrete, shadows and
/// skies, which are smooth without being blurred, do not lower it. Dragging the mouse smears one axis
/// while the weapon, scope and HUD stay crisp; the median block of the worse axis looks past those.
///
/// `None` when too few blocks have edges to judge (a bare wall, the sky).
pub fn edge_crispness(luma: &GrayImage) -> Option<f64> {
    let (w, h) = (luma.width() as usize, luma.height() as usize);
    if w < 2 || h < 2 {
        return None;
    }
    let raw = luma.as_raw();
    let (columns, rows) = ((w / CRISP_BLOCK).max(1), (h / CRISP_BLOCK).max(1));
    // Lines of one strip of blocks; the last one takes the remainder.
    let lines = |strip: usize, strips: usize, size: usize| {
        let end = if strip + 1 == strips {
            size
        } else {
            (strip + 1) * CRISP_BLOCK
        };
        strip * CRISP_BLOCK..end
    };
    type Counts = Vec<[u32; CRISP_BINS + 1]>;
    let count = |counts: &mut Counts, edge: Option<Edge>| {
        if let Some(edge) = edge {
            let block = (edge.at / CRISP_BLOCK).min(counts.len() - 1);
            counts[block][edge.peak as usize * CRISP_BINS / edge.rise as usize] += 1;
        }
    };
    let across = |strip: usize| -> Counts {
        let mut counts = vec![[0; CRISP_BINS + 1]; columns];
        for y in lines(strip, rows, h) {
            let line = &raw[y * w..(y + 1) * w];
            let mut edge = Edge::default();
            for (x, (&from, &to)) in line.iter().zip(&line[1..]).enumerate() {
                count(&mut counts, edge.step(from, to, x));
            }
            count(&mut counts, (edge.rise >= CRISP_MIN_RISE).then_some(edge));
        }
        counts
    };
    // Goes down all columns of a strip together, as the pixels lie in memory.
    let down = |strip: usize| -> Counts {
        let mut counts = vec![[0; CRISP_BINS + 1]; rows];
        let span = lines(strip, columns, w);
        let mut edges = vec![Edge::default(); span.len()];
        for y in 0..h - 1 {
            let line = |y: usize| &raw[y * w + span.start..y * w + span.end];
            for ((edge, &from), &to) in edges.iter_mut().zip(line(y)).zip(line(y + 1)) {
                count(&mut counts, edge.step(from, to, y));
            }
        }
        for edge in edges {
            count(&mut counts, (edge.rise >= CRISP_MIN_RISE).then_some(edge));
        }
        counts
    };
    let crispest_tenth = |counts: &[u32; CRISP_BINS + 1]| -> Option<f64> {
        let edges: u32 = counts.iter().sum();
        if edges < CRISP_MIN_EDGES {
            return None;
        }
        let mut left = edges.div_ceil(10);
        for (bin, &count) in counts.iter().enumerate().rev() {
            if count >= left {
                return Some(bin as f64 / CRISP_BINS as f64);
            }
            left -= count;
        }
        None
    };

    let blocks = columns * rows;
    let needed = (blocks / 12).max(3).min(blocks);
    let median = |strips: Vec<Counts>| -> Option<f64> {
        let mut shares: Vec<f64> = strips.iter().flatten().filter_map(crispest_tenth).collect();
        if shares.len() < needed {
            return None;
        }
        let middle = (shares.len() - 1) / 2;
        Some(*shares.select_nth_unstable_by(middle, f64::total_cmp).1)
    };
    let strips = |count: usize| (0..count).into_par_iter().with_min_len(4);
    [
        median(strips(rows).map(across).collect()),
        median(strips(columns).map(down).collect()),
    ]
    .into_iter()
    .flatten()
    .min_by(f64::total_cmp)
}

/// Reduced luma of one crop, kept to see how far the picture moved by the next frame.
pub struct MotionThumb {
    pixels: GrayImage,
    /// Source pixels per thumbnail pixel.
    cell: u32,
}

impl MotionThumb {
    const BLOCK: usize = 16;
    /// Search range, in thumbnail pixels.
    const REACH: usize = 12;
    /// Mean absolute deviation below which a block has nothing to track.
    const MIN_CONTRAST: f32 = 3.0;

    pub fn new(luma: &GrayImage) -> Self {
        let cell = (luma.width().max(luma.height()) / 480).max(4);
        let (w, h) = (luma.width() / cell, luma.height() / cell);
        let (stride, step) = (luma.width() as usize, cell as usize);
        let mut sums = vec![0u32; (w * h) as usize];
        if w > 0 {
            for (row, sums) in sums.chunks_exact_mut(w as usize).enumerate() {
                for line in luma.as_raw()[row * step * stride..]
                    .chunks_exact(stride)
                    .take(step)
                {
                    for (sum, cells) in sums.iter_mut().zip(line.chunks_exact(step)) {
                        *sum += cells.iter().map(|&p| p as u32).sum::<u32>();
                    }
                }
            }
        }
        let means = sums.iter().map(|sum| (sum / (cell * cell)) as u8).collect();
        let pixels = GrayImage::from_raw(w, h, means).expect("one mean per cell");
        Self { pixels, cell }
    }

    /// Roughly how many source pixels the scene moved since `previous`: the upper quartile over the blocks that can be
    /// tracked, so a still weapon does not hide a moving world and one running enemy is not a drag.
    /// `None` when there is too little to track.
    pub fn moved_since(&self, previous: &Self) -> Option<f64> {
        let (w, h) = self.pixels.dimensions();
        if previous.pixels.dimensions() != (w, h) || previous.cell != self.cell {
            return None;
        }
        let (w, h) = (w as usize, h as usize);
        let (now, before) = (self.pixels.as_raw(), previous.pixels.as_raw());
        let (block, reach) = (Self::BLOCK, Self::REACH);
        let (columns, rows) = (w / block, h / block);
        let mut moves: Vec<f64> = (0..columns * rows)
            .into_par_iter()
            .filter_map(|index| {
                let (x, y) = (index % columns * block, index / columns * block);
                let line = |plane: &'_ [u8], x: usize, y: usize| -> [u8; Self::BLOCK] {
                    std::array::from_fn(|k| plane[y * w + x + k])
                };
                let target: [[u8; Self::BLOCK]; Self::BLOCK] =
                    std::array::from_fn(|row| line(now, x, y + row));
                let area = (block * block) as f32;
                let mean = target.as_flattened().iter().map(|&p| p as f32).sum::<f32>() / area;
                let contrast = target
                    .as_flattened()
                    .iter()
                    .map(|&p| (p as f32 - mean).abs())
                    .sum::<f32>()
                    / area;
                if contrast < Self::MIN_CONTRAST {
                    return None;
                }
                let distance = |bx: usize, by: usize| -> u32 {
                    let mut sum = 0u32;
                    for (row, wanted) in target.iter().enumerate() {
                        let candidate = line(before, bx, by + row);
                        sum += wanted
                            .iter()
                            .zip(&candidate)
                            .map(|(&a, &b)| a.abs_diff(b) as u32)
                            .sum::<u32>();
                    }
                    sum
                };
                // Compression noise alone leaves a still block this close to its former self.
                if distance(x, y) as f32 <= (contrast * 0.4).max(2.0) * area {
                    return Some(0.0);
                }
                let (mut best, mut offset) = (u32::MAX, (0isize, 0isize));
                for by in y.saturating_sub(reach)..=(y + reach).min(h - block) {
                    for bx in x.saturating_sub(reach)..=(x + reach).min(w - block) {
                        let sum = distance(bx, by);
                        if sum < best {
                            best = sum;
                            offset = (bx as isize - x as isize, by as isize - y as isize);
                        }
                    }
                }
                Some((offset.0 as f64).hypot(offset.1 as f64) * self.cell as f64)
            })
            .collect();
        if moves.len() < 4 {
            return None;
        }
        let quartile = moves.len() * 3 / 4;
        Some(*moves.select_nth_unstable_by(quartile, f64::total_cmp).1)
    }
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
    for (d, px) in dst.iter_mut().zip(src.as_chunks::<3>().0) {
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
    if src_w >= dst_w
        && src_h >= dst_h
        && src_w.is_multiple_of(dst_w)
        && src_h.is_multiple_of(dst_h)
    {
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

/// Whether two signatures show the same picture: little changed overall, and nowhere much. An enemy
/// stepping into view changes the average by about 1% but its own spot a lot, and must count as new.
/// The same scene seen with the camera turned a little is the same picture too.
pub fn same_picture(first: &[f32], second: &[f32], threshold: f64) -> bool {
    const SPOT_FACTOR: f64 = 4.0;
    if first.is_empty() || first.len() != second.len() {
        return false;
    }
    let still = compare_shifted(first, second, (0, 0));
    if still.difference < threshold * 2.55
        && still.largest_spot(first, second) < threshold * SPOT_FACTOR * 2.55
    {
        return true;
    }
    same_scene(first, second, threshold)
}

/// How far `same_scene` slides one signature over the other: 60 px on a 320 px crop.
const SCENE_REACH: isize = 6;
/// Contrast, in gray levels, below which a picture is too plain to line up.
const SCENE_MIN_CONTRAST: f64 = 2.5;

/// Whether two signatures show the same scene from a slightly turned camera. What is left after lining
/// them up is measured against the contrast of the scene: a few percent of change is nothing in a
/// bright room, but the whole picture in a dark one.
///
/// The limits at the default threshold (0.4 of the contrast overall, 1.25 times it in a 4x4 spot) were
/// picked by looking at about 130 pairs from nine videos, on the side of keeping both pictures: looser
/// ones merged people who had just come into view. `threshold` scales both.
fn same_scene(first: &[f32], second: &[f32], threshold: f64) -> bool {
    let best = (-SCENE_REACH..=SCENE_REACH)
        .flat_map(|dy| (-SCENE_REACH..=SCENE_REACH).map(move |dx| (dy, dx)))
        .map(|shift| compare_shifted(first, second, shift))
        .min_by(|a, b| a.relative().total_cmp(&b.relative()))
        .expect("the range of shifts is not empty");
    best.relative() < threshold * 0.08
        && best.largest_spot(first, second) < threshold * 0.25 * best.contrast
}

/// Two signatures compared where they overlap once the second is moved by `shift` cells (rows, columns),
/// each without its own mean brightness there.
struct Overlap {
    shift: (isize, isize),
    means: (f32, f32),
    /// Mean absolute difference, in gray levels.
    difference: f64,
    /// Mean absolute deviation of the two pictures, in gray levels.
    contrast: f64,
}

impl Overlap {
    fn relative(&self) -> f64 {
        self.difference / self.contrast
    }

    /// Largest mean absolute difference of any 4x4 spot of the overlap, in gray levels.
    fn largest_spot(&self, first: &[f32], second: &[f32]) -> f64 {
        const SPOT: usize = 4;
        let rows: Vec<_> = overlap_rows(first, second, self.shift).collect();
        let offset = self.means.1 - self.means.0;
        rows.as_chunks::<SPOT>()
            .0
            .iter()
            .flat_map(|band| {
                (0..band[0].0.len() / SPOT).map(move |spot| {
                    let cells = spot * SPOT..(spot + 1) * SPOT;
                    band.iter()
                        .flat_map(|(a, b)| a[cells.clone()].iter().zip(&b[cells.clone()]))
                        .map(|(&a, &b)| (b - a - offset).abs())
                        .sum::<f32>()
                })
            })
            .fold(0.0, f32::max) as f64
            / (SPOT * SPOT) as f64
    }
}

/// The rows both signatures have in common once the second is moved by `shift`.
fn overlap_rows<'a>(
    first: &'a [f32],
    second: &'a [f32],
    (dy, dx): (isize, isize),
) -> impl Iterator<Item = (&'a [f32], &'a [f32])> {
    let size = SIGNATURE_SIZE as usize;
    let start = |shift: isize| (shift.max(0) as usize, (-shift).max(0) as usize);
    let ((first_y, second_y), (first_x, second_x)) = (start(dy), start(dx));
    let (rows, columns) = (size - dy.unsigned_abs(), size - dx.unsigned_abs());
    (0..rows).map(move |row| {
        let a = (first_y + row) * size + first_x;
        let b = (second_y + row) * size + second_x;
        (&first[a..a + columns], &second[b..b + columns])
    })
}

fn compare_shifted(first: &[f32], second: &[f32], shift: (isize, isize)) -> Overlap {
    const LANES: usize = 8;
    /// Sums `term` over the overlap in lanes, so the compiler can use SIMD for the float additions.
    fn total<'a, const N: usize>(
        rows: impl Iterator<Item = (&'a [f32], &'a [f32])>,
        term: impl Fn(f32, f32) -> [f32; N],
    ) -> [f32; N] {
        let mut sums = [[0.0f32; LANES]; N];
        for (a, b) in rows {
            for (a, b) in a.chunks(LANES).zip(b.chunks(LANES)) {
                for (lane, (&a, &b)) in a.iter().zip(b).enumerate() {
                    for (sum, value) in sums.iter_mut().zip(term(a, b)) {
                        sum[lane] += value;
                    }
                }
            }
        }
        sums.map(|lanes| lanes.iter().sum())
    }
    let size = SIGNATURE_SIZE as usize;
    let cells = ((size - shift.0.unsigned_abs()) * (size - shift.1.unsigned_abs())) as f32;
    let [a, b] = total(overlap_rows(first, second, shift), |a, b| [a, b]);
    let (mean_a, mean_b) = (a / cells, b / cells);
    let [difference, contrast] = total(overlap_rows(first, second, shift), |a, b| {
        let (a, b) = (a - mean_a, b - mean_b);
        [(a - b).abs(), a.abs() + b.abs()]
    });
    Overlap {
        shift,
        means: (mean_a, mean_b),
        difference: (difference / cells) as f64,
        contrast: ((contrast / cells) as f64 / 2.0).max(SCENE_MIN_CONTRAST),
    }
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
        let diff = compare_shifted(&sig, &gray_signature(&shifted), (0, 0)).difference;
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

    #[test]
    fn crispness_sees_the_drag_behind_a_crisp_weapon_but_not_smooth_walls() {
        // Textured world with mixed contrast; `drag` averages the exposure along x.
        let world = |x: i32, y: i32| -> f64 {
            let cell = |s: i32| {
                let (a, b) = (x.div_euclid(s) as i64, y.div_euclid(s) as i64);
                ((a * 7919 + b * 104_729 + s as i64 * 31).rem_euclid(97)) as f64 / 97.0
            };
            60.0 + 70.0 * cell(23) + 25.0 * cell(5)
        };
        let frame = |drag: i32, contrast: f64| {
            GrayImage::from_fn(320, 320, |x, y| {
                let (x, y) = (x as i32, y as i32);
                let weapon = x >= 190 && y >= 200;
                let steps = if weapon { 1 } else { drag.max(1) };
                let sum: f64 = (0..steps).map(|k| world(x + k, y)).sum();
                let value = sum / steps as f64;
                Luma([if weapon {
                    value
                } else {
                    100.0 + (value - 100.0) * contrast
                } as u8])
            })
        };
        let still = edge_crispness(&frame(0, 1.0)).unwrap();
        for drag in [8, 16, 30] {
            let dragged = edge_crispness(&frame(drag, 1.0)).unwrap();
            assert!(dragged < still * 0.68, "drag {drag}: {dragged} vs {still}");
        }
        // A still but low-contrast wall must not be mistaken for a drag, although its
        // `directional_sharpness` is lower than that of the dragged high-contrast scene.
        let pale = edge_crispness(&frame(0, 0.45)).unwrap();
        assert!(pale > still * 0.8, "pale {pale} vs {still}");

        assert_eq!(
            edge_crispness(&GrayImage::from_pixel(320, 320, Luma([90]))),
            None
        );
        assert_eq!(edge_crispness(&GrayImage::new(8, 8)), None);
    }

    #[test]
    fn motion_is_measured_behind_a_still_weapon() {
        let frame = |shift: i32| {
            GrayImage::from_fn(320, 320, |x, y| {
                let weapon = x >= 190 && y >= 200;
                let x = x as i32 + if weapon { 0 } else { shift };
                let cell = x.div_euclid(20) as i64 * 7919 + y as i64 / 20 * 104_729;
                Luma([60 + cell.rem_euclid(97) as u8])
            })
        };
        let still = MotionThumb::new(&frame(0));
        assert_eq!(still.moved_since(&MotionThumb::new(&frame(0))), Some(0.0));
        // Creeping is not a drag. A real drag reads as its length or more: what it pushed out of the
        // crop has no match.
        let moved = |shift| MotionThumb::new(&frame(shift)).moved_since(&still).unwrap();
        assert_eq!(moved(1), 0.0);
        assert!(moved(16) >= 16.0, "{}", moved(16));
        assert!(moved(200) >= 16.0, "{}", moved(200));

        let plain = MotionThumb::new(&GrayImage::from_pixel(320, 320, Luma([90])));
        assert_eq!(plain.moved_since(&plain), None);
        let tiny = MotionThumb::new(&GrayImage::new(3, 3));
        assert_eq!(tiny.moved_since(&tiny), None);
    }

    #[test]
    fn an_enemy_stepping_into_view_is_a_new_picture() {
        let scene = |enemy: bool, light: u8| {
            let mut image = GrayImage::from_fn(320, 320, |x, _| Luma([80 + light + (x / 8) as u8]));
            if enemy {
                for y in 130..220 {
                    for x in 150..185 {
                        image.put_pixel(x, y, Luma([230]));
                    }
                }
            }
            gray_signature(&image)
        };
        let empty = scene(false, 0);
        let enemy = scene(true, 0);
        assert!(
            compare_shifted(&empty, &enemy, (0, 0)).difference < 5.0 * 2.55,
            "small on average"
        );
        assert!(!same_picture(&empty, &enemy, 5.0));
        assert!(same_picture(&empty, &scene(false, 6), 5.0));
        assert!(same_picture(&enemy, &enemy, 5.0));
        assert!(!same_picture(&enemy, &enemy, 0.0), "0% merges nothing");
    }

    #[test]
    fn a_slightly_turned_camera_shows_the_same_picture() {
        let view = |turned: u32, room: u32| {
            gray_signature(&GrayImage::from_fn(320, 320, |x, y| {
                let cell = (x + turned) / 40 * 7919 + y / 40 * 104_729 + room;
                Luma([40 + (cell % 151) as u8])
            }))
        };
        let seen = view(0, 0);
        assert!(same_picture(&seen, &view(30, 0), 5.0));
        assert!(!same_picture(&seen, &view(0, 77), 5.0), "another room");
        // A dark room differs little in gray levels from any other dark room.
        let dim = |signature: &[f32]| signature.iter().map(|v| v / 8.0).collect::<Vec<_>>();
        assert!(!same_scene(&dim(&seen), &dim(&view(0, 77)), 5.0));
    }
}
