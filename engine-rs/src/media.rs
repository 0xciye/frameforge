use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::{ColorType, GrayImage, ImageEncoder, Rgb, RgbImage, imageops};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::ProgressFn;
use crate::error::{EngineError, EngineResult};
use crate::inference::ObjectFilter;
use crate::similarity::{
    MotionThumb, directional_sharpness, edge_crispness, gray_signature, rgb_to_gray, same_picture,
    similarity_threshold,
};
use crate::util::{norm_case, resolve_existing, resolve_path, sha256_bytes};
use crate::video::{
    RawFrame, Rect, UHD_HEIGHT, UHD_WIDTH, VideoReader, read_video_frame, require_uhd,
};

pub const IMAGE_EXTENSIONS: &[&str] = &[".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"];
pub const VIDEO_EXTENSIONS: &[&str] = &[".avi", ".mkv", ".mov", ".mp4", ".webm"];

pub fn is_image_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_EXTENSIONS.contains(&format!(".{}", e.to_lowercase()).as_str()))
        .unwrap_or(false)
}

pub fn is_video_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| VIDEO_EXTENSIONS.contains(&format!(".{}", e.to_lowercase()).as_str()))
        .unwrap_or(false)
}

fn decode_png_fast_rgb(bytes: &[u8]) -> Option<RgbImage> {
    if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut decoder =
        zune_png::PngDecoder::new(zune_png::zune_core::bytestream::ZCursor::new(bytes));
    decoder.decode_headers().ok()?;
    let info = decoder.info()?;
    if decoder.depth() != Some(zune_png::zune_core::bit_depth::BitDepth::Eight) {
        return None;
    }
    let w = info.width as u32;
    let h = info.height as u32;
    let colorspace = decoder.colorspace()?;
    let pixels = decoder.decode_raw().ok()?;
    match colorspace {
        zune_png::zune_core::colorspace::ColorSpace::RGB => RgbImage::from_raw(w, h, pixels),
        zune_png::zune_core::colorspace::ColorSpace::RGBA => {
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for px in pixels.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
            RgbImage::from_raw(w, h, rgb)
        }
        zune_png::zune_core::colorspace::ColorSpace::Luma => {
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for &g in &pixels {
                rgb.push(g);
                rgb.push(g);
                rgb.push(g);
            }
            RgbImage::from_raw(w, h, rgb)
        }
        _ => None,
    }
}

pub fn read_rgb_image(path: &Path) -> Option<RgbImage> {
    let bytes = fs::read(path).ok()?;
    if bytes.is_empty() {
        return None;
    }
    if let Some(img) = decode_png_fast_rgb(&bytes) {
        return Some(img);
    }
    let dyn_img = image::load_from_memory(&bytes).ok()?;
    Some(dyn_img.to_rgb8())
}

pub fn decode_rgb_with_fingerprint(path: &Path) -> EngineResult<(u32, u32, Vec<u8>, String)> {
    let resolved = resolve_existing(path.to_string_lossy().as_ref())?;
    let bytes =
        fs::read(&resolved).map_err(|e| EngineError::msg(format!("Không đọc được ảnh: {e}")))?;
    if bytes.is_empty() {
        return Err(EngineError::msg("Tệp ảnh rỗng."));
    }
    let fingerprint = sha256_bytes(&bytes);
    let img = if let Some(fast) = decode_png_fast_rgb(&bytes) {
        fast
    } else {
        image::load_from_memory(&bytes)
            .map_err(|e| EngineError::msg(format!("Ảnh bị hỏng: {e}")))?
            .to_rgb8()
    };
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(EngineError::msg("Kích thước ảnh không đúng."));
    }
    Ok((w, h, img.into_raw(), fingerprint))
}

fn encode_jpeg(img: &RgbImage, quality: u8) -> EngineResult<Vec<u8>> {
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
    enc.encode(
        img.as_raw(),
        img.width(),
        img.height(),
        ColorType::Rgb8.into(),
    )?;
    Ok(buf)
}

fn encode_png(img: &RgbImage, _fast: bool) -> EngineResult<Vec<u8>> {
    let mut buf = Vec::with_capacity((img.width() * img.height()) as usize);
    // CompressionType::Fast + PngFilter::Sub is 100% lossless while ~4x faster than Default+Adaptive.
    let enc = PngEncoder::new_with_quality(&mut buf, CompressionType::Fast, PngFilter::Sub);
    enc.write_image(
        img.as_raw(),
        img.width(),
        img.height(),
        ColorType::Rgb8.into(),
    )?;
    Ok(buf)
}

const THUMB_CACHE_MAX_BYTES_DEFAULT: u64 = 256 * 1024 * 1024;
static THUMB_CACHE_WRITES: AtomicUsize = AtomicUsize::new(0);

fn thumb_cache_dir() -> PathBuf {
    crate::util::app_data_dir().join("thumb-cache")
}

fn thumb_cache_max_bytes() -> u64 {
    std::env::var("FRAMEFORGE_THUMB_CACHE_MAX_BYTES")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(THUMB_CACHE_MAX_BYTES_DEFAULT)
}

fn thumb_cache_key(path: &Path, size: u64, mtime_ns: u128) -> String {
    sha256_bytes(
        format!(
            "v1|{}|{}|{}",
            norm_case(&path.to_string_lossy()),
            size,
            mtime_ns
        )
        .as_bytes(),
    )
}

fn prune_thumb_cache(cache_dir: &Path, max_bytes: u64) {
    let Ok(shards) = fs::read_dir(cache_dir) else {
        return;
    };
    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total_bytes = 0u64;
    for shard in shards.flatten() {
        let Ok(files) = fs::read_dir(shard.path()) else {
            continue;
        };
        for file in files.flatten() {
            let p = file.path();
            if p.extension().and_then(|e| e.to_str()) != Some("jpg") {
                continue;
            }
            let Ok(meta) = file.metadata() else {
                continue;
            };
            let len = meta.len();
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            total_bytes = total_bytes.saturating_add(len);
            entries.push((p, len, mtime));
        }
    }
    if total_bytes <= max_bytes {
        return;
    }
    entries.sort_by_key(|(_, _, mtime)| *mtime);
    let target = (max_bytes / 5).saturating_mul(4);
    for (p, len, _) in entries {
        if total_bytes <= target {
            break;
        }
        if fs::remove_file(&p).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
        }
    }
}

fn candidate_paths(selected: &[String]) -> (Vec<PathBuf>, usize) {
    let mut paths = Vec::new();
    let mut unsupported = 0usize;
    let mut seen = HashSet::new();

    for item in selected {
        let p = crate::util::expand_user(item);
        let mut candidates = Vec::new();
        if p.is_dir() {
            for entry in walkdir::WalkDir::new(&p).into_iter().flatten() {
                if entry.file_type().is_file() {
                    candidates.push(entry.into_path());
                }
            }
            candidates.sort();
        } else if p.is_file() {
            candidates.push(p);
        }
        for cand in candidates {
            if !cand.is_file() {
                continue;
            }
            if !is_image_ext(&cand) && !is_video_ext(&cand) {
                unsupported += 1;
                continue;
            }
            let resolved = dunce::canonicalize(&cand).unwrap_or(cand);
            let key = norm_case(&resolved.to_string_lossy());
            if seen.insert(key) {
                paths.push(resolved);
            }
        }
    }
    (paths, unsupported)
}

pub fn probe_media(path_value: &str) -> EngineResult<Value> {
    let path = resolve_existing(path_value)?;
    if !path.is_file() {
        return Err(EngineError::msg("Đây không phải là tệp video hoặc ảnh."));
    }
    let size_bytes = fs::metadata(&path)?.len();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    if is_image_ext(&path) {
        let img = read_rgb_image(&path)
            .ok_or_else(|| EngineError::msg("Ảnh bị hỏng hoặc không dùng được."))?;
        let (w, h) = img.dimensions();
        return Ok(json!({
            "path": path.to_string_lossy(),
            "name": name,
            "kind": "image",
            "width": w,
            "height": h,
            "fps": Value::Null,
            "frame_count": 1,
            "duration_seconds": 0,
            "size_bytes": size_bytes,
        }));
    }

    if !is_video_ext(&path) {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{e}"))
            .unwrap_or_else(|| "không có đuôi tệp".to_string());
        return Err(EngineError::msg(format!(
            "Loại tệp này không dùng được: {ext}"
        )));
    }

    let mut reader = VideoReader::open(&path)?;
    // One decoded sample proves the stream is readable; its pixels are not needed.
    let Some((_, w, h, _)) = reader.read_next_sample()? else {
        return Err(EngineError::msg("Không đọc được hình nào trong video."));
    };
    let meta = reader.metadata();
    require_uhd(w, h)?;

    Ok(json!({
        "path": path.to_string_lossy(),
        "name": name,
        "kind": "video",
        "width": w,
        "height": h,
        "fps": meta.fps,
        "frame_count": meta.frame_count,
        "duration_seconds": meta.duration_seconds,
        "size_bytes": size_bytes,
    }))
}

pub fn inspect_sources(selected_paths: &[String]) -> Value {
    let (paths, unsupported) = candidate_paths(selected_paths);
    let mut sources = Vec::new();
    let mut errors = Vec::new();
    for p in paths {
        let ps = p.to_string_lossy().into_owned();
        match probe_media(&ps) {
            Ok(info) => sources.push(info),
            Err(err) => errors.push(json!({ "path": ps, "message": err.to_string() })),
        }
    }
    json!({
        "sources": sources,
        "unsupported_count": unsupported,
        "errors": errors,
    })
}

fn read_frame(path: &Path, frame_index: u64) -> EngineResult<RgbImage> {
    if is_image_ext(path) {
        return read_rgb_image(path).ok_or_else(|| EngineError::msg("Không đọc được ảnh."));
    }
    read_video_frame(path, frame_index)
}

/// Decodes a video or image frame straight to RGB bytes for the UI preview.
/// Returns `(source_w, source_h, disp_w, disp_h, rgb)`.
pub fn decode_preview_frame_rgb(
    path: &Path,
    frame_index: u64,
    max_edge: u32,
) -> EngineResult<(u32, u32, u32, u32, Vec<u8>)> {
    let resolved = resolve_existing(path.to_string_lossy().as_ref())?;
    let frame = read_frame(&resolved, frame_index)?;
    let (src_w, src_h) = frame.dimensions();
    require_uhd(src_w, src_h)?;
    let display = if max_edge > 0 && (src_w > max_edge || src_h > max_edge) {
        let scale = (max_edge as f64 / src_w as f64).min(max_edge as f64 / src_h as f64);
        let nw = ((src_w as f64 * scale).round() as u32).max(1);
        let nh = ((src_h as f64 * scale).round() as u32).max(1);
        imageops::resize(&frame, nw, nh, imageops::FilterType::Triangle)
    } else {
        frame
    };
    let (dw, dh) = display.dimensions();
    Ok((src_w, src_h, dw, dh, display.into_raw()))
}

/// Decodes a gallery thumbnail straight to RGB bytes using the shared `<AppData>/thumb-cache` on disk.
pub fn decode_thumbnail_rgb(path: &Path, max_edge: u32) -> Option<(u32, u32, Vec<u8>)> {
    let cache_dir = thumb_cache_dir();
    let (thumb, stored) = cached_thumbnail(path, &cache_dir, max_edge)?;
    if stored
        && THUMB_CACHE_WRITES
            .load(Ordering::Relaxed)
            .is_multiple_of(64)
    {
        prune_thumb_cache(&cache_dir, thumb_cache_max_bytes());
    }
    let (w, h) = thumb.dimensions();
    Some((w, h, thumb.into_raw()))
}

/// Returns the thumbnail and whether it was just written to the cache.
fn cached_thumbnail(path: &Path, cache_dir: &Path, max_edge: u32) -> Option<(RgbImage, bool)> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let key = thumb_cache_key(path, meta.len(), mtime_ns);
    let shard_dir = cache_dir.join(&key[..2]);
    let cache_file = shard_dir.join(format!("{key}.jpg"));

    if let Ok(bytes) = fs::read(&cache_file)
        && !bytes.is_empty()
        && let Ok(dyn_img) = image::load_from_memory(&bytes)
    {
        // Touch the entry so pruning evicts the least recently used thumbnails, not the oldest.
        if let Ok(file) = fs::File::options().write(true).open(&cache_file) {
            let _ = file.set_modified(SystemTime::now());
        }
        return Some((dyn_img.to_rgb8(), false));
    }

    let img = read_rgb_image(path)?;
    let (w, h) = img.dimensions();
    let thumb = if w > max_edge || h > max_edge {
        let scale = (max_edge as f64 / w as f64).min(max_edge as f64 / h as f64);
        let nw = ((w as f64 * scale).round() as u32).max(1);
        let nh = ((h as f64 * scale).round() as u32).max(1);
        imageops::resize(&img, nw, nh, imageops::FilterType::Triangle)
    } else {
        img
    };
    let mut stored = false;
    if let Ok(bytes) = encode_jpeg(&thumb, 82)
        && fs::create_dir_all(&shard_dir).is_ok()
    {
        let seq = THUMB_CACHE_WRITES.fetch_add(1, Ordering::Relaxed);
        let tmp = shard_dir.join(format!("{key}.tmp.{}.{seq}", std::process::id()));
        if fs::write(&tmp, &bytes).is_ok() {
            stored = fs::rename(&tmp, &cache_file).is_ok();
            if !stored {
                let _ = fs::remove_file(&tmp);
            }
        }
    }
    Some((thumb, stored))
}

pub fn dhash(frame: &RgbImage) -> u64 {
    let gray = rgb_to_gray(frame);
    let small = imageops::resize(&gray, 9, 8, imageops::FilterType::Triangle);
    let mut result = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            let left = small.get_pixel(x, y)[0];
            let right = small.get_pixel(x + 1, y)[0];
            result = (result << 1) | u64::from(right > left);
        }
    }
    result
}

pub struct RecentHashes {
    threshold: u32,
    capacity: usize,
    values: Vec<u64>,
}

impl RecentHashes {
    pub fn new(threshold: u32, capacity: usize) -> Self {
        Self {
            threshold: threshold.min(64),
            capacity,
            values: Vec::new(),
        }
    }

    pub fn contains_near(&self, value: u64) -> bool {
        if self.values.is_empty() {
            return false;
        }
        if self.threshold >= 64 {
            return true;
        }
        self.values
            .iter()
            .any(|&cand| (value ^ cand).count_ones() <= self.threshold)
    }

    pub fn add(&mut self, value: u64) {
        if self.values.contains(&value) {
            return;
        }
        if self.values.len() >= self.capacity {
            self.values.remove(0);
        }
        self.values.push(value);
    }
}

fn padding_rgb(options: &Map<String, Value>) -> EngineResult<Rgb<u8>> {
    let val = options
        .get("padding_color")
        .and_then(Value::as_str)
        .unwrap_or("#000000");
    if val.len() != 7 || !val.starts_with('#') {
        return Err(EngineError::msg("Màu viền phải có dạng #RRGGBB."));
    }
    let r = u8::from_str_radix(&val[1..3], 16)
        .map_err(|_| EngineError::msg("Màu viền phải có dạng #RRGGBB."))?;
    let g = u8::from_str_radix(&val[3..5], 16)
        .map_err(|_| EngineError::msg("Màu viền phải có dạng #RRGGBB."))?;
    let b = u8::from_str_radix(&val[5..7], 16)
        .map_err(|_| EngineError::msg("Màu viền phải có dạng #RRGGBB."))?;
    Ok(Rgb([r, g, b]))
}

fn letterbox(
    frame: &RgbImage,
    width: u32,
    height: u32,
    padding: Rgb<u8>,
    upscale: bool,
) -> RgbImage {
    let (sw, sh) = frame.dimensions();
    if (width, height) == (sw, sh) {
        return frame.clone();
    }
    let mut scale = (width as f64 / sw as f64).min(height as f64 / sh as f64);
    if !upscale {
        scale = scale.min(1.0);
    }
    let rw = ((sw as f64 * scale).round() as u32).max(1);
    let rh = ((sh as f64 * scale).round() as u32).max(1);
    let resized = if (scale - 1.0).abs() < f64::EPSILON {
        frame.clone()
    } else {
        imageops::resize(frame, rw, rh, imageops::FilterType::Triangle)
    };
    let left = (width - rw) / 2;
    let top = (height - rh) / 2;
    let mut out = RgbImage::from_pixel(width, height, padding);
    imageops::overlay(&mut out, &resized, left as i64, top as i64);
    out
}

fn axis_starts(source: u32, window: u32, overlap: f64) -> Vec<u32> {
    if source <= window {
        return vec![0];
    }
    let stride = ((window as f64) * (1.0 - overlap)).floor().max(1.0) as u32;
    let mut starts = Vec::new();
    let mut pos = 0u32;
    while pos <= source - window {
        starts.push(pos);
        pos = pos.saturating_add(stride);
    }
    let last = source - window;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

fn source_identity(source: &Path) -> EngineResult<String> {
    let meta = fs::metadata(source)?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let resolved = dunce::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    let identity = format!(
        "{}\0{}\0{}",
        norm_case(&resolved.to_string_lossy()),
        meta.len(),
        mtime_ns
    );
    Ok(sha256_bytes(identity.as_bytes()))
}

fn write_image_atomic(
    frame: &RgbImage,
    destination: &Path,
    image_format: &str,
    quality: u8,
) -> EngineResult<()> {
    let ext = if image_format == "png" { "png" } else { "jpg" };
    let target = destination.with_extension(ext);
    let stem = target
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "frame".to_string());
    let tmp = target.with_file_name(format!("{stem}.partial.{ext}"));
    let encoded = if image_format == "png" {
        encode_png(frame, false)?
    } else {
        encode_jpeg(frame, quality)?
    };
    let res = (|| -> EngineResult<()> {
        fs::write(&tmp, &encoded)?;
        fs::rename(&tmp, &target)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

struct Tile {
    suffix: String,
    rect: Rect,
}

impl Tile {
    fn rect_json(&self) -> Value {
        let (x, y, width, height) = self.rect;
        json!({ "x": x, "y": y, "width": width, "height": height })
    }
}

/// How one source frame turns into output images.
struct CropPlan {
    mode: String,
    width: u32,
    height: u32,
    overlap: (f64, f64),
    padding: Rgb<u8>,
}

impl CropPlan {
    fn new(options: &Map<String, Value>) -> EngineResult<Self> {
        let size = |key: &str| options.get(key).and_then(Value::as_i64).unwrap_or(416);
        let (width, height) = (size("output_width"), size("output_height"));
        let mode = options
            .get("crop_mode")
            .and_then(Value::as_str)
            .unwrap_or("letterbox");
        if !matches!(mode, "center" | "letterbox" | "grid") {
            return Err(EngineError::msg("Cách cắt ảnh này không có."));
        }
        let min_size = if mode == "center" { 1 } else { 16 };
        if !(min_size..=UHD_WIDTH as i64).contains(&width)
            || !(min_size..=UHD_HEIGHT as i64).contains(&height)
        {
            return Err(EngineError::msg("Ảnh lớn nhất là 3840 × 2160 px (4K)."));
        }
        let overlap = |key: &str| options.get(key).and_then(Value::as_f64).unwrap_or(0.2);
        let overlap = (overlap("overlap_x"), overlap("overlap_y"));
        if mode == "grid" && !((0.0..1.0).contains(&overlap.0) && (0.0..1.0).contains(&overlap.1)) {
            return Err(EngineError::msg(
                "Độ chồng giữa các ô phải từ 0% đến dưới 100%.",
            ));
        }
        Ok(Self {
            mode: mode.to_owned(),
            width: width as u32,
            height: height as u32,
            overlap,
            padding: padding_rgb(options)?,
        })
    }

    fn tiles(&self, source_w: u32, source_h: u32) -> EngineResult<Vec<Tile>> {
        let (width, height) = (self.width, self.height);
        match self.mode.as_str() {
            "center" => {
                if width > source_w || height > source_h {
                    return Err(EngineError::msg(format!(
                        "Kích thước cắt {width}×{height} lớn hơn video {source_w}×{source_h}. Hãy chọn kích thước nhỏ hơn."
                    )));
                }
                let (left, top) = ((source_w - width) / 2, (source_h - height) / 2);
                Ok(vec![Tile {
                    suffix: "center".to_owned(),
                    rect: (left, top, width, height),
                }])
            }
            "grid" => {
                let lefts = axis_starts(source_w, width, self.overlap.0);
                let tops = axis_starts(source_h, height, self.overlap.1);
                let (tile_w, tile_h) = (width.min(source_w), height.min(source_h));
                let mut tiles = Vec::with_capacity(lefts.len() * tops.len());
                for (row, &top) in tops.iter().enumerate() {
                    for (col, &left) in lefts.iter().enumerate() {
                        tiles.push(Tile {
                            suffix: format!("r{:02}_c{:02}", row + 1, col + 1),
                            rect: (left, top, tile_w, tile_h),
                        });
                    }
                }
                Ok(tiles)
            }
            _ => Ok(vec![Tile {
                suffix: "full".to_owned(),
                rect: (0, 0, source_w, source_h),
            }]),
        }
    }

    /// Source pixels to output image: untouched for center crops, padded (and for letterbox, scaled)
    /// to the output size otherwise.
    fn finish(&self, crop: RgbImage) -> RgbImage {
        if crop.dimensions() == (self.width, self.height) {
            return crop;
        }
        let upscale = self.mode == "letterbox";
        letterbox(&crop, self.width, self.height, self.padding, upscale)
    }
}

/// Where in a video images are taken: one per window of `interval` frames or seconds.
#[derive(Clone, Copy)]
enum Sampling {
    Frames(u64),
    Seconds { interval: f64, start: f64 },
}

impl Sampling {
    fn new(options: &Map<String, Value>, start: f64) -> EngineResult<Self> {
        let interval = options
            .get("interval")
            .and_then(Value::as_f64)
            .unwrap_or(10.0);
        if interval <= 0.0 || !interval.is_finite() {
            return Err(EngineError::msg("Khoảng cách giữa các ảnh phải lớn hơn 0."));
        }
        match options
            .get("interval_unit")
            .and_then(Value::as_str)
            .unwrap_or("frames")
        {
            "frames" => Ok(Self::Frames((interval as u64).max(1))),
            "seconds" => Ok(Self::Seconds { interval, start }),
            _ => Err(EngineError::msg(
                "Khoảng cách giữa các ảnh phải tính theo frame hoặc giây.",
            )),
        }
    }

    /// Windows sit on a fixed grid, so uneven frame times do not push later samples back.
    fn window(self, frame_index: u64, timestamp: f64) -> u64 {
        match self {
            Self::Frames(step) => frame_index / step,
            // Container timestamps are rounded; 0.1 ms keeps a frame on the boundary in its window.
            Self::Seconds { interval, start } => {
                ((timestamp - start + 1e-4).max(0.0) / interval).floor() as u64
            }
        }
    }

    fn window_start(self, window: u64, fps: f64) -> f64 {
        match self {
            Self::Frames(step) => (window * step) as f64 / fps,
            Self::Seconds { interval, start } => start + window as f64 * interval,
        }
    }
}

/// Seconds of video that can tell how the camera moves at a frame; frames further apart are unrelated.
const MOTION_GAP: f64 = 0.25;
/// Seconds before the start that still tell whether its first frames are smeared.
const MOTION_LEAD: f64 = 0.75;

/// Recent movement of one crop position.
#[derive(Default)]
struct Track {
    thumb: Option<MotionThumb>,
    /// Source pixels moved between each of the last frames.
    moves: VecDeque<f64>,
    /// Speed the picture may still be smeared from.
    speed: f64,
}

impl Track {
    /// A smear outlives the drag: recordings repeat frames, so a smeared frame can be identical to
    /// the one before it, and the encoder restores detail only gradually, over up to half a second.
    const MEMORY: usize = 8;
    /// Frames in which the suspicion halves after that. Forgetting a drag at once let frames through
    /// that were as smeared as the ones just rejected.
    const HALF_LIFE: f64 = 6.0;

    /// Adds the next frame and returns the speed it may be smeared from, in source pixels per frame.
    fn follow(&mut self, luma: &GrayImage) -> f64 {
        let thumb = MotionThumb::new(luma);
        if let Some(before) = self.thumb.as_ref() {
            if self.moves.len() == Self::MEMORY {
                self.moves.pop_front();
            }
            self.moves
                .push_back(thumb.moved_since(before).unwrap_or(0.0));
        }
        self.thumb = Some(thumb);
        let faded = self.speed * 0.5f64.powf(1.0 / Self::HALF_LIFE);
        self.speed = self.moves.iter().copied().fold(faded, f64::max);
        self.speed
    }
}

/// How crisp a crop must be for how fast the scene moved, as a share of what is normal for the video.
/// Still scenes always pass. The faster the drag, the stronger the evidence needed.
///
/// Fitted on 446 hand-labelled frames of VALORANT, Delta Force and CS2 at 1080p and 4K, and checked
/// on 67 frames of footage kept apart: drops 23 of 25 blurred frames and 14% of the crisp ones.
fn required_crispness(motion: f64) -> f64 {
    0.223 * (1.0 + motion).powf(0.4)
}

/// What decides whether a crop is worth an image.
#[derive(Clone, Copy)]
struct Look {
    /// `edge_crispness`, unknown for crops too plain to judge.
    crispness: Option<f64>,
    /// `directional_sharpness`; picks between frames of the same scene that are equally crisp.
    detail: f64,
    /// Speed the crop may be smeared from, in source pixels per frame.
    motion: f64,
}

impl Look {
    fn new(luma: &GrayImage, motion: f64) -> Self {
        Self {
            crispness: edge_crispness(luma),
            detail: directional_sharpness(luma),
            motion,
        }
    }

    /// Orders the frames of a window: crisp for its speed first.
    fn rank(&self) -> f64 {
        self.crispness.unwrap_or(BlurGate::TYPICAL) / required_crispness(self.motion)
            * self.detail.powf(0.1)
    }
}

/// Drops frames smeared by dragging the mouse. Streams and upscaled recordings are softer overall, so
/// crispness is judged against the video's own frames.
#[derive(Default)]
struct BlurGate {
    /// Crispness of every window's best crop so far, sorted.
    seen: Vec<f64>,
}

impl BlurGate {
    /// Crispness of ordinary streamed gameplay, used until enough windows were seen.
    const TYPICAL: f64 = 0.65;
    /// In clean recordings every edge is perfect; a frame need not be.
    const MAX_NORMAL: f64 = 0.7;
    const MIN_SEEN: usize = 12;
    /// Source pixels per frame from which a drag can smear the picture.
    const MIN_MOTION: f64 = 4.0;

    /// Median crispness so far, capped because menus and scoreboards are crisper than any scene.
    fn normal(&self) -> f64 {
        if self.seen.len() < Self::MIN_SEEN {
            return Self::TYPICAL;
        }
        self.seen[self.seen.len() / 2].min(Self::MAX_NORMAL)
    }

    fn is_smeared(&mut self, crispness: Option<f64>, motion: f64) -> bool {
        if let Some(crispness) = crispness {
            let at = self.seen.partition_point(|&seen| seen < crispness);
            self.seen.insert(at, crispness);
        }
        motion >= Self::MIN_MOTION
            && crispness
                .is_none_or(|crispness| crispness < self.normal() * required_crispness(motion))
    }
}

#[derive(Clone)]
struct FrameInfo {
    source: PathBuf,
    source_id: String,
    frame_index: u64,
    timestamp: f64,
    /// Width or height of the whole source frame, whichever is smaller.
    source_side: u32,
}

impl FrameInfo {
    /// The same scene spread over more pixels has weaker steps between them: 4K gameplay scores about
    /// a quarter of 1080p. Without this the minimum sharpness dropped half of a crisp 4K video.
    fn min_sharpness(&self, threshold: f64) -> f64 {
        threshold * (1080.0 / self.source_side as f64).min(1.0).powi(2)
    }
}

/// A crop that may become an image; its pixels are converted to RGB only once it is chosen.
struct Candidate {
    frame: Arc<RawFrame>,
    info: FrameInfo,
    look: Look,
}

/// How many pictures per crop position later ones are compared with.
const SEEN_PICTURES: usize = 512;

/// Consecutive crops that barely differ; only the crispest is written.
struct CropGroup {
    /// The first crop, which limits how far the group can drift.
    anchor: Vec<f32>,
    /// The crop that will be written, once it is not the first one.
    chosen: Option<Vec<f32>>,
    image: RgbImage,
    sharpness: f64,
    rank: f64,
    info: FrameInfo,
    crop_rect: Value,
}

#[derive(Default)]
struct Counts {
    candidate_frames: usize,
    accepted_frames: usize,
    candidate_crops: usize,
    accepted_crops: usize,
    duplicate_crops: usize,
    blurry_crops: usize,
    empty_crops: usize,
    exported_images: usize,
    skipped_files: usize,
    failed_sources: usize,
}

impl Counts {
    fn to_json(&self) -> Map<String, Value> {
        [
            ("candidate_frames", self.candidate_frames),
            ("accepted_frames", self.accepted_frames),
            ("candidate_crops", self.candidate_crops),
            ("accepted_crops", self.accepted_crops),
            ("duplicate_crops", self.duplicate_crops),
            ("blurry_crops", self.blurry_crops),
            ("empty_crops", self.empty_crops),
            ("exported_images", self.exported_images),
            ("skipped_files", self.skipped_files),
            ("failed_sources", self.failed_sources),
        ]
        .into_iter()
        .map(|(key, count)| (key.to_owned(), json!(count)))
        .collect()
    }
}

struct SourceProgress {
    index: usize,
    total: usize,
    name: String,
    frame_start: u64,
    frame_end: Option<u64>,
}

/// Tells whether a picture shows an object.
type ObjectCheck<'a> = Box<dyn FnMut(&RgbImage) -> EngineResult<bool> + 'a>;

struct Extraction<'a> {
    output: PathBuf,
    ext: &'static str,
    file_behavior: String,
    plan: CropPlan,
    dup_threshold: f64,
    filter_duplicates: bool,
    filter_blurry: bool,
    pick_sharpest: bool,
    blur_threshold: f64,
    max_images: usize,
    cancel_file: Option<PathBuf>,
    /// Only pictures that pass are written.
    shows_object: Option<ObjectCheck<'a>>,

    counts: Counts,
    images: Vec<Value>,
    /// Keyed by crop position, ordered so runs write images in the same order.
    groups: BTreeMap<String, CropGroup>,
    /// Pictures already taken from this video at each crop position.
    seen_pictures: BTreeMap<String, VecDeque<Vec<f32>>>,
    claimed_paths: HashSet<String>,
    /// See `output_names`.
    names: HashMap<PathBuf, String>,
    cancelled: bool,
    /// Why the object check stopped the run.
    failure: Option<EngineError>,
    started: Instant,
    last_tick: Instant,
    writer: mpsc::SyncSender<(RgbImage, PathBuf)>,
    progress: Option<ProgressFn<'a>>,
}

impl Extraction<'_> {
    /// Existing files count too, so running the same extraction again adds nothing new.
    fn limit_reached(&self) -> bool {
        self.max_images > 0
            && self.counts.exported_images + self.counts.skipped_files >= self.max_images
    }

    fn should_stop(&self) -> bool {
        self.cancelled || self.failure.is_some() || self.limit_reached()
    }

    fn check_cancelled(&mut self) {
        self.cancelled |= self.cancel_file.as_ref().is_some_and(|file| file.exists());
    }

    fn emit_progress(&mut self, source: &SourceProgress, frame_index: i64) {
        self.last_tick = Instant::now();
        let Some(callback) = self.progress.as_mut() else {
            return;
        };
        let mut event = self.counts.to_json();
        let elapsed = (self.started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        for (key, value) in [
            ("source_index", json!(source.index + 1)),
            ("source_total", json!(source.total)),
            ("source_name", json!(source.name)),
            ("frame_index", json!(frame_index)),
            ("frame_start", json!(source.frame_start)),
            ("frame_end", json!(source.frame_end)),
            ("elapsed_seconds", json!(elapsed)),
        ] {
            event.insert(key.to_owned(), value);
        }
        callback(Value::Object(event));
    }

    /// Reports progress and checks for a stop request a few times a second, however far apart the
    /// sampled frames are.
    fn tick(&mut self, source: &SourceProgress, frame_index: u64) {
        if self.last_tick.elapsed() >= Duration::from_millis(200) {
            self.emit_progress(source, frame_index as i64);
            self.check_cancelled();
        }
    }

    fn write(&mut self, group: CropGroup, suffix: &str) {
        if self.limit_reached() {
            return;
        }
        let info = &group.info;
        let name = &self.names[&info.source];
        let base = format!("{name}_frame_{:06}_{suffix}", info.frame_index);
        let mut target = self.output.join(format!("{base}.{}", self.ext));
        let claimed = &self.claimed_paths;
        let taken =
            |path: &Path| path.exists() || claimed.contains(&norm_case(&path.to_string_lossy()));
        if self.file_behavior == "skip" && taken(&target) {
            self.counts.skipped_files += 1;
            return;
        }
        if self.file_behavior == "rename" {
            let mut version = 1u64;
            while taken(&target) {
                target = self.output.join(format!("{base}_{version}.{}", self.ext));
                version += 1;
            }
        }
        self.images.push(json!({
            "path": target.to_string_lossy(),
            "source_path": info.source.to_string_lossy(),
            "source_id": info.source_id,
            "frame_index": info.frame_index,
            "timestamp_seconds": info.timestamp,
            "crop_rect": group.crop_rect,
            "width": group.image.width(),
            "height": group.image.height(),
            "sharpness_score": group.sharpness,
            "overwritten": target.exists(),
        }));
        self.claimed_paths
            .insert(norm_case(&target.to_string_lossy()));
        self.counts.exported_images += 1;
        let _ = self.writer.send((group.image, target));
    }

    fn flush_groups(&mut self) {
        for (suffix, group) in std::mem::take(&mut self.groups) {
            self.write(group, &suffix);
        }
    }

    /// Filters one chosen crop and writes it, or merges it into the group of crops it resembles.
    /// Returns whether it stands for a new image.
    fn submit(
        &mut self,
        tile: &Tile,
        candidate: Candidate,
        mut gate: Option<&mut BlurGate>,
    ) -> bool {
        self.counts.candidate_crops += 1;
        let crop = candidate.frame.rgb(tile.rect);
        let gray = rgb_to_gray(&crop);
        let sharpness = directional_sharpness(&gray);
        let look = candidate.look;
        let smeared = gate
            .as_deref_mut()
            .is_some_and(|gate| gate.is_smeared(look.crispness, look.motion));
        let too_plain = sharpness < candidate.info.min_sharpness(self.blur_threshold);
        if self.filter_blurry && (smeared || too_plain) {
            self.counts.blurry_crops += 1;
            return false;
        }
        let image = self.plan.finish(crop);
        // Before merging, or a picture with an object could vanish into a similar empty one.
        match self.shows_object.as_mut().map(|check| check(&image)) {
            None | Some(Ok(true)) => {}
            Some(Ok(false)) => {
                self.counts.empty_crops += 1;
                return false;
            }
            Some(Err(error)) => {
                self.failure = Some(error);
                return false;
            }
        }
        let group = CropGroup {
            anchor: gray_signature(&gray),
            chosen: None,
            image,
            sharpness,
            rank: look.rank(),
            info: candidate.info,
            crop_rect: tile.rect_json(),
        };
        if !self.filter_duplicates {
            self.counts.accepted_crops += 1;
            self.write(group, &tile.suffix);
            return true;
        }
        let from_video = gate.is_some();
        if let Some(open) = self.groups.get_mut(&tile.suffix) {
            let repeats = |old: &Vec<f32>| same_picture(old, &group.anchor, self.dup_threshold);
            let in_group = repeats(&open.anchor);
            if in_group || open.chosen.as_ref().is_some_and(repeats) {
                self.counts.duplicate_crops += 1;
                if in_group && group.rank > open.rank {
                    *open = CropGroup {
                        anchor: std::mem::take(&mut open.anchor),
                        chosen: Some(group.anchor),
                        ..group
                    };
                }
                return false;
            }
        }
        // Menus, scoreboards and held angles come back many times in one video.
        let seen = self.seen_pictures.entry(tile.suffix.clone()).or_default();
        if from_video
            && seen
                .par_iter()
                .any(|old| same_picture(old, &group.anchor, self.dup_threshold))
        {
            self.counts.duplicate_crops += 1;
            return false;
        }
        seen.push_back(group.anchor.clone());
        self.counts.accepted_crops += 1;
        if let Some(mut closed) = self.groups.insert(tile.suffix.clone(), group) {
            seen.extend(closed.chosen.take());
            while seen.len() > SEEN_PICTURES {
                seen.pop_front();
            }
            self.write(closed, &tile.suffix);
        }
        true
    }

    /// Submits the chosen crop of every tile of one window.
    fn submit_window(
        &mut self,
        tiles: &[Tile],
        best: &mut [Option<Candidate>],
        mut gate: Option<&mut BlurGate>,
    ) {
        if best.iter().all(Option::is_none) {
            return;
        }
        self.counts.candidate_frames += 1;
        let mut accepted = false;
        for (tile, slot) in tiles.iter().zip(best) {
            if let Some(candidate) = slot.take() {
                accepted |= self.submit(tile, candidate, gate.as_deref_mut());
            }
        }
        self.counts.accepted_frames += usize::from(accepted);
    }

    fn extract_image(&mut self, source: &Path) -> EngineResult<()> {
        let image =
            read_rgb_image(source).ok_or_else(|| EngineError::msg("Không đọc được ảnh."))?;
        let tiles = self.plan.tiles(image.width(), image.height())?;
        let info = FrameInfo {
            source: source.to_path_buf(),
            source_id: source_identity(source)?,
            frame_index: 0,
            timestamp: 0.0,
            source_side: image.width().min(image.height()),
        };
        let frame = Arc::new(RawFrame::from_rgb(image, (0, 0)));
        let mut crops: Vec<Option<Candidate>> = tiles
            .iter()
            .map(|tile| {
                Some(Candidate {
                    look: Look::new(&frame.luma(tile.rect), 0.0),
                    frame: Arc::clone(&frame),
                    info: info.clone(),
                })
            })
            .collect();
        self.submit_window(&tiles, &mut crops, None);
        Ok(())
    }

    fn extract_video(
        &mut self,
        source: &Path,
        span: &mut SourceProgress,
        options: &Map<String, Value>,
    ) -> EngineResult<()> {
        let mut reader = VideoReader::open(source)?;
        let meta = reader.metadata();
        let fps = meta.fps;
        let start_seconds = options
            .get("start_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            .max(0.0);
        let end_seconds = options.get("end_seconds").and_then(Value::as_f64);
        let sampling = Sampling::new(options, start_seconds)?;
        if let Some(fps) = fps {
            let frame_at = |seconds: f64| (seconds * fps).round().max(0.0) as u64;
            span.frame_start = frame_at(start_seconds);
            span.frame_end = match (end_seconds, meta.frame_count) {
                (Some(end), count) => {
                    let end = frame_at(end).max(span.frame_start + 1);
                    Some(count.map_or(end, |count| count.min(end)))
                }
                (None, count) => count.filter(|&count| count > span.frame_start),
            };
        }
        self.emit_progress(span, span.frame_start as i64);

        // Jump to the key frame before the start instead of decoding everything before it
        // (a 3 s span 150 s into a 4K video took 69 s instead of 2.4 s).
        if fps.is_some() && start_seconds > 0.0 {
            reader.seek_before(start_seconds)?;
        }
        let source_id = source_identity(source)?;
        let mut gate = BlurGate::default();
        let mut size = (0, 0);
        let mut tiles: Vec<Tile> = Vec::new();
        let mut best: Vec<Option<Candidate>> = Vec::new();

        let mut sample_windows = || -> EngineResult<()> {
            let mut current_window: Option<u64> = None;
            let mut can_mid_seek = !self.pick_sharpest;
            let mut decoded = 0u64;
            let mut last_index: Option<u64> = None;
            let mut last_ts = -1.0f64;
            let mut tracks: Vec<Track> = Vec::new();
            let mut tracked_ts = -1.0f64;
            while let Some((reported, width, height, sample)) = reader.read_next_sample()? {
                let fallback = fps.map_or(decoded as f64, |f| decoded as f64 / f);
                let ts = if reported.is_finite() && reported > last_ts {
                    reported
                } else {
                    fallback
                };
                last_ts = ts;
                // Frame numbers follow the timestamp so they stay right after seeking, and match
                // the frame index the preview seeks to. Kept strictly increasing for file names.
                let by_time = fps.map_or(decoded, |f| (ts * f).round().max(0.0) as u64);
                let frame_index = last_index.map_or(by_time, |last| by_time.max(last + 1));
                last_index = Some(frame_index);
                decoded += 1;

                self.tick(span, frame_index);
                if self.cancelled || end_seconds.is_some_and(|end| ts > end) {
                    break;
                }
                // Frames just before the start only show whether the camera is already moving.
                let before_start = ts < start_seconds;
                if before_start && (!self.filter_blurry || ts < start_seconds - MOTION_LEAD) {
                    continue;
                }

                let window = sampling.window(frame_index, ts);
                let entered = !before_start && current_window != Some(window);
                let wanted = entered || (self.pick_sharpest && !before_start);
                // Blur is judged by comparing with the frames before, which must then be copied too.
                if !wanted && !self.filter_blurry {
                    continue;
                }
                if !before_start {
                    current_window = Some(window);
                }
                if entered || size != (width, height) {
                    self.submit_window(&tiles, &mut best, Some(&mut gate));
                    if self.should_stop() {
                        break;
                    }
                }
                if size != (width, height) {
                    size = (width, height);
                    tiles = self.plan.tiles(width, height)?;
                    best = tiles.iter().map(|_| None).collect();
                }
                // After a jump the frame before is unrelated.
                if tracks.len() != tiles.len() || ts - tracked_ts > MOTION_GAP {
                    tracks = tiles.iter().map(|_| Track::default()).collect();
                }
                tracked_ts = ts;

                // A single tile needs only its own pixels copied from the GPU.
                let region = match tiles.as_slice() {
                    [tile] => tile.rect,
                    _ => (0, 0, width, height),
                };
                let frame = Arc::new(reader.copy_sample(&sample, region)?);
                let looks: Vec<Option<Look>> = tiles
                    .par_iter()
                    .zip(&mut tracks)
                    .map(|(tile, track)| {
                        let luma = frame.luma(tile.rect);
                        let motion = track.follow(&luma);
                        wanted.then(|| Look::new(&luma, motion))
                    })
                    .collect();
                for (slot, look) in best.iter_mut().zip(looks) {
                    let Some(look) = look else { continue };
                    if slot
                        .as_ref()
                        .is_none_or(|best| look.rank() > best.look.rank())
                    {
                        *slot = Some(Candidate {
                            frame: Arc::clone(&frame),
                            info: FrameInfo {
                                source: source.to_path_buf(),
                                source_id: source_id.clone(),
                                frame_index,
                                timestamp: ts,
                                source_side: width.min(height),
                            },
                            look,
                        });
                    }
                }
                if !wanted {
                    continue;
                }

                // When sampling sparsely (>= 4 s apart), skip ahead via keyframe seek.
                if can_mid_seek && let Some(fps) = fps {
                    let target = sampling.window_start(window + 1, fps);
                    if target - ts >= 4.0 && end_seconds.is_none_or(|end| target <= end) {
                        can_mid_seek = reader.try_seek_forward(ts, target)?;
                    }
                }
            }
            Ok(())
        };
        let result = sample_windows();
        // Also after a decode error: what was already chosen is good.
        self.submit_window(&tiles, &mut best, Some(&mut gate));
        result
    }
}

/// Start of the file name of every image cut from each source. Sources that share a name, here or
/// among `others` in the same folder, get a short code of their path added, or their images would
/// replace each other.
fn output_names(selected: &[PathBuf], others: &[String]) -> HashMap<PathBuf, String> {
    let stem = |path: &Path| {
        path.file_stem()
            .map_or_else(|| "frame".to_owned(), |s| s.to_string_lossy().into_owned())
    };
    let key = |path: &Path| norm_case(&path.to_string_lossy());
    let others = others
        .iter()
        .map(|path| dunce::canonicalize(path).unwrap_or_else(|_| PathBuf::from(path)));
    let mut sharing: HashMap<String, HashSet<String>> = HashMap::new();
    for path in selected.iter().cloned().chain(others) {
        sharing
            .entry(norm_case(&stem(&path)))
            .or_default()
            .insert(key(&path));
    }
    selected
        .iter()
        .map(|path| {
            let stem = stem(path);
            let name = if sharing[&norm_case(&stem)].len() > 1 {
                format!("{stem}-{}", &sha256_bytes(key(path).as_bytes())[..6])
            } else {
                stem
            };
            (path.clone(), name)
        })
        .collect()
}

/// `other_sources` are the videos of the folder that are not extracted now.
pub fn extract_frames(
    source_paths: &[String],
    other_sources: &[String],
    output_dir: &str,
    options: &Map<String, Value>,
    cancel_file: Option<PathBuf>,
    progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    let shows_object = ObjectFilter::from_options(options)?.map(|mut filter| {
        Box::new(move |image: &RgbImage| filter.shows_object(image)) as ObjectCheck<'_>
    });
    run_extraction(
        source_paths,
        other_sources,
        output_dir,
        options,
        cancel_file,
        shows_object,
        progress,
    )
}

fn run_extraction<'a>(
    source_paths: &[String],
    other_sources: &[String],
    output_dir: &str,
    options: &Map<String, Value>,
    cancel_file: Option<PathBuf>,
    shows_object: Option<ObjectCheck<'a>>,
    progress: Option<ProgressFn<'a>>,
) -> EngineResult<Value> {
    let output = resolve_path(output_dir)?;
    fs::create_dir_all(&output)?;

    let plan = CropPlan::new(options)?;
    let image_format = options
        .get("image_format")
        .and_then(Value::as_str)
        .unwrap_or("png");
    if image_format != "jpg" && image_format != "png" {
        return Err(EngineError::msg("Chỉ lưu được ảnh JPG hoặc PNG."));
    }
    let quality = options
        .get("jpeg_quality")
        .and_then(Value::as_i64)
        .unwrap_or(92);
    if !(1..=100).contains(&quality) {
        return Err(EngineError::msg("Chất lượng JPG phải từ 1 đến 100."));
    }
    let file_behavior = options
        .get("existing_file_behavior")
        .and_then(Value::as_str)
        .unwrap_or("skip");
    if !matches!(file_behavior, "skip" | "overwrite" | "rename") {
        return Err(EngineError::msg("Cách xử lý ảnh trùng tên không đúng."));
    }
    let dup_threshold = similarity_threshold(options.get("similarity_threshold"))?;
    let flag = |key: &str| options.get(key).and_then(Value::as_bool).unwrap_or(false);

    let (selected_paths, _) = candidate_paths(source_paths);
    // Overlap GPU video decode with CPU PNG/JPEG encoding via a bounded producer-consumer queue,
    // sized by memory: 64 waiting 4K images would take 1.6 GB.
    const WRITE_QUEUE_BYTES: usize = 256 * 1024 * 1024;
    const WRITE_BATCH: usize = 32;
    let image_bytes = plan.width as usize * plan.height as usize * 3;
    let queue_cap = (WRITE_QUEUE_BYTES / image_bytes).clamp(2, 64);
    let write_failures: Mutex<Vec<(String, EngineError)>> = Mutex::new(Vec::new());
    let mut errors: Vec<Value> = Vec::new();
    let started = Instant::now();

    let (mut counts, mut images, cancelled) = std::thread::scope(|scope| {
        let (tx, rx) = mpsc::sync_channel::<(RgbImage, PathBuf)>(queue_cap);
        let failures = &write_failures;
        scope.spawn(move || {
            while let Ok(first) = rx.recv() {
                let batch: Vec<(RgbImage, PathBuf)> = std::iter::once(first)
                    .chain(rx.try_iter())
                    .take(WRITE_BATCH.min(queue_cap))
                    .collect();
                let failed: Vec<(String, EngineError)> = batch
                    .par_iter()
                    .filter_map(|(image, target)| {
                        write_image_atomic(image, target, image_format, quality as u8)
                            .err()
                            .map(|error| (target.to_string_lossy().into_owned(), error))
                    })
                    .collect();
                if let Ok(mut guard) = failures.lock() {
                    guard.extend(failed);
                }
            }
        });

        let mut job = Extraction {
            output,
            ext: if image_format == "png" { "png" } else { "jpg" },
            file_behavior: file_behavior.to_owned(),
            plan,
            dup_threshold,
            filter_duplicates: flag("filter_duplicates"),
            filter_blurry: flag("filter_blurry"),
            pick_sharpest: flag("pick_sharpest_in_window"),
            blur_threshold: options
                .get("blur_threshold")
                .and_then(Value::as_f64)
                .unwrap_or(60.0),
            max_images: options
                .get("max_frames")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .max(0) as usize,
            cancel_file,
            shows_object,
            counts: Counts::default(),
            images: Vec::new(),
            groups: BTreeMap::new(),
            seen_pictures: BTreeMap::new(),
            claimed_paths: HashSet::new(),
            names: output_names(&selected_paths, other_sources),
            cancelled: false,
            failure: None,
            started,
            last_tick: started,
            writer: tx,
            progress,
        };
        for (index, source) in selected_paths.iter().enumerate() {
            job.check_cancelled();
            if job.should_stop() {
                break;
            }
            let is_image = is_image_ext(source);
            let mut span = SourceProgress {
                index,
                total: selected_paths.len(),
                name: source
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                frame_start: 0,
                frame_end: is_image.then_some(1),
            };
            let result = if is_image {
                job.extract_image(source)
            } else {
                // Similar shots from different videos are different images.
                job.flush_groups();
                job.seen_pictures.clear();
                let result = job.extract_video(source, &mut span, options);
                job.flush_groups();
                result
            };
            if let Err(err) = result {
                job.counts.failed_sources += 1;
                errors.push(json!({
                    "path": source.to_string_lossy(),
                    "message": err.to_string(),
                }));
            }
            job.emit_progress(&span, -1);
        }
        job.flush_groups();
        if let Some(error) = job.failure.take() {
            errors.push(json!({
                "path": "",
                "message": format!("Lọc bằng AI bị dừng giữa chừng: {error}"),
            }));
        }
        // Dropping the job closes the queue; the scope then waits for the writer to finish.
        (job.counts, job.images, job.cancelled)
    });

    if let Ok(mut failures) = write_failures.into_inner()
        && !failures.is_empty()
    {
        let failed: HashSet<String> = failures.iter().map(|(path, _)| path.clone()).collect();
        images.retain(|item| {
            !item
                .get("path")
                .and_then(Value::as_str)
                .is_some_and(|path| failed.contains(path))
        });
        counts.exported_images = counts.exported_images.saturating_sub(failures.len());
        counts.failed_sources += 1;
        let (path, err) = failures.remove(0);
        errors.push(json!({
            "path": path,
            "message": err.to_string(),
        }));
    }

    let mut report = counts.to_json();
    let elapsed = (started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    for (key, value) in [
        ("elapsed_seconds", json!(elapsed)),
        ("cancelled", json!(cancelled)),
        ("images", Value::Array(images)),
        ("extraction_settings", Value::Object(options.clone())),
        ("errors", Value::Array(errors)),
    ] {
        report.insert(key.to_owned(), value);
    }
    Ok(Value::Object(report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thumb_cache_hits_invalidates_and_prunes() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache_dir = dir.path().join("thumb-cache");
        let img1 = dir.path().join("a.png");
        let img2 = dir.path().join("b.png");

        let mut a = RgbImage::new(240, 240);
        for p in a.pixels_mut() {
            *p = Rgb([20, 120, 220]);
        }
        a.save(&img1).unwrap();

        let mut b = RgbImage::new(240, 240);
        for p in b.pixels_mut() {
            *p = Rgb([220, 80, 30]);
        }
        b.save(&img2).unwrap();

        let (first, stored) = cached_thumbnail(&img1, &cache_dir, 180).unwrap();
        assert!(stored);
        assert_eq!(first.dimensions(), (180, 180));

        let (again, stored) = cached_thumbnail(&img1, &cache_dir, 180).unwrap();
        assert!(!stored, "unchanged file must come from the cache");
        assert_eq!(again.dimensions(), (180, 180));

        // New content under the same path must not reuse the old thumbnail.
        b.save(&img1).unwrap();
        let (changed, stored) = cached_thumbnail(&img1, &cache_dir, 180).unwrap();
        assert!(stored);
        assert_ne!(first.get_pixel(0, 0), changed.get_pixel(0, 0));

        // Populate second image and prune with a tiny byte limit (1 byte)
        assert!(cached_thumbnail(&img2, &cache_dir, 180).unwrap().1);
        prune_thumb_cache(&cache_dir, 1);

        let mut remaining = 0usize;
        for shard in fs::read_dir(&cache_dir).unwrap().flatten() {
            for f in fs::read_dir(shard.path()).unwrap().flatten() {
                if f.path().extension().and_then(|e| e.to_str()) == Some("jpg") {
                    remaining += 1;
                }
            }
        }
        assert_eq!(remaining, 0);
    }

    #[test]
    fn sampling_windows_do_not_drift_with_uneven_frame_times() {
        let options = json!({ "interval": 0.1, "interval_unit": "seconds" });
        let sampling = Sampling::new(options.as_object().unwrap(), 2.0).unwrap();
        // Every frame arrives 30 ms late: still one window per 0.1 s.
        let windows: Vec<u64> = (0..50)
            .map(|k| sampling.window(0, 2.0 + k as f64 * 0.1 + 0.03))
            .collect();
        assert_eq!(windows, (0..50).collect::<Vec<u64>>());
        // 2.2999999 is the container's rounding of 2.3.
        assert_eq!(sampling.window(0, 2.299_999_9), 3);

        let options = json!({ "interval": 10, "interval_unit": "frames" });
        let sampling = Sampling::new(options.as_object().unwrap(), 0.0).unwrap();
        // A dropped frame 20 must not lose the window it would have started.
        assert_eq!((sampling.window(19, 0.0), sampling.window(21, 0.0)), (1, 2));
    }

    #[test]
    fn a_smear_needs_motion_and_a_faster_drag_needs_a_crisper_frame() {
        let mut gate = BlurGate::default();
        assert!(!gate.is_smeared(Some(0.2), 0.0), "soft but still");
        assert!(gate.is_smeared(Some(0.2), 8.0), "soft while dragging");
        assert!(!gate.is_smeared(Some(0.5), 8.0), "crisp in a slow pan");
        assert!(gate.is_smeared(Some(0.5), 50.0), "same look in a flick");
        assert!(!gate.is_smeared(Some(1.0), 68.0), "crisp in a flick");
        assert!(gate.is_smeared(None, 50.0), "nothing proves it is crisp");

        // In footage that is soft throughout, ordinary frames must survive a pan.
        let mut gate = BlurGate::default();
        for _ in 0..BlurGate::MIN_SEEN {
            gate.is_smeared(Some(0.4), 0.0);
        }
        assert!(!gate.is_smeared(Some(0.3), 8.0));
        assert!(gate.is_smeared(Some(0.15), 8.0));

        // In footage without motion blur every frame is perfect, and a slightly softer one is fine.
        let mut gate = BlurGate::default();
        for _ in 0..BlurGate::MIN_SEEN {
            gate.is_smeared(Some(1.0), 0.0);
        }
        assert!(!gate.is_smeared(Some(0.75), 30.0));
    }

    #[test]
    fn the_minimum_sharpness_follows_the_resolution() {
        let info = |source_side| FrameInfo {
            source: PathBuf::new(),
            source_id: String::new(),
            frame_index: 0,
            timestamp: 0.0,
            source_side,
        };
        assert_eq!(info(2160).min_sharpness(20.0), 5.0);
        assert_eq!(info(1080).min_sharpness(20.0), 20.0);
        assert_eq!(info(64).min_sharpness(20.0), 20.0);
    }

    #[test]
    fn a_track_remembers_a_drag_that_just_ended() {
        let frame = |shift: u32| {
            GrayImage::from_fn(320, 320, |x, y| {
                image::Luma([60 + (((x + shift) / 20 * 7919 + y / 20 * 104_729) % 97) as u8])
            })
        };
        let mut track = Track::default();
        assert_eq!(track.follow(&frame(0)), 0.0);
        let drag = track.follow(&frame(16));
        assert!(drag >= 16.0);
        // Repeated frames right after the drag still count as moving, later ones do not.
        for _ in 0..Track::MEMORY - 1 {
            assert_eq!(track.follow(&frame(16)), drag);
        }
        // Detail comes back gradually, so the suspicion fades instead of ending at once.
        let fading = track.follow(&frame(16));
        assert!((drag / 2.0..drag).contains(&fading), "{fading}");
        for _ in 0..30 {
            track.follow(&frame(16));
        }
        assert!(track.follow(&frame(16)) < BlurGate::MIN_MOTION);
    }

    #[test]
    fn image_limit_counts_written_images_and_a_stop_request_ends_the_run() {
        let dir = tempfile::TempDir::new().unwrap();
        // The engine reports full paths; the temp folder may be given as a short one (RUNNER~1).
        let root = dunce::canonicalize(dir.path()).unwrap();
        let sources: Vec<String> = (0..6u8)
            .map(|k| {
                let path = root.join(format!("{k}.png"));
                // The first three are blank and get filtered; they must not use up the limit.
                RgbImage::from_fn(64, 64, |x, y| {
                    let v = if k < 3 {
                        90
                    } else {
                        ((x * y * (k as u32 + 3)) % 251) as u8
                    };
                    Rgb([v, v, v])
                })
                .save(&path)
                .unwrap();
                path.to_string_lossy().into_owned()
            })
            .collect();
        let out = dir.path().join("out").to_string_lossy().into_owned();
        let options = json!({
            "crop_mode": "center", "output_width": 64, "output_height": 64,
            "filter_blurry": true, "blur_threshold": 20, "max_frames": 2,
        });
        let options = options.as_object().unwrap();
        let first = extract_frames(&sources, &[], &out, options, None, None).unwrap();
        assert_eq!(first["blurry_crops"], 3);
        assert_eq!(first["exported_images"], 2);
        assert_eq!(first["cancelled"], false);
        // The same run again finds its files and adds nothing.
        let again = extract_frames(&sources, &[], &out, options, None, None).unwrap();
        assert_eq!(again["exported_images"], 0);
        assert_eq!(again["skipped_files"], 2);

        // Pictures without an object are left out and do not use up the limit either.
        let run = |check: ObjectCheck<'_>, name: &str| {
            let out = dir.path().join(name).to_string_lossy().into_owned();
            run_extraction(&sources, &[], &out, options, None, Some(check), None).unwrap()
        };
        let mut looked = 0;
        let second_only = Box::new(|_: &RgbImage| {
            looked += 1;
            Ok(looked == 2)
        });
        let filtered = run(second_only, "filtered");
        assert_eq!(looked, 3, "blurry pictures never reach the model");
        assert_eq!(filtered["empty_crops"], 2);
        assert_eq!(filtered["exported_images"], 1);
        assert_eq!(filtered["images"][0]["source_path"], json!(sources[4]));
        let failed = run(Box::new(|_| Err(EngineError::msg("mất GPU"))), "failed");
        assert_eq!(failed["exported_images"], 0);
        assert_eq!(failed["errors"].as_array().unwrap().len(), 1);

        let marker = dir.path().join("stop.cancel");
        fs::write(&marker, b"cancel").unwrap();
        let out = dir.path().join("stopped").to_string_lossy().into_owned();
        let stopped = extract_frames(&sources, &[], &out, options, Some(marker), None).unwrap();
        assert_eq!(stopped["cancelled"], true);
        assert_eq!(stopped["exported_images"], 0);
    }

    #[test]
    fn sources_with_the_same_name_keep_separate_images() {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dunce::canonicalize(dir.path()).unwrap();
        let sources: Vec<String> = ["a", "b"]
            .iter()
            .enumerate()
            .map(|(k, folder)| {
                fs::create_dir(root.join(folder)).unwrap();
                let path = root.join(folder).join("clip.png");
                RgbImage::from_fn(64, 64, |x, y| {
                    Rgb([((x * y * (k as u32 + 3)) % 251) as u8; 3])
                })
                .save(&path)
                .unwrap();
                path.to_string_lossy().into_owned()
            })
            .collect();
        let options = json!({ "output_width": 64, "output_height": 64 });
        let options = options.as_object().unwrap();
        let names = |selected: &[String], others: &[String], out: &str| -> Vec<String> {
            let out = root.join(out).to_string_lossy().into_owned();
            let report = extract_frames(selected, others, &out, options, None, None).unwrap();
            let images = report["images"].as_array().unwrap();
            images
                .iter()
                .map(|i| Path::new(i["path"].as_str().unwrap()))
                .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
                .collect()
        };
        let both = names(&sources, &[], "both");
        assert_eq!(both.len(), 2);
        assert_ne!(both[0], both[1]);
        // One at a time gives the same names, so a second run finds the files of the first.
        assert_eq!(names(&sources[1..], &sources, "one"), both[1..]);
        assert_eq!(
            names(&sources[..1], &[], "alone"),
            ["clip_frame_000000_full.png"]
        );
    }
}
