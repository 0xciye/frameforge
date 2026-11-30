use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::{ColorType, ImageEncoder, Rgb, RgbImage, imageops};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::ProgressFn;
use crate::error::{EngineError, EngineResult};
use crate::similarity::{
    difference_percent, gray_pixel, gray_sharpness, rgb_signature, rgb_to_gray,
    similarity_threshold,
};
use crate::util::{norm_case, resolve_existing, resolve_path, sha256_bytes};
use crate::video::{UHD_HEIGHT, UHD_WIDTH, VideoReader, read_video_frame, require_uhd};

pub const IMAGE_EXTENSIONS: &[&str] = &[".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"];
pub const VIDEO_EXTENSIONS: &[&str] = &[".avi", ".mkv", ".mov", ".mp4", ".webm"];
pub const MAX_GALLERY_FILES: usize = 500;
pub const MAX_THUMBNAIL_REQUEST: usize = 64;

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
            for px in pixels.chunks_exact(4) {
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

fn decode_png_fast_gray(bytes: &[u8]) -> Option<image::GrayImage> {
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
        zune_png::zune_core::colorspace::ColorSpace::Luma => {
            image::GrayImage::from_raw(w, h, pixels)
        }
        zune_png::zune_core::colorspace::ColorSpace::RGB => {
            let mut out = vec![0u8; (w as usize) * (h as usize)];
            for (d, px) in out.iter_mut().zip(pixels.chunks_exact(3)) {
                *d = gray_pixel(px[0], px[1], px[2]);
            }
            image::GrayImage::from_raw(w, h, out)
        }
        zune_png::zune_core::colorspace::ColorSpace::RGBA => {
            let mut out = vec![0u8; (w as usize) * (h as usize)];
            for (d, px) in out.iter_mut().zip(pixels.chunks_exact(4)) {
                *d = gray_pixel(px[0], px[1], px[2]);
            }
            image::GrayImage::from_raw(w, h, out)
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
            .map_err(|e| EngineError::msg(format!("Không giải mã được ảnh: {e}")))?
            .to_rgb8()
    };
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(EngineError::msg("Kích thước ảnh không hợp lệ."));
    }
    Ok((w, h, img.into_raw(), fingerprint))
}

pub fn read_gray_image(path: &Path) -> Option<image::GrayImage> {
    let bytes = fs::read(path).ok()?;
    if bytes.is_empty() {
        return None;
    }
    if let Some(img) = decode_png_fast_gray(&bytes) {
        return Some(img);
    }
    let dyn_img = image::load_from_memory(&bytes).ok()?;
    match dyn_img {
        image::DynamicImage::ImageLuma8(g) => Some(g),
        image::DynamicImage::ImageRgb8(rgb) => Some(rgb_to_gray(&rgb)),
        image::DynamicImage::ImageRgba8(rgba) => {
            let (w, h) = rgba.dimensions();
            let mut out = image::GrayImage::new(w, h);
            let src = rgba.as_raw();
            let dst = out.as_mut();
            for (d, px) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = gray_pixel(px[0], px[1], px[2]);
            }
            Some(out)
        }
        other => Some(rgb_to_gray(&other.to_rgb8())),
    }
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

fn thumbnail_jpeg_bytes(img: &RgbImage, max_edge: u32) -> EngineResult<Vec<u8>> {
    let (w, h) = img.dimensions();
    let scale = (max_edge as f64 / w.max(h) as f64).min(1.0);
    let thumb = if scale < 1.0 {
        let nw = ((w as f64 * scale).round() as u32).max(1);
        let nh = ((h as f64 * scale).round() as u32).max(1);
        imageops::resize(img, nw, nh, imageops::FilterType::Triangle)
    } else {
        img.clone()
    };
    encode_jpeg(&thumb, 68)
}

fn thumbnail_data_url(img: &RgbImage, max_edge: u32) -> EngineResult<String> {
    let bytes = thumbnail_jpeg_bytes(img, max_edge)?;
    Ok(format!("data:image/jpeg;base64,{}", BASE64.encode(bytes)))
}

fn thumb_cache_dir() -> PathBuf {
    crate::util::app_data_dir().join("thumb-cache")
}

fn thumb_cache_max_bytes() -> (u64, bool) {
    if let Some(raw) = std::env::var_os("FRAMEFORGE_THUMB_CACHE_MAX_BYTES")
        && let Ok(parsed) = raw.to_string_lossy().parse::<u64>()
    {
        return (parsed, true);
    }
    (THUMB_CACHE_MAX_BYTES_DEFAULT, false)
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

fn cached_thumbnail_data_url(
    path: &Path,
    cache_dir: &Path,
    max_edge: u32,
) -> Option<(String, bool)> {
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
    {
        // Touch the entry so pruning evicts the least recently used thumbnails, not the oldest.
        if let Ok(file) = fs::File::options().write(true).open(&cache_file) {
            let _ = file.set_modified(SystemTime::now());
        }
        return Some((
            format!("data:image/jpeg;base64,{}", BASE64.encode(bytes)),
            false,
        ));
    }

    let img = read_rgb_image(path)?;
    let bytes = thumbnail_jpeg_bytes(&img, max_edge).ok()?;
    if fs::create_dir_all(&shard_dir).is_ok() {
        let seq = THUMB_CACHE_WRITES.fetch_add(1, Ordering::Relaxed);
        let tmp = shard_dir.join(format!("{key}.tmp.{}.{seq}", std::process::id()));
        if fs::write(&tmp, &bytes).is_ok() {
            if fs::rename(&tmp, &cache_file).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        }
    }
    Some((
        format!("data:image/jpeg;base64,{}", BASE64.encode(bytes)),
        true,
    ))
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
        return Err(EngineError::msg("Nguồn media không phải là tệp."));
    }
    let size_bytes = fs::metadata(&path)?.len();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    if is_image_ext(&path) {
        let img = read_rgb_image(&path).ok_or_else(|| {
            EngineError::msg("Không đọc được ảnh hoặc định dạng ảnh không hợp lệ.")
        })?;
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
            .unwrap_or_else(|| "không có phần mở rộng".to_string());
        return Err(EngineError::msg(format!(
            "Định dạng không được hỗ trợ: {ext}"
        )));
    }

    let mut reader = VideoReader::open(&path)?;
    // One decoded sample proves the stream is readable; its pixels are not needed.
    let Some((_, w, h, _)) = reader.read_next_sample()? else {
        return Err(EngineError::msg("Video không có frame đọc được."));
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
        return read_rgb_image(path).ok_or_else(|| EngineError::msg("Không đọc được ảnh nguồn."));
    }
    read_video_frame(path, frame_index)
}

/// Decodes a video or image frame straight to RGB bytes (no JPEG/base64 round-trip) for native UI preview.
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
    let cache_dir = thumb_cache_dir();
    let key = thumb_cache_key(path, meta.len(), mtime_ns);
    let shard_dir = cache_dir.join(&key[..2]);
    let cache_file = shard_dir.join(format!("{key}.jpg"));

    if let Ok(bytes) = fs::read(&cache_file)
        && !bytes.is_empty()
        && let Ok(dyn_img) = image::load_from_memory(&bytes)
    {
        if let Ok(file) = fs::File::options().write(true).open(&cache_file) {
            let _ = file.set_modified(SystemTime::now());
        }
        let rgb = dyn_img.to_rgb8();
        let (w, h) = rgb.dimensions();
        return Some((w, h, rgb.into_raw()));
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
    if let Ok(bytes) = encode_jpeg(&thumb, 82)
        && fs::create_dir_all(&shard_dir).is_ok()
    {
        let seq = THUMB_CACHE_WRITES.fetch_add(1, Ordering::Relaxed);
        let tmp = shard_dir.join(format!("{key}.tmp.{}.{seq}", std::process::id()));
        if fs::write(&tmp, &bytes).is_ok() && fs::rename(&tmp, &cache_file).is_err() {
            let _ = fs::remove_file(&tmp);
        }
        if seq.is_multiple_of(64) {
            let (max_bytes, _) = thumb_cache_max_bytes();
            prune_thumb_cache(&cache_dir, max_bytes);
        }
    }
    let (tw, th) = thumb.dimensions();
    Some((tw, th, thumb.into_raw()))
}

pub fn image_thumbnails(path_values: &Value) -> EngineResult<Value> {
    let Some(arr) = path_values.as_array() else {
        return Err(EngineError::msg(format!(
            "Mỗi lần chỉ tải từ 1 đến {MAX_THUMBNAIL_REQUEST} thumbnail."
        )));
    };
    if arr.is_empty() || arr.len() > MAX_THUMBNAIL_REQUEST {
        return Err(EngineError::msg(format!(
            "Mỗi lần chỉ tải từ 1 đến {MAX_THUMBNAIL_REQUEST} thumbnail."
        )));
    }
    let mut keys = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str().filter(|s| !s.is_empty()) else {
            return Err(EngineError::msg("Đường dẫn thumbnail không hợp lệ."));
        };
        keys.push(s.to_string());
    }
    let cache_dir = thumb_cache_dir();
    let pairs: Vec<(String, Value, bool)> = keys
        .into_par_iter()
        .map(|s| {
            let path = crate::util::expand_user(&s);
            let (thumb, wrote) = if is_image_ext(&path) {
                match cached_thumbnail_data_url(&path, &cache_dir, 180) {
                    Some((url, wrote)) => (Some(url), wrote),
                    None => (None, false),
                }
            } else {
                (None, false)
            };
            (s, thumb.map(Value::String).unwrap_or(Value::Null), wrote)
        })
        .collect();
    let mut thumbnails = Map::with_capacity(pairs.len());
    let mut new_writes = 0usize;
    for (k, v, wrote) in pairs {
        if wrote {
            new_writes += 1;
        }
        thumbnails.insert(k, v);
    }
    if new_writes > 0 {
        let (max_bytes, custom_cap) = thumb_cache_max_bytes();
        let total = THUMB_CACHE_WRITES.load(Ordering::Relaxed);
        if custom_cap || (total % 256) < new_writes {
            prune_thumb_cache(&cache_dir, max_bytes);
        }
    }
    Ok(json!({ "thumbnails": Value::Object(thumbnails) }))
}

pub fn preview_frame(
    path_value: &str,
    frame_index: i64,
    max_edge: u32,
    lossless: bool,
) -> EngineResult<Value> {
    let source_path = resolve_existing(path_value)?;
    let is_image = is_image_ext(&source_path);
    let fi = frame_index.max(0) as u64;

    if is_image {
        // Read file once: compute fingerprint and serve original PNG/JPEG bytes directly without
        // decoding and re-encoding when the format and dimensions already satisfy the request.
        let raw_bytes = fs::read(&source_path)?;
        if raw_bytes.is_empty() {
            return Err(EngineError::msg("Không đọc được ảnh nguồn."));
        }
        let image_fingerprint = sha256_bytes(&raw_bytes);
        let (width, height) = image::ImageReader::new(Cursor::new(&raw_bytes))
            .with_guessed_format()
            .map_err(|_| EngineError::msg("Không đọc được ảnh nguồn."))?
            .into_dimensions()
            .map_err(|_| EngineError::msg("Không đọc được ảnh nguồn."))?;
        if width == 0 || height == 0 {
            return Err(EngineError::msg("Không đọc được ảnh nguồn."));
        }

        let is_png = raw_bytes.len() >= 8 && &raw_bytes[..8] == b"\x89PNG\r\n\x1a\n";
        let is_jpeg = raw_bytes.len() >= 2 && raw_bytes[0] == 0xFF && raw_bytes[1] == 0xD8;

        let (encoded, mime) = if lossless && is_png {
            (raw_bytes, "image/png")
        } else if !lossless && is_jpeg && width.max(height) <= max_edge {
            (raw_bytes, "image/jpeg")
        } else {
            let mut frame = if let Some(rgb) = decode_png_fast_rgb(&raw_bytes) {
                rgb
            } else {
                image::load_from_memory(&raw_bytes)
                    .map_err(|_| EngineError::msg("Không đọc được ảnh nguồn."))?
                    .to_rgb8()
            };
            if lossless {
                (encode_png(&frame, true)?, "image/png")
            } else {
                let scale = (max_edge as f64 / width.max(height) as f64).min(1.0);
                if scale < 1.0 {
                    let nw = ((width as f64 * scale).round() as u32).max(1);
                    let nh = ((height as f64 * scale).round() as u32).max(1);
                    frame = imageops::resize(&frame, nw, nh, imageops::FilterType::Triangle);
                }
                (encode_jpeg(&frame, 82)?, "image/jpeg")
            }
        };

        let data_url = format!("data:{mime};base64,{}", BASE64.encode(encoded));
        return Ok(json!({
            "data_url": data_url,
            "width": width,
            "height": height,
            "source_width": width,
            "source_height": height,
            "frame_index": fi,
            "image_fingerprint": image_fingerprint,
        }));
    }

    let mut frame = read_video_frame(&source_path, fi)?;
    let (source_width, source_height) = frame.dimensions();
    let (width, height) = frame.dimensions();

    let (encoded, mime) = if lossless {
        (encode_png(&frame, true)?, "image/png")
    } else {
        let scale = (max_edge as f64 / width.max(height) as f64).min(1.0);
        if scale < 1.0 {
            let nw = ((width as f64 * scale).round() as u32).max(1);
            let nh = ((height as f64 * scale).round() as u32).max(1);
            frame = imageops::resize(&frame, nw, nh, imageops::FilterType::Triangle);
        }
        (encode_jpeg(&frame, 82)?, "image/jpeg")
    };

    let data_url = format!("data:{mime};base64,{}", BASE64.encode(encoded));
    Ok(json!({
        "data_url": data_url,
        "width": width,
        "height": height,
        "source_width": source_width,
        "source_height": source_height,
        "frame_index": fi,
    }))
}

fn center_crop(frame: &RgbImage, width: u32, height: u32) -> EngineResult<(RgbImage, Value)> {
    let (sw, sh) = frame.dimensions();
    if width == 0 || height == 0 {
        return Err(EngineError::msg(
            "Chiều rộng và chiều cao crop phải lớn hơn 0 px.",
        ));
    }
    if width > sw || height > sh {
        return Err(EngineError::msg(format!(
            "Crop {width}×{height} vượt quá khung nguồn {sw}×{sh}; giảm kích thước crop hoặc chọn nguồn phù hợp."
        )));
    }
    let x0 = (sw - width) / 2;
    let y0 = (sh - height) / 2;
    let cropped = imageops::crop_imm(frame, x0, y0, width, height).to_image();
    Ok((
        cropped,
        json!({ "x": x0, "y": y0, "width": width, "height": height }),
    ))
}

pub fn preview_center_crop(
    path_value: &str,
    frame_index: i64,
    width: i64,
    height: i64,
    max_edge: u32,
) -> EngineResult<Value> {
    if !(1..=UHD_WIDTH as i64).contains(&width) || !(1..=UHD_HEIGHT as i64).contains(&height) {
        return Err(EngineError::msg(
            "Kích thước crop tối đa là 3840 × 2160 px (4K UHD).",
        ));
    }
    let w = width as u32;
    let h = height as u32;
    let source_path = resolve_existing(path_value)?;
    let fi = frame_index.max(0) as u64;
    let frame = read_frame(&source_path, fi)?;
    let (sw, sh) = frame.dimensions();
    let (mut cropped, crop_rect) = center_crop(&frame, w, h)?;
    let scale = (max_edge as f64 / w.max(h) as f64).min(1.0);
    if scale < 1.0 {
        let nw = ((w as f64 * scale).round() as u32).max(1);
        let nh = ((h as f64 * scale).round() as u32).max(1);
        cropped = imageops::resize(&cropped, nw, nh, imageops::FilterType::Triangle);
    }
    let encoded = encode_jpeg(&cropped, 82)?;
    Ok(json!({
        "data_url": format!("data:image/jpeg;base64,{}", BASE64.encode(encoded)),
        "width": w,
        "height": h,
        "frame_index": fi,
        "source_width": sw,
        "source_height": sh,
        "frame_width": sw,
        "frame_height": sh,
        "crop_rect": crop_rect,
    }))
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
        return Err(EngineError::msg("Màu viền phải có định dạng #RRGGBB."));
    }
    let r = u8::from_str_radix(&val[1..3], 16)
        .map_err(|_| EngineError::msg("Màu viền phải có định dạng #RRGGBB."))?;
    let g = u8::from_str_radix(&val[3..5], 16)
        .map_err(|_| EngineError::msg("Màu viền phải có định dạng #RRGGBB."))?;
    let b = u8::from_str_radix(&val[5..7], 16)
        .map_err(|_| EngineError::msg("Màu viền phải có định dạng #RRGGBB."))?;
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

fn crop_frames(
    frame: &RgbImage,
    options: &Map<String, Value>,
) -> EngineResult<Vec<(RgbImage, String, Value, RgbImage)>> {
    let width = options
        .get("output_width")
        .and_then(Value::as_u64)
        .unwrap_or(416) as u32;
    let height = options
        .get("output_height")
        .and_then(Value::as_u64)
        .unwrap_or(416) as u32;
    let mode = options
        .get("crop_mode")
        .and_then(Value::as_str)
        .unwrap_or("letterbox");
    let padding = padding_rgb(options)?;
    let (sw, sh) = frame.dimensions();
    let full_frame = json!({ "x": 0, "y": 0, "width": sw, "height": sh });

    match mode {
        "center" => {
            let (crop, rect) = center_crop(frame, width, height)?;
            Ok(vec![(crop.clone(), "center".to_string(), rect, crop)])
        }
        "letterbox" => {
            let lb = letterbox(frame, width, height, padding, true);
            Ok(vec![(lb, "full".to_string(), full_frame, frame.clone())])
        }
        "grid" => {
            let overlap_x = options
                .get("overlap_x")
                .and_then(Value::as_f64)
                .unwrap_or(0.2);
            let overlap_y = options
                .get("overlap_y")
                .and_then(Value::as_f64)
                .unwrap_or(0.2);
            if !(0.0..1.0).contains(&overlap_x) || !(0.0..1.0).contains(&overlap_y) {
                return Err(EngineError::msg(
                    "Overlap phải nằm trong khoảng từ 0 đến dưới 1.",
                ));
            }
            let xs = axis_starts(sw, width, overlap_x);
            let ys = axis_starts(sh, height, overlap_y);
            let mut out = Vec::with_capacity(xs.len() * ys.len());
            for (row, &top) in ys.iter().enumerate() {
                for (col, &left) in xs.iter().enumerate() {
                    let right = sw.min(left + width);
                    let bottom = sh.min(top + height);
                    let cw = right - left;
                    let ch = bottom - top;
                    let rect = json!({ "x": left, "y": top, "width": cw, "height": ch });
                    let src_crop = imageops::crop_imm(frame, left, top, cw, ch).to_image();
                    let lb = letterbox(&src_crop, width, height, padding, false);
                    out.push((
                        lb,
                        format!("r{:02}_c{:02}", row + 1, col + 1),
                        rect,
                        src_crop,
                    ));
                }
            }
            Ok(out)
        }
        "object_centered" => Err(EngineError::msg(
            "Crop quanh object cần model ONNX đã nạp; thao tác chưa khả dụng trong phiên này.",
        )),
        "manual" => Err(EngineError::msg(
            "Crop thủ công cần vùng crop đã được người dùng chọn trên preview.",
        )),
        _ => Err(EngineError::msg("Chế độ crop không hợp lệ.")),
    }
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

struct FrameInfo {
    source: PathBuf,
    source_id: String,
    frame_index: u64,
    timestamp: f64,
    suffix: String,
    crop_rect: Value,
}

struct CropGroup {
    anchor: Vec<f32>,
    best_crop: RgbImage,
    best_sharpness: f64,
    frame_info: FrameInfo,
}

pub fn extract_frames(
    source_paths: &[String],
    output_dir: &str,
    options: &Map<String, Value>,
    mut progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    let output = resolve_path(output_dir)?;
    fs::create_dir_all(&output)?;

    let width = options
        .get("output_width")
        .and_then(Value::as_i64)
        .unwrap_or(416);
    let height = options
        .get("output_height")
        .and_then(Value::as_i64)
        .unwrap_or(416);
    let mode = options
        .get("crop_mode")
        .and_then(Value::as_str)
        .unwrap_or("letterbox");
    if !matches!(mode, "center" | "letterbox" | "grid") {
        return Err(EngineError::msg("Chế độ crop chưa khả dụng."));
    }
    let min_size = if mode == "center" { 1 } else { 16 };
    if !(min_size..=UHD_WIDTH as i64).contains(&width)
        || !(min_size..=UHD_HEIGHT as i64).contains(&height)
    {
        return Err(EngineError::msg(
            "Kích thước ảnh đầu ra tối đa là 3840 × 2160 px (4K UHD).",
        ));
    }
    let image_format = options
        .get("image_format")
        .and_then(Value::as_str)
        .unwrap_or("png");
    if image_format != "jpg" && image_format != "png" {
        return Err(EngineError::msg(
            "Định dạng đầu ra chỉ hỗ trợ JPG hoặc PNG.",
        ));
    }
    let quality = options
        .get("jpeg_quality")
        .and_then(Value::as_i64)
        .unwrap_or(92);
    if !(1..=100).contains(&quality) {
        return Err(EngineError::msg(
            "JPEG quality phải nằm trong khoảng 1–100.",
        ));
    }
    let file_behavior = options
        .get("existing_file_behavior")
        .and_then(Value::as_str)
        .unwrap_or("skip");
    if !matches!(file_behavior, "skip" | "overwrite" | "rename") {
        return Err(EngineError::msg("Chính sách xử lý tệp trùng không hợp lệ."));
    }

    let dup_threshold = similarity_threshold(options.get("similarity_threshold"))?;
    let filter_duplicates = options
        .get("filter_duplicates")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let filter_blurry = options
        .get("filter_blurry")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let blur_threshold = options
        .get("blur_threshold")
        .and_then(Value::as_f64)
        .unwrap_or(60.0);
    let max_frames = options
        .get("max_frames")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0) as usize;

    let mut candidate_frames = 0usize;
    let mut accepted_frames = 0usize;
    let mut candidate_crops = 0usize;
    let mut accepted_crops = 0usize;
    let mut duplicate_crops = 0usize;
    let mut blurry_crops = 0usize;
    let mut exported_images = 0usize;
    let mut skipped_files = 0usize;
    let mut failed_sources = 0usize;

    let mut exported: Vec<Value> = Vec::new();
    let mut written_images: Vec<Value> = Vec::new();
    let mut errors: Vec<Value> = Vec::new();
    let mut groups: HashMap<String, CropGroup> = HashMap::new();
    let started = Instant::now();
    let (selected_paths, _) = candidate_paths(source_paths);
    let total_sources = selected_paths.len();
    let extraction_settings = Value::Object(options.clone());

    let ext = if image_format == "png" { "png" } else { "jpg" };
    // Crops waiting to be encoded and written; PNG encoding runs on all cores instead of between frames.
    let mut pending_writes: Vec<(RgbImage, PathBuf)> = Vec::new();
    const WRITE_BATCH: usize = 32;

    macro_rules! flush_writes {
        () => {{
            if !pending_writes.is_empty() {
                let batch = std::mem::take(&mut pending_writes);
                let failures: Vec<(String, EngineError)> = batch
                    .par_iter()
                    .filter_map(|(crop, target)| {
                        write_image_atomic(crop, target, image_format, quality as u8)
                            .err()
                            .map(|error| (target.to_string_lossy().into_owned(), error))
                    })
                    .collect();
                if !failures.is_empty() {
                    let failed: std::collections::HashSet<&str> =
                        failures.iter().map(|(path, _)| path.as_str()).collect();
                    let listed = |item: &Value| {
                        item.get("path")
                            .and_then(Value::as_str)
                            .is_some_and(|path| failed.contains(path))
                    };
                    written_images.retain(|item| !listed(item));
                    exported.retain(|item| !listed(item));
                    exported_images -= failures.len();
                    return Err(failures.into_iter().next().map(|(_, error)| error).unwrap());
                }
            }
        }};
    }

    macro_rules! write_crop {
        ($crop:expr, $sharpness:expr, $info:expr) => {{
            let crop: &RgbImage = $crop;
            let sharpness: f64 = $sharpness;
            let info: &FrameInfo = $info;
            let stem = info
                .source
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "frame".to_string());
            let base = format!("{stem}_frame_{:06}_{}", info.frame_index, info.suffix);
            let mut target = output.join(format!("{base}.{ext}"));
            if target.exists() && file_behavior == "skip" {
                skipped_files += 1;
            } else {
                if target.exists() && file_behavior == "rename" {
                    let mut version = 1u64;
                    while target.exists() {
                        target = output.join(format!("{base}_{version}.{ext}"));
                        version += 1;
                    }
                }
                let overwritten = target.exists();
                pending_writes.push((crop.clone(), target.clone()));
                exported_images += 1;
                let metadata = json!({
                    "path": target.to_string_lossy(),
                    "source_path": info.source.to_string_lossy(),
                    "source_id": info.source_id,
                    "frame_index": info.frame_index,
                    "timestamp_seconds": info.timestamp,
                    "crop_rect": info.crop_rect,
                    "width": crop.width(),
                    "height": crop.height(),
                    "sharpness_score": sharpness,
                    "overwritten": overwritten,
                });
                written_images.push(metadata.clone());
                if exported.len() < MAX_GALLERY_FILES {
                    let mut item = metadata.as_object().unwrap().clone();
                    item.insert(
                        "name".into(),
                        json!(target.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()),
                    );
                    item.insert("extraction_settings".into(), extraction_settings.clone());
                    item.insert(
                        "thumbnail_data_url".into(),
                        json!(thumbnail_data_url(crop, 180)?),
                    );
                    exported.push(Value::Object(item));
                }
                if pending_writes.len() >= WRITE_BATCH {
                    flush_writes!();
                }
            }
        }};
    }

    macro_rules! emit_progress {
        ($src_idx:expr, $src:expr, $fi:expr, $fs:expr, $fe:expr) => {
            if let Some(cb) = progress.as_mut() {
                let elapsed = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
                cb(json!({
                    "source_index": $src_idx + 1,
                    "source_total": total_sources,
                    "source_name": $src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                    "frame_index": $fi,
                    "frame_start": $fs,
                    "frame_end": $fe,
                    "elapsed_seconds": elapsed,
                    "candidate_frames": candidate_frames,
                    "accepted_frames": accepted_frames,
                    "candidate_crops": candidate_crops,
                    "accepted_crops": accepted_crops,
                    "duplicate_crops": duplicate_crops,
                    "blurry_crops": blurry_crops,
                    "exported_images": exported_images,
                    "skipped_files": skipped_files,
                    "failed_sources": failed_sources,
                }));
            }
        };
    }

    macro_rules! flush_groups {
        () => {
            for (_, grp) in groups.drain() {
                write_crop!(&grp.best_crop, grp.best_sharpness, &grp.frame_info);
            }
        };
    }

    macro_rules! process_one_frame {
        ($src_idx:expr, $src:expr, $sid:expr, $fi:expr, $ts:expr, $frame:expr, $fs:expr, $fe:expr) => {{
            candidate_frames += 1;
            let mut accepted_frame = false;
            for (crop, suffix, crop_rect, filter_crop) in crop_frames(&$frame, options)? {
                candidate_crops += 1;
                let sharpness = gray_sharpness(&rgb_to_gray(&filter_crop));
                if filter_blurry && sharpness < blur_threshold {
                    blurry_crops += 1;
                    continue;
                }
                let accepted_before = accepted_frame;
                let finfo = FrameInfo {
                    source: $src.clone(),
                    source_id: $sid.clone(),
                    frame_index: $fi,
                    timestamp: $ts,
                    suffix: suffix.clone(),
                    crop_rect,
                };
                accepted_crops += 1;
                accepted_frame = true;
                if !filter_duplicates {
                    write_crop!(&crop, sharpness, &finfo);
                    continue;
                }
                let current_sig = rgb_signature(&filter_crop);
                if let Some(grp) = groups.get_mut(&suffix) {
                    if difference_percent(&grp.anchor, &current_sig) < dup_threshold {
                        duplicate_crops += 1;
                        accepted_crops -= 1;
                        accepted_frame = accepted_before;
                        if sharpness > grp.best_sharpness {
                            grp.best_crop = crop;
                            grp.best_sharpness = sharpness;
                            grp.frame_info = finfo;
                        }
                        continue;
                    }
                    let old = groups.remove(&suffix).unwrap();
                    write_crop!(&old.best_crop, old.best_sharpness, &old.frame_info);
                }
                groups.insert(
                    suffix,
                    CropGroup {
                        anchor: current_sig,
                        best_crop: crop,
                        best_sharpness: sharpness,
                        frame_info: finfo,
                    },
                );
            }
            if accepted_frame {
                accepted_frames += 1;
            }
            if candidate_frames % 20 == 0 {
                emit_progress!($src_idx, $src, $fi as i64, $fs, $fe);
            }
        }};
    }

    for (source_index, source) in selected_paths.iter().enumerate() {
        if max_frames > 0 && candidate_frames >= max_frames {
            break;
        }
        let mut frame_start = 0u64;
        let mut frame_end: Option<u64> = None;

        let step_res: EngineResult<()> = (|| {
            let info = probe_media(&source.to_string_lossy())?;
            let sid = source_identity(source)?;
            if info.get("kind").and_then(Value::as_str) == Some("image") {
                frame_start = 0;
                frame_end = Some(1);
                let frame = read_rgb_image(source)
                    .ok_or_else(|| EngineError::msg("Không đọc được ảnh nguồn."))?;
                process_one_frame!(
                    source_index,
                    source,
                    sid,
                    0u64,
                    0.0f64,
                    frame,
                    frame_start,
                    frame_end
                );
            } else {
                flush_groups!();
                let fps = info.get("fps").and_then(Value::as_f64);
                let frame_count = info.get("frame_count").and_then(Value::as_u64);
                let unit = options
                    .get("interval_unit")
                    .and_then(Value::as_str)
                    .unwrap_or("frames");
                let interval = options
                    .get("interval")
                    .and_then(Value::as_f64)
                    .unwrap_or(10.0);
                if interval <= 0.0 || !interval.is_finite() {
                    return Err(EngineError::msg("Khoảng lấy mẫu phải lớn hơn 0."));
                }
                let start_seconds = options
                    .get("start_seconds")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
                    .max(0.0);
                let end_seconds = options.get("end_seconds").and_then(Value::as_f64);

                if let Some(f) = fps {
                    frame_start = (start_seconds * f).round().max(0.0) as u64;
                    if let Some(es) = end_seconds {
                        let req_end = ((es * f).round().max(0.0) as u64).max(frame_start + 1);
                        frame_end = Some(frame_count.map(|fc| fc.min(req_end)).unwrap_or(req_end));
                    } else if let Some(fc) = frame_count {
                        if fc > frame_start {
                            frame_end = Some(fc);
                        }
                    }
                }
                emit_progress!(
                    source_index,
                    source,
                    frame_start as i64,
                    frame_start,
                    frame_end
                );

                let mut reader = VideoReader::open(source)?;
                // Jump to the key frame before the start instead of decoding everything before it
                // (a 3 s span 150 s into a 4K video took 69 s instead of 2.4 s).
                if fps.is_some() && start_seconds > 0.0 {
                    reader.seek_before(start_seconds)?;
                }
                let mut next_ts = start_seconds;
                let mut fidx = 0u64;
                let mut last_index: Option<u64> = None;
                let mut sampled = 0usize;
                let mut last_ts = -1.0f64;
                let remaining = if max_frames > 0 {
                    max_frames.saturating_sub(candidate_frames)
                } else {
                    usize::MAX
                };

                while let Some((reported, fw, fh, sample)) = reader.read_next_sample()? {
                    require_uhd(fw, fh)?;
                    let fallback = fps.map(|f| fidx as f64 / f).unwrap_or(fidx as f64);
                    let ts = if reported.is_finite() && reported > last_ts {
                        reported
                    } else {
                        fallback
                    };
                    last_ts = ts;
                    // Frame numbers follow the timestamp so they stay right after seeking, and match
                    // the frame index the preview seeks to. Kept strictly increasing for file names.
                    let by_time = fps
                        .map(|f| (ts * f).round().max(0.0) as u64)
                        .unwrap_or(fidx);
                    let cur_idx = match last_index {
                        Some(previous) if by_time <= previous => previous + 1,
                        _ => by_time,
                    };
                    last_index = Some(cur_idx);
                    fidx += 1;

                    if ts < start_seconds {
                        continue;
                    }
                    if let Some(es) = end_seconds {
                        if ts > es {
                            break;
                        }
                    }
                    let selected = match unit {
                        "frames" => {
                            let step = (interval as u64).max(1);
                            cur_idx % step == 0
                        }
                        "seconds" => {
                            if ts + 1e-6 >= next_ts {
                                next_ts = ts + interval;
                                true
                            } else {
                                false
                            }
                        }
                        _ => return Err(EngineError::msg("Đơn vị lấy mẫu không hợp lệ.")),
                    };
                    if selected {
                        if mode == "center" {
                            let cw = width as u32;
                            let ch = height as u32;
                            if cw > fw || ch > fh {
                                return Err(EngineError::msg(format!(
                                    "Crop {cw}×{ch} vượt quá khung nguồn {fw}×{fh}; giảm kích thước crop hoặc chọn nguồn phù hợp."
                                )));
                            }
                            let x0 = (fw - cw) / 2;
                            let y0 = (fh - ch) / 2;
                            let crop = reader.decode_sample_roi(&sample, Some((x0, y0, cw, ch)))?;
                            let crop_rect = json!({ "x": x0, "y": y0, "width": cw, "height": ch });
                            candidate_frames += 1;
                            candidate_crops += 1;
                            let mut accepted_frame = false;
                            let sharpness = gray_sharpness(&rgb_to_gray(&crop));
                            if filter_blurry && sharpness < blur_threshold {
                                blurry_crops += 1;
                            } else {
                                let finfo = FrameInfo {
                                    source: source.clone(),
                                    source_id: sid.clone(),
                                    frame_index: cur_idx,
                                    timestamp: ts,
                                    suffix: "center".to_string(),
                                    crop_rect,
                                };
                                accepted_crops += 1;
                                accepted_frame = true;
                                if !filter_duplicates {
                                    write_crop!(&crop, sharpness, &finfo);
                                } else {
                                    let current_sig = rgb_signature(&crop);
                                    let suffix = "center".to_string();
                                    if let Some(grp) = groups.get_mut(&suffix) {
                                        if difference_percent(&grp.anchor, &current_sig)
                                            < dup_threshold
                                        {
                                            duplicate_crops += 1;
                                            accepted_crops -= 1;
                                            accepted_frame = false;
                                            if sharpness > grp.best_sharpness {
                                                grp.best_crop = crop;
                                                grp.best_sharpness = sharpness;
                                                grp.frame_info = finfo;
                                            }
                                        } else {
                                            let old = groups.remove(&suffix).unwrap();
                                            write_crop!(
                                                &old.best_crop,
                                                old.best_sharpness,
                                                &old.frame_info
                                            );
                                            groups.insert(
                                                suffix,
                                                CropGroup {
                                                    anchor: current_sig,
                                                    best_crop: crop,
                                                    best_sharpness: sharpness,
                                                    frame_info: finfo,
                                                },
                                            );
                                        }
                                    } else {
                                        groups.insert(
                                            suffix,
                                            CropGroup {
                                                anchor: current_sig,
                                                best_crop: crop,
                                                best_sharpness: sharpness,
                                                frame_info: finfo,
                                            },
                                        );
                                    }
                                }
                            }
                            if accepted_frame {
                                accepted_frames += 1;
                            }
                            if candidate_frames % 20 == 0 {
                                emit_progress!(
                                    source_index,
                                    source,
                                    cur_idx as i64,
                                    frame_start,
                                    frame_end
                                );
                            }
                        } else {
                            let frame = reader.decode_sample_roi(&sample, None)?;
                            process_one_frame!(
                                source_index,
                                source,
                                sid,
                                cur_idx,
                                ts,
                                frame,
                                frame_start,
                                frame_end
                            );
                        }
                        sampled += 1;
                        if sampled >= remaining {
                            break;
                        }
                    }
                }
                flush_groups!();
            }
            flush_writes!();
            Ok(())
        })();

        if let Err(err) = step_res {
            failed_sources += 1;
            errors.push(json!({
                "path": source.to_string_lossy(),
                "message": err.to_string(),
            }));
        }
        emit_progress!(source_index, source, -1i64, frame_start, frame_end);
    }

    if let Err(err) = (|| -> EngineResult<()> {
        flush_groups!();
        flush_writes!();
        Ok(())
    })() {
        failed_sources += 1;
        errors.push(json!({
            "path": output.to_string_lossy(),
            "message": err.to_string(),
        }));
    }

    let elapsed = (started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    Ok(json!({
        "candidate_frames": candidate_frames,
        "accepted_frames": accepted_frames,
        "candidate_crops": candidate_crops,
        "accepted_crops": accepted_crops,
        "duplicate_crops": duplicate_crops,
        "blurry_crops": blurry_crops,
        "exported_images": exported_images,
        "skipped_files": skipped_files,
        "failed_sources": failed_sources,
        "elapsed_seconds": elapsed,
        "files": exported,
        "file_list_truncated": exported_images > exported.len(),
        "images": written_images,
        "extraction_settings": extraction_settings,
        "errors": errors,
    }))
}

#[allow(dead_code)]
fn _unused_cursor(_: Cursor<Vec<u8>>) {}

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

        // First call -> cache miss (wrote=true)
        let (url1, wrote1) = cached_thumbnail_data_url(&img1, &cache_dir, 180).unwrap();
        assert!(wrote1);
        assert!(url1.starts_with("data:image/jpeg;base64,"));

        // Second call -> cache hit (wrote=false) with identical bytes
        let (url2, wrote2) = cached_thumbnail_data_url(&img1, &cache_dir, 180).unwrap();
        assert!(!wrote2);
        assert_eq!(url1, url2);

        // Overwrite img1 with different content -> cache miss (wrote=true) & different thumbnail
        b.save(&img1).unwrap();
        let (url3, wrote3) = cached_thumbnail_data_url(&img1, &cache_dir, 180).unwrap();
        assert!(wrote3);
        assert_ne!(url1, url3);

        // Populate second image and prune with a tiny byte limit (1 byte)
        let (_, wrote_b) = cached_thumbnail_data_url(&img2, &cache_dir, 180).unwrap();
        assert!(wrote_b);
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
}
