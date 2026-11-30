use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;

use crossbeam_channel::{Receiver, Sender, unbounded};
use egui::{ColorImage, Context, TextureFilter, TextureHandle, TextureOptions, TextureWrapMode};

const MAX_FULL_TEXTURES: usize = 3;
const MAX_THUMB_TEXTURES: usize = 600;
const MAX_THUMB_IN_FLIGHT: usize = 64;
const THUMB_WORKERS: usize = 2;
const IMAGE_WORKERS: usize = 3;
/// At least one image worker stays free for the image being opened.
const MAX_PREFETCH_DECODES: usize = IMAGE_WORKERS - 1;
const THUMB_MAX_EDGE: u32 = 180;
const PREVIEW_MAX_EDGE: u32 = 1600;

pub struct LoadedImageTexture {
    pub texture: TextureHandle,
    pub width: u32,
    pub height: u32,
    pub fingerprint: String,
    last_used: u64,
}

struct DecodedImage {
    pixels: ColorImage,
    fingerprint: String,
}

struct DecodedPayload {
    path: String,
    generation: u64,
    result: Result<DecodedImage, String>,
}

/// What the UI wants decoded right now, most urgent first. Replacing the list drops requests the
/// user has already moved past.
#[derive(Default)]
struct WantedImages {
    generation: u64,
    paths: Vec<String>,
    running: HashSet<String>,
    closed: bool,
}

impl WantedImages {
    /// The first wanted image that is not being decoded; neighbours leave one worker free.
    fn next_job(&self) -> Option<String> {
        let allowed = if self.running.len() < MAX_PREFETCH_DECODES {
            self.paths.len()
        } else {
            1
        };
        self.paths
            .iter()
            .take(allowed)
            .find(|path| !self.running.contains(*path))
            .cloned()
    }
}

#[derive(Default)]
struct DecodeQueue {
    wanted: Mutex<WantedImages>,
    changed: Condvar,
}

impl DecodeQueue {
    fn lock(&self) -> MutexGuard<'_, WantedImages> {
        self.wanted.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub enum TextureLookup<'a> {
    Ready(&'a LoadedImageTexture),
    Loading,
    Error(&'a str),
}

pub struct ImageTextureCache {
    queue: Arc<DecodeQueue>,
    done_rx: Receiver<DecodedPayload>,
    entries: HashMap<String, LoadedImageTexture>,
    errors: HashMap<String, String>,
    wanted: Vec<String>,
    clock: u64,
    generation: u64,
}

impl ImageTextureCache {
    pub fn new(repaint: Arc<dyn Fn() + Send + Sync>) -> Self {
        let queue = Arc::new(DecodeQueue::default());
        let (done_tx, done_rx) = unbounded::<DecodedPayload>();
        for idx in 0..IMAGE_WORKERS {
            let queue = Arc::clone(&queue);
            let tx = done_tx.clone();
            let rp = Arc::clone(&repaint);
            let _ = thread::Builder::new()
                .name(format!("ff-img-decode-{idx}"))
                .spawn(move || decode_worker_loop(&queue, &tx, &rp));
        }
        Self {
            queue,
            done_rx,
            entries: HashMap::new(),
            errors: HashMap::new(),
            wanted: Vec::new(),
            clock: 0,
            generation: 0,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.errors.clear();
        self.restart_queue();
    }

    pub fn invalidate(&mut self, path: &str) {
        self.entries.remove(path);
        self.errors.remove(path);
        self.restart_queue();
    }

    /// Results of decodes that started earlier are ignored; the next frame asks again.
    fn restart_queue(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.wanted.clear();
        let mut wanted = self.queue.lock();
        wanted.generation = self.generation;
        wanted.paths.clear();
        wanted.running.clear();
    }

    pub fn poll(&mut self, ctx: &Context, active_path: Option<&str>) {
        // Match X-AnyLabeling's QPainter::SmoothPixmapTransform: smooth bilinear filtering at all zoom levels.
        let options = TextureOptions {
            magnification: TextureFilter::Linear,
            minification: TextureFilter::Linear,
            wrap_mode: TextureWrapMode::ClampToEdge,
            mipmap_mode: None,
        };
        while let Ok(payload) = self.done_rx.try_recv() {
            if payload.generation != self.generation {
                continue;
            }
            match payload.result {
                Ok(decoded) => {
                    self.errors.remove(&payload.path);
                    let [width, height] = decoded.pixels.size;
                    let tex_name = format!("ff-label:{}", payload.path);
                    let texture = ctx.load_texture(tex_name, decoded.pixels, options);
                    self.clock = self.clock.wrapping_add(1);
                    self.entries.insert(
                        payload.path.clone(),
                        LoadedImageTexture {
                            texture,
                            width: width as u32,
                            height: height as u32,
                            fingerprint: decoded.fingerprint,
                            last_used: self.clock,
                        },
                    );
                    self.evict_if_needed(active_path);
                }
                Err(err) => {
                    self.errors.insert(payload.path.clone(), err);
                }
            }
            // Only now may the path be decoded again (after eviction), never twice for one request.
            self.wanted.retain(|path| *path != payload.path);
            let mut wanted = self.queue.lock();
            wanted.paths.retain(|path| *path != payload.path);
            wanted.running.remove(&payload.path);
            drop(wanted);
            self.queue.changed.notify_all();
        }
    }

    /// `path` is the image on screen and is always decoded before `prefetch_neighbors`.
    pub fn get_or_request(&mut self, path: &str, prefetch_neighbors: &[&str]) -> TextureLookup<'_> {
        let missing: Vec<&str> = std::iter::once(path)
            .chain(prefetch_neighbors.iter().copied())
            .filter(|p| !self.entries.contains_key(*p) && !self.errors.contains_key(*p))
            .collect();
        if !self
            .wanted
            .iter()
            .map(String::as_str)
            .eq(missing.iter().copied())
        {
            self.wanted = missing.iter().map(|p| (*p).to_owned()).collect();
            self.queue.lock().paths.clone_from(&self.wanted);
            self.queue.changed.notify_all();
        }

        if let Some(entry) = self.entries.get_mut(path) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            return TextureLookup::Ready(entry);
        }
        match self.errors.get(path) {
            Some(err) => TextureLookup::Error(err),
            None => TextureLookup::Loading,
        }
    }

    pub fn cached_fingerprint(&self, path: &str) -> Option<&str> {
        self.entries.get(path).map(|e| e.fingerprint.as_str())
    }

    fn evict_if_needed(&mut self, keep_path: Option<&str>) {
        while self.entries.len() > MAX_FULL_TEXTURES {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| keep_path != Some(k.as_str()))
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone());
            match victim {
                Some(k) => {
                    self.entries.remove(&k);
                }
                None => break,
            }
        }
    }
}

impl Drop for ImageTextureCache {
    fn drop(&mut self) {
        self.queue.lock().closed = true;
        self.queue.changed.notify_all();
    }
}

fn decode_worker_loop(
    queue: &DecodeQueue,
    done_tx: &Sender<DecodedPayload>,
    repaint: &Arc<dyn Fn() + Send + Sync>,
) {
    loop {
        let (path, generation) = {
            let mut wanted = queue.lock();
            loop {
                if wanted.closed {
                    return;
                }
                if let Some(path) = wanted.next_job() {
                    wanted.running.insert(path.clone());
                    break (path, wanted.generation);
                }
                wanted = queue
                    .changed
                    .wait(wanted)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        // The RGB to RGBA copy of a 4K image takes over 10 ms, so it stays off the UI thread.
        let result = frameforge_engine::media::decode_rgb_with_fingerprint(&PathBuf::from(&path))
            .map(|(width, height, rgb, fingerprint)| DecodedImage {
                pixels: ColorImage::from_rgb([width as usize, height as usize], &rgb),
                fingerprint,
            })
            .map_err(|e| e.to_string());
        if done_tx
            .send(DecodedPayload {
                path,
                generation,
                result,
            })
            .is_err()
        {
            return;
        }
        repaint();
    }
}

// ---------------------------------------------------------------------------
// Video / Image Preview Texture Loader (Extract Tab)
// ---------------------------------------------------------------------------

pub struct LoadedPreviewFrame {
    pub source_width: u32,
    pub source_height: u32,
    pub texture: TextureHandle,
}

struct PreviewJob {
    seq: u64,
    path: String,
    frame_index: u64,
}

struct PreviewDone {
    seq: u64,
    result: Result<(u32, u32, ColorImage), String>,
}

pub struct PreviewTextureLoader {
    req_tx: Sender<PreviewJob>,
    done_rx: Receiver<PreviewDone>,
    next_seq: u64,
    in_flight_seq: u64,
    pub current: Option<LoadedPreviewFrame>,
    pub loading: bool,
    pub error: Option<String>,
}

impl PreviewTextureLoader {
    pub fn new(repaint: Arc<dyn Fn() + Send + Sync>) -> Self {
        let (req_tx, req_rx) = unbounded::<PreviewJob>();
        let (done_tx, done_rx) = unbounded::<PreviewDone>();
        let _ = thread::Builder::new()
            .name("ff-preview-decode".to_owned())
            .spawn(move || preview_worker_loop(req_rx, done_tx, repaint));
        Self {
            req_tx,
            done_rx,
            next_seq: 1,
            in_flight_seq: 0,
            current: None,
            loading: false,
            error: None,
        }
    }

    pub fn clear(&mut self) {
        self.next_seq = self.next_seq.wrapping_add(1);
        self.in_flight_seq = self.next_seq;
        self.current = None;
        self.loading = false;
        self.error = None;
    }

    pub fn request(&mut self, path: &str, frame_index: u64) {
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        self.in_flight_seq = seq;
        self.loading = true;
        self.error = None;
        let _ = self.req_tx.send(PreviewJob {
            seq,
            path: path.to_owned(),
            frame_index,
        });
    }

    pub fn poll(&mut self, ctx: &Context) {
        let options = TextureOptions {
            magnification: TextureFilter::Linear,
            minification: TextureFilter::Linear,
            wrap_mode: TextureWrapMode::ClampToEdge,
            mipmap_mode: None,
        };
        while let Ok(done) = self.done_rx.try_recv() {
            if done.seq != self.in_flight_seq {
                continue;
            }
            self.loading = false;
            match done.result {
                Ok((src_w, src_h, pixels)) => {
                    self.error = None;
                    let texture = ctx.load_texture("ff-extract-preview", pixels, options);
                    self.current = Some(LoadedPreviewFrame {
                        source_width: src_w,
                        source_height: src_h,
                        texture,
                    });
                }
                Err(err) => {
                    self.current = None;
                    self.error = Some(err);
                }
            }
        }
    }
}

fn preview_worker_loop(
    req_rx: Receiver<PreviewJob>,
    done_tx: Sender<PreviewDone>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    while let Ok(mut job) = req_rx.recv() {
        // Drain queued seeks and decode only the latest requested frame for snappy scrubbing.
        while let Ok(newer) = req_rx.try_recv() {
            job = newer;
        }
        let result = frameforge_engine::media::decode_preview_frame_rgb(
            &PathBuf::from(&job.path),
            job.frame_index,
            PREVIEW_MAX_EDGE,
        )
        .map(|(src_w, src_h, width, height, rgb)| {
            let pixels = ColorImage::from_rgb([width as usize, height as usize], &rgb);
            (src_w, src_h, pixels)
        })
        .map_err(|e| e.to_string());
        let _ = done_tx.send(PreviewDone {
            seq: job.seq,
            result,
        });
        repaint();
    }
}

// ---------------------------------------------------------------------------
// Virtualized Gallery Thumbnail GPU LRU Cache (Extract Tab, max 600 textures)
// ---------------------------------------------------------------------------

struct ThumbEntry {
    texture: TextureHandle,
    last_used: u64,
}

struct ThumbJob {
    path: String,
    generation: u64,
}

struct ThumbDone {
    path: String,
    generation: u64,
    pixels: Option<ColorImage>,
}

pub struct ThumbnailTextureCache {
    req_tx: Sender<ThumbJob>,
    done_rx: Receiver<ThumbDone>,
    entries: HashMap<String, ThumbEntry>,
    failed: HashSet<String>,
    in_flight: HashSet<String>,
    clock: u64,
    generation: u64,
}

impl ThumbnailTextureCache {
    pub fn new(repaint: Arc<dyn Fn() + Send + Sync>) -> Self {
        let (req_tx, req_rx) = unbounded::<ThumbJob>();
        let (done_tx, done_rx) = unbounded::<ThumbDone>();
        for idx in 0..THUMB_WORKERS {
            let rx = req_rx.clone();
            let tx = done_tx.clone();
            let rp = Arc::clone(&repaint);
            let _ = thread::Builder::new()
                .name(format!("ff-thumb-decode-{idx}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let pixels = frameforge_engine::media::decode_thumbnail_rgb(
                            &PathBuf::from(&job.path),
                            THUMB_MAX_EDGE,
                        )
                        .map(|(width, height, rgb)| {
                            ColorImage::from_rgb([width as usize, height as usize], &rgb)
                        });
                        let _ = tx.send(ThumbDone {
                            path: job.path,
                            generation: job.generation,
                            pixels,
                        });
                        rp();
                    }
                });
        }
        Self {
            req_tx,
            done_rx,
            entries: HashMap::new(),
            failed: HashSet::new(),
            in_flight: HashSet::new(),
            clock: 0,
            generation: 1,
        }
    }

    pub fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.entries.clear();
        self.failed.clear();
        self.in_flight.clear();
    }

    pub fn invalidate(&mut self, path: &str) {
        self.entries.remove(path);
        self.failed.remove(path);
        self.in_flight.remove(path);
    }

    pub fn poll(&mut self, ctx: &Context) {
        let options = TextureOptions {
            magnification: TextureFilter::Linear,
            minification: TextureFilter::Linear,
            wrap_mode: TextureWrapMode::ClampToEdge,
            mipmap_mode: None,
        };
        while let Ok(done) = self.done_rx.try_recv() {
            if done.generation != self.generation {
                continue;
            }
            self.in_flight.remove(&done.path);
            match done.pixels {
                Some(pixels) => {
                    let texture =
                        ctx.load_texture(format!("ff-thumb:{}", done.path), pixels, options);
                    self.clock = self.clock.wrapping_add(1);
                    self.entries.insert(
                        done.path,
                        ThumbEntry {
                            texture,
                            last_used: self.clock,
                        },
                    );
                    self.evict_if_needed();
                }
                None => {
                    self.failed.insert(done.path);
                }
            }
        }
    }

    pub fn get_or_request(&mut self, path: &str) -> Option<&TextureHandle> {
        if let Some(entry) = self.entries.get_mut(path) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            return self.entries.get(path).map(|e| &e.texture);
        }
        if !self.failed.contains(path)
            && !self.in_flight.contains(path)
            && self.in_flight.len() < MAX_THUMB_IN_FLIGHT
        {
            self.in_flight.insert(path.to_owned());
            let _ = self.req_tx.send(ThumbJob {
                path: path.to_owned(),
                generation: self.generation,
            });
        }
        None
    }

    fn evict_if_needed(&mut self) {
        while self.entries.len() > MAX_THUMB_TEXTURES {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone());
            match victim {
                Some(k) => {
                    self.entries.remove(&k);
                }
                None => break,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn wanted(paths: &[&str], running: &[&str]) -> WantedImages {
        WantedImages {
            paths: paths.iter().map(|p| (*p).to_owned()).collect(),
            running: running.iter().map(|p| (*p).to_owned()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn opened_image_is_decoded_first_and_never_waits_for_prefetch() {
        assert_eq!(
            wanted(&["active", "next", "prev"], &[])
                .next_job()
                .as_deref(),
            Some("active")
        );
        assert_eq!(
            wanted(&["active", "next", "prev"], &["active"])
                .next_job()
                .as_deref(),
            Some("next")
        );
        // Stale decodes of images already passed fill the prefetch share, not the last worker.
        assert_eq!(
            wanted(&["active", "next"], &["old1", "old2"])
                .next_job()
                .as_deref(),
            Some("active")
        );
        assert_eq!(
            wanted(&["active", "next"], &["old1", "active"]).next_job(),
            None
        );
    }

    #[test]
    fn invalidated_image_is_decoded_again_from_disk() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("a.png");
        let path = file.to_string_lossy().into_owned();
        let ctx = Context::default();
        let mut cache = ImageTextureCache::new(Arc::new(|| {}));
        let load = |cache: &mut ImageTextureCache| {
            let started = Instant::now();
            loop {
                let _ = cache.get_or_request(&path, &[]);
                cache.poll(&ctx, Some(&path));
                if let Some(fingerprint) = cache.cached_fingerprint(&path) {
                    return fingerprint.to_owned();
                }
                assert!(started.elapsed() < Duration::from_secs(10));
                thread::sleep(Duration::from_millis(1));
            }
        };
        image::RgbImage::new(8, 8).save(&file).unwrap();
        let first = load(&mut cache);
        image::RgbImage::from_pixel(8, 8, image::Rgb([9, 9, 9]))
            .save(&file)
            .unwrap();
        assert_eq!(load(&mut cache), first);
        cache.invalidate(&path);
        assert_ne!(load(&mut cache), first);
    }
}
