use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Receiver, Sender, select, unbounded};
use egui::{ColorImage, Context, TextureFilter, TextureHandle, TextureOptions, TextureWrapMode};

const MAX_FULL_TEXTURES: usize = 3;
const MAX_THUMB_TEXTURES: usize = 600;
const MAX_THUMB_IN_FLIGHT: usize = 64;
const DECODE_WORKERS: usize = 2;
const THUMB_MAX_EDGE: u32 = 180;
const PREVIEW_MAX_EDGE: u32 = 1600;

pub struct LoadedImageTexture {
    pub texture: TextureHandle,
    pub width: u32,
    pub height: u32,
    pub fingerprint: String,
    last_used: u64,
}

struct DecodedPayload {
    path: String,
    generation: u64,
    result: Result<(u32, u32, Vec<u8>, String), String>,
}

struct DecodeJob {
    path: String,
    generation: u64,
}

pub enum TextureLookup<'a> {
    Ready(&'a LoadedImageTexture),
    Loading,
    Error(&'a str),
}

pub struct ImageTextureCache {
    high_tx: Sender<DecodeJob>,
    prefetch_tx: Sender<DecodeJob>,
    done_rx: Receiver<DecodedPayload>,
    entries: HashMap<String, LoadedImageTexture>,
    errors: HashMap<String, String>,
    in_flight: HashSet<String>,
    clock: u64,
    generation: u64,
}

impl ImageTextureCache {
    pub fn new(repaint: Arc<dyn Fn() + Send + Sync>) -> Self {
        let (high_tx, high_rx) = unbounded::<DecodeJob>();
        let (prefetch_tx, prefetch_rx) = unbounded::<DecodeJob>();
        let (done_tx, done_rx) = unbounded::<DecodedPayload>();

        for idx in 0..DECODE_WORKERS {
            let h_rx = high_rx.clone();
            let p_rx = prefetch_rx.clone();
            let tx = done_tx.clone();
            let rp = Arc::clone(&repaint);
            let _ = thread::Builder::new()
                .name(format!("ff-img-decode-{idx}"))
                .spawn(move || decode_worker_loop(h_rx, p_rx, tx, rp));
        }

        Self {
            high_tx,
            prefetch_tx,
            done_rx,
            entries: HashMap::new(),
            errors: HashMap::new(),
            in_flight: HashSet::new(),
            clock: 0,
            generation: 1,
        }
    }

    pub fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.entries.clear();
        self.errors.clear();
        self.in_flight.clear();
    }

    pub fn invalidate(&mut self, path: &str) {
        self.entries.remove(path);
        self.errors.remove(path);
        self.in_flight.remove(path);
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
            self.in_flight.remove(&payload.path);
            match payload.result {
                Ok((width, height, rgb, fingerprint)) => {
                    self.errors.remove(&payload.path);
                    let color_img = ColorImage::from_rgb([width as usize, height as usize], &rgb);
                    let tex_name = format!("ff-label:{}", payload.path);
                    let texture = ctx.load_texture(tex_name, color_img, options);
                    self.clock = self.clock.wrapping_add(1);
                    let last_used = self.clock;
                    self.entries.insert(
                        payload.path,
                        LoadedImageTexture {
                            texture,
                            width,
                            height,
                            fingerprint,
                            last_used,
                        },
                    );
                    self.evict_if_needed(active_path);
                }
                Err(err) => {
                    self.errors.insert(payload.path, err);
                }
            }
        }
    }

    pub fn get_or_request(&mut self, path: &str, prefetch_neighbors: &[&str]) -> TextureLookup<'_> {
        for &neighbor in prefetch_neighbors {
            if neighbor != path
                && !self.entries.contains_key(neighbor)
                && !self.in_flight.contains(neighbor)
                && !self.errors.contains_key(neighbor)
            {
                self.in_flight.insert(neighbor.to_owned());
                let _ = self.prefetch_tx.send(DecodeJob {
                    path: neighbor.to_owned(),
                    generation: self.generation,
                });
            }
        }

        if let Some(entry) = self.entries.get_mut(path) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            return TextureLookup::Ready(self.entries.get(path).unwrap());
        }

        if let Some(err) = self.errors.get(path) {
            return TextureLookup::Error(err.as_str());
        }

        if !self.in_flight.contains(path) {
            self.in_flight.insert(path.to_owned());
            let _ = self.high_tx.send(DecodeJob {
                path: path.to_owned(),
                generation: self.generation,
            });
        }
        TextureLookup::Loading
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

fn decode_worker_loop(
    high_rx: Receiver<DecodeJob>,
    prefetch_rx: Receiver<DecodeJob>,
    done_tx: Sender<DecodedPayload>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    loop {
        // Always prioritize active image requests over neighbor prefetch jobs.
        let job = if let Ok(job) = high_rx.try_recv() {
            job
        } else {
            select! {
                recv(high_rx) -> msg => match msg {
                    Ok(job) => job,
                    Err(_) => break,
                },
                recv(prefetch_rx) -> msg => match msg {
                    Ok(job) => job,
                    Err(_) => break,
                },
            }
        };

        let result =
            frameforge_engine::media::decode_rgb_with_fingerprint(&PathBuf::from(&job.path))
                .map_err(|e| e.to_string());
        let _ = done_tx.send(DecodedPayload {
            path: job.path,
            generation: job.generation,
            result,
        });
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
    result: Result<(u32, u32, u32, u32, Vec<u8>), String>,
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
                Ok((src_w, src_h, disp_w, disp_h, rgb)) => {
                    self.error = None;
                    let color_img = ColorImage::from_rgb([disp_w as usize, disp_h as usize], &rgb);
                    let texture = ctx.load_texture("ff-extract-preview", color_img, options);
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
    rgb: Option<(u32, u32, Vec<u8>)>,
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
        for idx in 0..DECODE_WORKERS {
            let rx = req_rx.clone();
            let tx = done_tx.clone();
            let rp = Arc::clone(&repaint);
            let _ = thread::Builder::new()
                .name(format!("ff-thumb-decode-{idx}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let rgb = frameforge_engine::media::decode_thumbnail_rgb(
                            &PathBuf::from(&job.path),
                            THUMB_MAX_EDGE,
                        );
                        let _ = tx.send(ThumbDone {
                            path: job.path,
                            generation: job.generation,
                            rgb,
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
            match done.rgb {
                Some((w, h, rgb)) => {
                    let color_img = ColorImage::from_rgb([w as usize, h as usize], &rgb);
                    let texture =
                        ctx.load_texture(format!("ff-thumb:{}", done.path), color_img, options);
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
