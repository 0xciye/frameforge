use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Receiver, Sender, select, unbounded};
use egui::{ColorImage, Context, TextureFilter, TextureHandle, TextureOptions, TextureWrapMode};

const MAX_FULL_TEXTURES: usize = 3;
const DECODE_WORKERS: usize = 2;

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
