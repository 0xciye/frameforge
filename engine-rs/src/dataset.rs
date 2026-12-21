use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;

use chrono::Local;
use rayon::prelude::*;
use regex::Regex;
use rusqlite::params;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::box_rules::{ObjectBox, redundant_boxes};
use crate::error::{EngineError, EngineResult};
use crate::media::{RecentHashes, dhash, is_image_ext, read_rgb_image};
use crate::project_schema::{connect, ensure_export_splits, ensure_image_digest_cache, migrate};
use crate::project_store::load_project;
use crate::util::{
    is_valid_sha256, norm_case, resolve_existing, sha256_bytes, sha256_file, utc_now_iso,
};
use crate::{opt_f64, opt_i64, str_list};

pub const SPLITS: [&str; 3] = ["train", "val", "test"];

fn ws_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+").unwrap())
}

struct SplitConfig {
    split_mode: String,
    train_ratio: f64,
    val_ratio: f64,
    test_ratio: f64,
    seed: u32,
    segment_seconds: f64,
    negative_ratio: f64,
    required_class_ids: Vec<i64>,
}

impl SplitConfig {
    fn ratio_for(&self, split: &str) -> f64 {
        match split {
            "train" => self.train_ratio,
            "val" => self.val_ratio,
            "test" => self.test_ratio,
            _ => 0.0,
        }
    }

    fn ratios_json(&self) -> Value {
        json!({
            "train": self.train_ratio,
            "val": self.val_ratio,
            "test": self.test_ratio,
        })
    }
}

/// Settings of a check or an export, as the caller sent them.
pub struct DatasetOptions<'a> {
    split_mode: &'a str,
    train_ratio: f64,
    val_ratio: f64,
    test_ratio: f64,
    seed: i64,
    segment_seconds: f64,
    negative_ratio: f64,
    required_class_ids: Option<&'a Value>,
    /// Images exported before stay in the split they had.
    keep_splits: bool,
}

impl<'a> DatasetOptions<'a> {
    pub fn from_args(args: &'a Map<String, Value>) -> EngineResult<Self> {
        Ok(Self {
            split_mode: args
                .get("split_mode")
                .and_then(Value::as_str)
                .unwrap_or("source"),
            train_ratio: opt_f64(args, "train_ratio", 0.8)?,
            val_ratio: opt_f64(args, "val_ratio", 0.1)?,
            test_ratio: opt_f64(args, "test_ratio", 0.1)?,
            seed: opt_i64(args, "seed", 42)?,
            segment_seconds: opt_f64(args, "segment_seconds", 30.0)?,
            negative_ratio: opt_f64(args, "negative_ratio", 0.1)?,
            required_class_ids: args.get("required_class_ids"),
            keep_splits: args
                .get("keep_splits")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        })
    }
}

fn parse_config(options: &DatasetOptions<'_>) -> EngineResult<SplitConfig> {
    let &DatasetOptions {
        split_mode,
        train_ratio,
        val_ratio,
        test_ratio,
        seed,
        segment_seconds,
        negative_ratio,
        ..
    } = options;
    if !matches!(split_mode, "auto" | "source" | "segment") {
        return Err(EngineError::msg(
            "Hãy chọn chia theo từng video hoặc từng đoạn video.",
        ));
    }
    for v in [train_ratio, val_ratio, test_ratio] {
        if !v.is_finite() {
            return Err(EngineError::msg("Tỷ lệ Train / Val / Test không đúng."));
        }
        if !(0.0..=1.0).contains(&v) {
            return Err(EngineError::msg(
                "Mỗi tỷ lệ Train / Val / Test phải từ 0% đến 100%.",
            ));
        }
    }
    if ((train_ratio + val_ratio + test_ratio) - 1.0).abs() > 1e-6 || train_ratio <= 0.0 {
        return Err(EngineError::msg(
            "Train, Val và Test phải cộng đủ 100%, và Train phải lớn hơn 0%.",
        ));
    }
    if !(0..=u32::MAX as i64).contains(&seed) {
        return Err(EngineError::msg("Số xáo trộn phải từ 0 đến 4294967295."));
    }
    if !segment_seconds.is_finite() {
        return Err(EngineError::msg("Độ dài đoạn video không đúng."));
    }
    if !(1.0..=3600.0).contains(&segment_seconds) {
        return Err(EngineError::msg(
            "Độ dài đoạn video phải từ 1 đến 3600 giây.",
        ));
    }
    if !negative_ratio.is_finite() || !(0.0..=1.0).contains(&negative_ratio) {
        return Err(EngineError::msg("Tỷ lệ ảnh trống phải từ 0% đến 100%."));
    }
    Ok(SplitConfig {
        split_mode: split_mode.to_string(),
        train_ratio,
        val_ratio,
        test_ratio,
        seed: seed as u32,
        segment_seconds,
        negative_ratio,
        required_class_ids: Vec::new(),
    })
}

#[derive(Clone)]
struct CleanAnn {
    class_id: i64,
    x_min: f64,
    y_min: f64,
    x_max: f64,
    y_max: f64,
    source: String,
    review_status: String,
    confidence: Option<f64>,
    source_model_id: Option<String>,
    checkpoint_sha256: Option<String>,
}

#[derive(Clone)]
struct Sample {
    path: String,
    source_path: Option<String>,
    source_id: Option<String>,
    timestamp_seconds: Option<f64>,
    frame_index: Option<i64>,
    width: u32,
    height: u32,
    status: String,
    annotations: Vec<CleanAnn>,
    sha256: String,
    dhash: Option<u64>,
    group_key: String,
    loose: bool,
    crop_rect: Option<Value>,
    extraction_settings: Option<Value>,
    negative_candidate_provenance: Vec<Value>,
    split: String,
    /// `split` comes from an earlier export and must not change.
    kept: bool,
    /// `split` is known before the new images are shared out.
    placed: bool,
}

fn source_key(image: &Map<String, Value>) -> Option<String> {
    if let Some(sid) = image
        .get("source_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(format!("source-id:{sid}"));
    }
    if let Some(sp) = image
        .get("source_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Ok(resolved) = resolve_existing(sp) {
            return Some(format!("source-path:{}", resolved.to_string_lossy()));
        }
        return Some(format!("source-path:{}", norm_case(sp)));
    }
    None
}

fn source_fps_map(project: &Value) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    if let Some(sources) = project.get("sources").and_then(Value::as_array) {
        for s in sources {
            let Some(obj) = s.as_object() else { continue };
            let Some(path_str) = obj.get("path").and_then(Value::as_str) else {
                continue;
            };
            let Some(fps) = obj
                .get("fps")
                .filter(|v| !v.is_boolean())
                .and_then(Value::as_f64)
                .filter(|&f| f.is_finite() && f > 0.0)
            else {
                continue;
            };
            if let Ok(resolved) = resolve_existing(path_str) {
                out.insert(resolved.to_string_lossy().into_owned(), fps);
            }
        }
    }
    out
}

fn frame_time(image: &Map<String, Value>, fps_by_path: &HashMap<String, f64>) -> Option<f64> {
    if let Some(ts) = image
        .get("timestamp_seconds")
        .filter(|v| !v.is_boolean())
        .and_then(Value::as_f64)
        .filter(|&v| v.is_finite() && v >= 0.0)
    {
        return Some(ts);
    }
    let sp = image.get("source_path").and_then(Value::as_str)?;
    let fi = image
        .get("frame_index")
        .filter(|v| !v.is_boolean())
        .and_then(Value::as_i64)
        .filter(|&v| v >= 0)?;
    let resolved = resolve_existing(sp).ok()?;
    let fps = fps_by_path.get(&resolved.to_string_lossy().into_owned())?;
    Some((fi as f64) / fps)
}

const SHORTEST_AUTO_SEGMENT: f64 = 5.0;

/// Images from the same stretch of a video share a key and so a split.
fn segment_key(sample: &Sample, frame_times: &HashMap<String, f64>, seconds: f64) -> String {
    match frame_times.get(&sample.path) {
        Some(time) => {
            let piece = (time / seconds).floor() as i64;
            format!("segment:{}:{piece}", sample.group_key)
        }
        None => sample.group_key.clone(),
    }
}

/// Images that did not come from a video were usually captured in a row, so neighbours by name are
/// the same scene: they share a split in blocks of up to this many.
const LOOSE_BLOCK: usize = 100;
/// Few images get smaller blocks, so that there are enough of them to follow the ratios.
const LOOSE_BLOCKS_WANTED: usize = 50;
/// The same for one image size, once it has `SIZE_WORTH_SPLITTING` images. Rarer sizes keep the
/// folder's block: cutting around them would only separate neighbours.
const SIZE_BLOCKS_WANTED: usize = 20;
const SIZE_WORTH_SPLITTING: usize = 100;
/// Shorter blocks would only cut a small later batch between neighbours.
const SHORTEST_BATCH_BLOCK: usize = 5;
/// Images whose dHash differs by at most this much look the same.
const SAME_LOOK: u32 = 2;

/// An image that was put in the folder, not taken from a video.
fn is_loose(source_key: Option<&str>) -> bool {
    source_key.is_none_or(|key| key.starts_with("source-id:labelme:") && key.contains(":file:"))
}

/// Orders `shot9` before `shot10`.
fn natural_key(path: &str) -> Vec<(String, u128)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\D*)(\d{0,30})").unwrap())
        .captures_iter(path)
        .map(|part| (part[1].to_lowercase(), part[2].parse().unwrap_or(0)))
        .collect()
}

/// The loose images in name order.
fn loose_images(samples: &[Sample]) -> Vec<usize> {
    let mut loose: Vec<usize> = (0..samples.len()).filter(|&i| samples[i].loose).collect();
    loose.sort_by_cached_key(|&i| natural_key(&samples[i].path));
    loose
}

/// The usual number of neighbours in a block, for this many loose images.
fn usual_block(loose_count: usize) -> usize {
    (loose_count / LOOSE_BLOCKS_WANTED).clamp(1, LOOSE_BLOCK)
}

/// Gives neighbouring loose images that still need a split one group.
fn group_loose_images(samples: &mut [Sample], loose: &[usize]) {
    let open: Vec<usize> = loose
        .iter()
        .copied()
        .filter(|&i| !samples[i].placed)
        .collect();
    let sizes: Vec<(i64, i64)> = open
        .iter()
        .map(|&i| (i64::from(samples[i].width), i64::from(samples[i].height)))
        .collect();
    let mut usual = usual_block(loose.len());
    if open.len() < loose.len() {
        // A batch added later is shared out on its own, so it needs enough blocks of its own.
        usual = usual.min((open.len() / SIZE_BLOCKS_WANTED).max(SHORTEST_BATCH_BLOCK));
    }
    for i in loose.iter().copied() {
        samples[i].group_key = "placed".to_owned();
    }
    for (&i, block) in open.iter().zip(loose_blocks(&sizes, usual)) {
        samples[i].group_key = format!("block:{block}");
    }
}

/// The split of every image exported before, by content and by path: a renamed image is found by
/// its content, an edited one by its path.
fn exported_splits(project_path: &Path) -> EngineResult<Vec<(String, String, String)>> {
    let conn = connect(project_path)?;
    ensure_export_splits(&conn)?;
    let mut stmt = conn.prepare("SELECT path, sha256, split FROM export_splits")?;
    let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
    Ok(rows.collect::<Result<_, _>>()?)
}

/// Puts images exported before back in their split. Returns how many there are.
fn keep_exported_splits(samples: &mut [Sample], exported: &[(String, String, String)]) -> usize {
    let by_content: HashMap<&str, &str> = exported.iter().map(|(_, h, s)| (&**h, &**s)).collect();
    let by_path: HashMap<&str, &str> = exported.iter().map(|(p, _, s)| (&**p, &**s)).collect();
    let mut kept = 0;
    for sample in samples {
        let split = by_content
            .get(sample.sha256.as_str())
            .or_else(|| by_path.get(sample.path.as_str()));
        if let Some(split) = split {
            sample.split = (*split).to_owned();
            (sample.kept, sample.placed) = (true, true);
            kept += 1;
        }
    }
    kept
}

/// Puts new images that belong to a scene exported before in the split of that scene.
fn follow_kept_images(samples: &mut [Sample], loose: &[usize], frame_times: &HashMap<String, f64>) {
    let time = |s: &Sample| frame_times.get(&s.path).copied().unwrap_or(0.0);
    let mut videos: HashMap<&str, Vec<(f64, &str)>> = HashMap::new();
    for s in samples.iter().filter(|s| s.kept && !s.loose) {
        videos
            .entry(&s.group_key)
            .or_default()
            .push((time(s), &s.split));
    }
    for frames in videos.values_mut() {
        frames.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    let mut follow: Vec<(usize, String)> = Vec::new();
    // A new frame goes where the nearest kept frame of its video is.
    for (i, s) in samples.iter().enumerate().filter(|(_, s)| !s.placed) {
        if let Some(frames) = videos.get(s.group_key.as_str()) {
            let at = time(s);
            let after = frames.partition_point(|f| f.0 < at);
            let nearest = frames[after.saturating_sub(1)..(after + 1).min(frames.len())]
                .iter()
                .min_by(|a, b| (a.0 - at).abs().total_cmp(&(b.0 - at).abs()));
            follow.extend(nearest.map(|f| (i, f.1.to_owned())));
        }
    }
    // So does a short run of new images inside a numbered series.
    let series = |i: usize| -> Vec<String> {
        let key = natural_key(&samples[i].path);
        key.into_iter().map(|(text, _)| text).collect()
    };
    let usual = usual_block(loose.len());
    let kept: Vec<usize> = (0..loose.len())
        .filter(|&at| samples[loose[at]].kept)
        .collect();
    for ends in kept.windows(2) {
        let run = &loose[ends[0] + 1..ends[1]];
        let (before, after) = (loose[ends[0]], loose[ends[1]]);
        if run.is_empty() || run.len() > usual || series(before) != series(after) {
            continue;
        }
        let name = series(before);
        let same = run.iter().filter(|&&i| series(i) == name);
        follow.extend(same.map(|&i| (i, samples[before].split.clone())));
    }
    for (i, split) in follow {
        samples[i].split = split;
        samples[i].placed = true;
    }
}

/// The block of each loose image, given their sizes in name order. A size with few images gets
/// shorter blocks than `usual`, so that every split receives its share of that size too.
fn loose_blocks(sizes: &[(i64, i64)], usual: usize) -> Vec<usize> {
    let mut counts: HashMap<(i64, i64), usize> = HashMap::new();
    for &size in sizes {
        *counts.entry(size).or_insert(0) += 1;
    }
    let (mut block, mut length) = (0, 0);
    sizes
        .iter()
        .map(|size| {
            let limit = match counts[size] {
                count if count >= SIZE_WORTH_SPLITTING => usual.min(count / SIZE_BLOCKS_WANTED),
                _ => usual,
            };
            if length >= limit {
                block += 1;
                length = 0;
            }
            length += 1;
            block
        })
        .collect()
}

/// Moves loose images that look the same but fell into different splits into one of them: the one
/// of images exported before, else Train when it is among them. Joining their blocks instead would
/// chain most blocks into one.
fn keep_lookalikes_together(
    samples: &mut [Sample],
    loose: &[usize],
    dhash_updates: &mut Vec<(String, u64)>,
) {
    // A byte-identical video frame already ties its copy to that video.
    let frames: HashSet<&str> = samples
        .iter()
        .filter(|s| !s.loose)
        .map(|s| s.sha256.as_str())
        .collect();
    let hashes: Vec<(usize, u64, bool)> = loose
        .par_iter()
        .filter(|&&i| !frames.contains(samples[i].sha256.as_str()))
        .filter_map(|&i| match samples[i].dhash {
            Some(hash) => Some((i, hash, false)),
            None => read_rgb_image(Path::new(&samples[i].path)).map(|img| (i, dhash(&img), true)),
        })
        .collect();
    for &(i, hash, computed) in &hashes {
        samples[i].dhash = Some(hash);
        if computed {
            dhash_updates.push((samples[i].path.clone(), hash));
        }
    }
    let pairs: Vec<(usize, usize)> = hashes
        .par_iter()
        .enumerate()
        .flat_map_iter(|(at, &(_, hash, _))| {
            hashes[at + 1..]
                .iter()
                .enumerate()
                .filter(move |(_, other)| (hash ^ other.1).count_ones() <= SAME_LOOK)
                .map(move |(offset, _)| (at, at + 1 + offset))
        })
        .collect();
    let mut parents: Vec<usize> = (0..hashes.len()).collect();
    for (a, b) in pairs {
        union(&mut parents, a, b);
    }
    let mut looks: HashMap<usize, Vec<usize>> = HashMap::new();
    for (at, &(i, ..)) in hashes.iter().enumerate() {
        looks.entry(find(&mut parents, at)).or_default().push(i);
    }
    for same in looks.into_values() {
        let any_kept = same.iter().any(|&i| samples[i].kept);
        let split = SPLITS
            .into_iter()
            .find(|split| {
                same.iter()
                    .map(|&i| &samples[i])
                    .any(|s| s.kept == any_kept && s.split == *split)
            })
            .unwrap_or("train");
        for i in same {
            if !samples[i].kept {
                samples[i].split = split.to_owned();
            }
        }
    }
}

fn find(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

fn union(parents: &mut [usize], a: usize, b: usize) {
    let ra = find(parents, a);
    let rb = find(parents, b);
    if ra != rb {
        parents[rb] = ra;
    }
}

/// What a split should get its share of: images, images of each size, images with each class.
fn split_traits(samples: &[&Sample]) -> (Vec<Vec<usize>>, Vec<f64>) {
    let mut ids: HashMap<(u8, i64, i64), usize> = HashMap::new();
    let mut totals: Vec<f64> = Vec::new();
    let traits = samples
        .iter()
        .map(|s| {
            let classes: BTreeSet<i64> = s.annotations.iter().map(|a| a.class_id).collect();
            let size = (1, i64::from(s.width), i64::from(s.height));
            [(0, 0, 0), size]
                .into_iter()
                .chain(classes.into_iter().map(|class| (2, class, 0)))
                .map(|key| {
                    let id = *ids.entry(key).or_insert(totals.len());
                    if id == totals.len() {
                        totals.push(0.0);
                    }
                    totals[id] += 1.0;
                    id
                })
                .collect()
        })
        .collect();
    (traits, totals)
}

/// Shares out `samples` by the ratios. A `later_batch` joins images that already fill the splits.
fn split_groups(
    samples: &[&Sample],
    config: &SplitConfig,
    later_batch: bool,
) -> (HashMap<String, String>, Vec<String>) {
    let n = samples.len();
    let mut parents: Vec<usize> = (0..n).collect();

    let mut group_owner: HashMap<&str, usize> = HashMap::new();
    let mut digest_owner: HashMap<&str, usize> = HashMap::new();
    for (idx, s) in samples.iter().enumerate() {
        if let Some(&owner) = group_owner.get(s.group_key.as_str()) {
            union(&mut parents, idx, owner);
        } else {
            group_owner.insert(s.group_key.as_str(), idx);
        }
        if let Some(&owner) = digest_owner.get(s.sha256.as_str()) {
            union(&mut parents, idx, owner);
        } else {
            digest_owner.insert(s.sha256.as_str(), idx);
        }
    }

    let mut combined: HashMap<usize, (BTreeSet<String>, Vec<usize>)> = HashMap::new();
    for (idx, s) in samples.iter().enumerate() {
        let root = find(&mut parents, idx);
        let entry = combined.entry(root).or_default();
        entry.0.insert(s.group_key.clone());
        entry.1.push(idx);
    }

    let mut groups: Vec<(String, Vec<usize>)> = combined
        .into_values()
        .map(|(keys, idxs)| {
            let joined = keys.into_iter().collect::<Vec<_>>().join("|");
            let sort_hash = sha256_bytes(format!("{}:{joined}", config.seed).as_bytes());
            (sort_hash, idxs)
        })
        .collect();
    // Large groups first, so the small ones can even out the ratios; the seed shuffles equals.
    groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

    let active_splits: Vec<&str> = SPLITS
        .iter()
        .copied()
        .filter(|s| config.ratio_for(s) > 0.0)
        .collect();
    let mut warnings = Vec::new();
    let mut assigned = HashMap::new();
    let mut split_counts: HashMap<&str, usize> = SPLITS.iter().map(|&s| (s, 0)).collect();

    if groups.len() < active_splits.len() && !later_batch {
        warnings.push(
            if config.split_mode == "segment" {
                "Có quá ít cảnh để chia đủ Train, Val và Test. Hãy thêm video, hoặc giảm số giây mỗi đoạn."
            } else {
                "Có quá ít video để chia đủ Train, Val và Test. Hãy thêm video, hoặc chia theo từng đoạn video."
            }
            .to_string(),
        );
        for (pos, (_, idxs)) in groups.into_iter().enumerate() {
            let dest = active_splits[pos];
            for idx in idxs {
                assigned.insert(samples[idx].path.clone(), dest.to_string());
                *split_counts.get_mut(dest).unwrap() += 1;
            }
        }
    } else {
        let (traits, totals) = split_traits(samples);
        let mut filled: HashMap<&str, Vec<f64>> = active_splits
            .iter()
            .map(|&s| (s, vec![0.0; totals.len()]))
            .collect();
        let group_count = groups.len();
        for (pos, (_, idxs)) in groups.into_iter().enumerate() {
            let size = idxs.len();
            let mut added: BTreeMap<usize, f64> = BTreeMap::new();
            for &id in idxs.iter().flat_map(|&idx| &traits[idx]) {
                *added.entry(id).or_insert(0.0) += 1.0;
            }
            // The last groups go to splits that would otherwise stay empty.
            let empty = active_splits.iter().filter(|s| split_counts[*s] == 0);
            let must_fill = !later_batch && group_count - pos <= empty.count();
            let dest = {
                *active_splits
                    .iter()
                    .filter(|s| !must_fill || split_counts[*s] == 0)
                    .min_by(|&&cand_a, &&cand_b| {
                        // How much further from its shares the group would push the split.
                        let score = |cand: &str| -> f64 {
                            added
                                .iter()
                                .map(|(&id, &more)| {
                                    let target = totals[id] * config.ratio_for(cand);
                                    let over = filled[cand][id] - target;
                                    more * (2.0 * over + more) / target.max(1.0)
                                })
                                .sum()
                        };
                        score(cand_a).total_cmp(&score(cand_b))
                    })
                    .unwrap()
            };
            for idx in idxs {
                assigned.insert(samples[idx].path.clone(), dest.to_string());
            }
            *split_counts.get_mut(dest).unwrap() += size;
            for (id, more) in added {
                filled.get_mut(dest).unwrap()[id] += more;
            }
        }
    }

    (assigned, warnings)
}

/// Keeps at most `negative_ratio` empty images per boxed image; `1.0` or a small enough number of
/// empty images keeps them all.
fn sample_negative_images(
    samples: Vec<Sample>,
    config: &SplitConfig,
    dhash_updates: &mut Vec<(String, u64)>,
) -> EngineResult<(Vec<Sample>, Vec<String>, Map<String, Value>)> {
    let positives = samples.iter().filter(|s| !s.annotations.is_empty()).count();
    let negatives_indices: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter(|(_, s)| s.annotations.is_empty())
        .map(|(i, _)| i)
        .collect();
    let neg_total = negatives_indices.len();
    let ratio = config.negative_ratio;

    let target = if (ratio - 1.0).abs() < f64::EPSILON {
        neg_total
    } else {
        // The epsilon keeps 0.29 * 100 at 29 instead of 28.999….
        ((positives as f64) * ratio + 1e-9).floor() as usize
    };
    let kept = if neg_total <= target {
        samples
    } else {
        let mut candidates: Vec<(bool, String, String, String, usize)> = negatives_indices
            .iter()
            .map(|&i| {
                let s = &samples[i];
                let key = sha256_bytes(format!("{}:negative:{}", config.seed, s.sha256).as_bytes());
                // Empty images exported before stay in the dataset.
                (!s.kept, key, s.sha256.clone(), s.path.clone(), i)
            })
            .collect();
        candidates.sort();

        let mut selected = HashSet::new();
        let mut recent = RecentHashes::new(1, 4096);
        for (.., idx) in candidates {
            if selected.len() >= target {
                break;
            }
            let h = if let Some(cached_h) = samples[idx].dhash {
                cached_h
            } else {
                let p = Path::new(&samples[idx].path);
                let img = read_rgb_image(p).ok_or_else(|| {
                    EngineError::msg(format!("Không đọc được ảnh trống: {}", samples[idx].path))
                })?;
                let computed = dhash(&img);
                dhash_updates.push((samples[idx].path.clone(), computed));
                computed
            };
            if recent.contains_near(h) {
                continue;
            }
            recent.add(h);
            selected.insert(idx);
        }
        samples
            .into_iter()
            .enumerate()
            .filter(|(i, s)| !s.annotations.is_empty() || selected.contains(i))
            .map(|(_, s)| s)
            .collect()
    };

    let retained_neg = kept.iter().filter(|s| s.annotations.is_empty()).count();
    let excluded = neg_total.saturating_sub(retained_neg);
    let actual_ratio = if positives == 0 {
        0.0
    } else {
        (retained_neg as f64) / (positives as f64)
    };
    let mut warnings = Vec::new();
    if excluded > 0 {
        warnings.push(format!(
            "Giữ {retained_neg}/{neg_total} ảnh trống, tối đa {:.0}% của {positives} ảnh có box.",
            ratio * 100.0
        ));
    }

    let mut summary = Map::new();
    summary.insert("negative_ratio_requested".into(), json!(ratio));
    summary.insert("negative_ratio_actual".into(), json!(actual_ratio));
    summary.insert("negative_sample_target_count".into(), json!(target));
    summary.insert("negative_samples_available_count".into(), json!(neg_total));
    summary.insert("negative_samples_excluded_count".into(), json!(excluded));
    Ok((kept, warnings, summary))
}

struct Analysis {
    summary: Value,
    samples: Vec<Sample>,
    project: Value,
    config: SplitConfig,
}

fn analyze(path_value: &str, options: &DatasetOptions<'_>) -> EngineResult<Analysis> {
    let mut config = parse_config(options)?;
    let project = load_project(path_value)?;
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let mut class_names = str_list(project.get("class_names"));

    let raw_class_len = project
        .get("class_names")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    if class_names.is_empty()
        || class_names.len() != raw_class_len
        || class_names.iter().any(|n| n.trim().is_empty())
    {
        errors.push("Thư mục chưa có lớp. Hãy thêm lớp ở tab Gán nhãn.".to_string());
        class_names.clear();
    } else {
        let unique: HashSet<String> = class_names
            .iter()
            .map(|n| n.trim().to_lowercase())
            .collect();
        if unique.len() != class_names.len() {
            errors.push("Có hai lớp trùng tên. Hãy sửa lại trước khi xuất.".to_string());
        }
    }

    let images: Vec<Value> = project
        .get("images")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if images.is_empty() {
        errors.push("Chưa có ảnh. Hãy trích ảnh hoặc chép ảnh vào thư mục.".to_string());
    }

    let valid_class_ids: HashSet<i64> = (0..class_names.len() as i64).collect();
    let mut required: BTreeSet<i64> = BTreeSet::new();
    if let Some(req_val) = options.required_class_ids.filter(|v| !v.is_null()) {
        if let Some(arr) = req_val.as_array() {
            let mut ok = true;
            for item in arr {
                let Some(cid) = item.as_i64().filter(|_| !item.is_boolean()) else {
                    ok = false;
                    break;
                };
                if !valid_class_ids.contains(&cid) {
                    ok = false;
                    break;
                }
                required.insert(cid);
            }
            if !ok {
                required.clear();
                errors.push("Lớp đã chọn không còn trong thư mục.".to_string());
            }
        } else {
            errors.push("Lớp đã chọn không còn trong thư mục.".to_string());
        }
    }
    config.required_class_ids = required.iter().copied().collect();

    let fps_by_path = source_fps_map(&project);
    let mut samples: Vec<Sample> = Vec::new();
    let mut frame_times: HashMap<String, f64> = HashMap::new();
    let mut candidate_negative_count = 0usize;
    let mut missing_required_count = 0usize;
    let mut basename_groups: HashMap<String, Vec<String>> = HashMap::new();
    let mut exact_hashes: HashMap<String, Vec<String>> = HashMap::new();
    let unreviewed_annotation_excluded_count = 0usize;
    let mut pending_ai_image_excluded_count = 0usize;
    let mut redundant_box_count = 0usize;
    let mut pending_suggestion_count = 0usize;
    let mut pending_negative_candidate_count = 0usize;

    // Load persistent image digest/dimension/dHash cache from .ffproj and stat each unique folder once.
    #[derive(Clone)]
    struct CachedDigest {
        size: i64,
        mtime_ns: i64,
        sha256: String,
        width: u32,
        height: u32,
        dhash: Option<u64>,
    }

    let proj_file = resolve_existing(path_value).ok();
    let digest_cache: HashMap<String, CachedDigest> = proj_file
        .as_ref()
        .and_then(|p| connect(p).ok())
        .and_then(|conn| {
            let _ = migrate(&conn);
            let _ = ensure_image_digest_cache(&conn);
            let mut stmt = conn
                .prepare(
                    "SELECT path, size, mtime_ns, sha256, width, height, dhash FROM image_digest_cache",
                )
                .ok()?;
            let map = stmt
                .query_map([], |r| {
                    let dh: Option<i64> = r.get(6)?;
                    Ok((
                        r.get::<_, String>(0)?,
                        CachedDigest {
                            size: r.get(1)?,
                            mtime_ns: r.get(2)?,
                            sha256: r.get(3)?,
                            width: r.get::<_, i64>(4)? as u32,
                            height: r.get::<_, i64>(5)? as u32,
                            dhash: dh.map(|v| v as u64),
                        },
                    ))
                })
                .ok()?
                .filter_map(Result::ok)
                .collect();
            Some(map)
        })
        .unwrap_or_default();

    // One directory listing per unique parent folder avoids 4,000+ individual stat/canonicalize syscalls.
    let mut folder_stats: HashMap<String, HashMap<String, (i64, i64)>> = HashMap::new();
    for img_val in &images {
        let Some(raw_path) = img_val
            .as_object()
            .and_then(|o| o.get("path"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let parent = Path::new(raw_path)
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        folder_stats.entry(parent).or_insert_with(|| {
            let mut map = HashMap::new();
            if let Ok(entries) = fs::read_dir(Path::new(raw_path).parent().unwrap_or(Path::new("")))
            {
                for entry in entries.flatten() {
                    if let Ok(meta) = entry.metadata()
                        && meta.is_file()
                    {
                        let mtime_ns = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_nanos() as i64)
                            .unwrap_or(0);
                        let name = entry.file_name().to_string_lossy().to_lowercase();
                        map.insert(name, (meta.len() as i64, mtime_ns));
                    }
                }
            }
            map
        });
    }

    enum Precheck {
        MissingPath,
        NotFound(String),
        Unsupported(String),
        Corrupt(String),
        Ok {
            path: PathBuf,
            path_str: String,
            width: u32,
            height: u32,
            sha256: String,
            dhash: Option<u64>,
            size: i64,
            mtime_ns: i64,
            from_cache: bool,
        },
    }
    let prechecked: Vec<Precheck> = images
        .par_iter()
        .map(|img_val| {
            let Some(raw_path) = img_val
                .as_object()
                .and_then(|o| o.get("path"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return Precheck::MissingPath;
            };

            // Fast path: check folder listing + cache before calling canonicalize/fs::read.
            let raw_p = Path::new(raw_path);
            let parent_key = raw_p
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let file_key = raw_p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if let Some(&(size, mtime_ns)) =
                folder_stats.get(&parent_key).and_then(|m| m.get(&file_key))
            {
                if !is_image_ext(raw_p) {
                    return Precheck::Unsupported(raw_path.to_string());
                }
                if let Some(cached) = digest_cache.get(raw_path)
                    && cached.size == size
                    && cached.mtime_ns == mtime_ns
                {
                    return Precheck::Ok {
                        path: raw_p.to_path_buf(),
                        path_str: raw_path.to_string(),
                        width: cached.width,
                        height: cached.height,
                        sha256: cached.sha256.clone(),
                        dhash: cached.dhash,
                        size,
                        mtime_ns,
                        from_cache: true,
                    };
                }
            }

            let Ok(image_path) = resolve_existing(raw_path) else {
                return Precheck::NotFound(raw_path.to_string());
            };
            let ip_str = image_path.to_string_lossy().into_owned();
            if !image_path.is_file() || !is_image_ext(&image_path) {
                return Precheck::Unsupported(ip_str);
            }
            let Ok(meta) = fs::metadata(&image_path) else {
                return Precheck::Corrupt(ip_str);
            };
            let size = meta.len() as i64;
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as i64)
                .unwrap_or(0);
            if let Some(cached) = digest_cache.get(&ip_str)
                && cached.size == size
                && cached.mtime_ns == mtime_ns
            {
                return Precheck::Ok {
                    path: image_path,
                    path_str: ip_str,
                    width: cached.width,
                    height: cached.height,
                    sha256: cached.sha256.clone(),
                    dhash: cached.dhash,
                    size,
                    mtime_ns,
                    from_cache: true,
                };
            }
            let Ok(bytes) = fs::read(&image_path) else {
                return Precheck::Corrupt(ip_str);
            };
            if bytes.is_empty() {
                return Precheck::Corrupt(ip_str);
            }
            let digest = sha256_bytes(&bytes);
            let dims = image::ImageReader::new(std::io::Cursor::new(&bytes))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.into_dimensions().ok());
            match dims {
                Some((w, h)) if w > 0 && h > 0 => Precheck::Ok {
                    path: image_path,
                    path_str: ip_str,
                    width: w,
                    height: h,
                    sha256: digest,
                    dhash: None,
                    size,
                    mtime_ns,
                    from_cache: false,
                },
                _ => Precheck::Corrupt(ip_str),
            }
        })
        .collect();

    let mut cache_updates: Vec<(String, i64, i64, String, u32, u32)> = Vec::new();
    for (img_val, pre) in images.iter().zip(prechecked) {
        let (image_path, ip_str, actual_width, actual_height, digest, cached_dhash) = match pre {
            Precheck::MissingPath => {
                errors.push("Có ảnh bị thiếu đường dẫn. Hãy mở lại thư mục.".to_string());
                continue;
            }
            Precheck::NotFound(raw_path) => {
                errors.push(format!("Không tìm thấy ảnh: {raw_path}"));
                continue;
            }
            Precheck::Unsupported(ip_str) => {
                errors.push(format!("Loại tệp ảnh này không dùng được: {ip_str}"));
                continue;
            }
            Precheck::Corrupt(ip_str) => {
                errors.push(format!("Ảnh bị hỏng: {ip_str}"));
                continue;
            }
            Precheck::Ok {
                path,
                path_str,
                width,
                height,
                sha256,
                dhash,
                size,
                mtime_ns,
                from_cache,
            } => {
                if !from_cache {
                    cache_updates.push((
                        path_str.clone(),
                        size,
                        mtime_ns,
                        sha256.clone(),
                        width,
                        height,
                    ));
                }
                (path, path_str, width, height, sha256, dhash)
            }
        };
        let img_obj = img_val.as_object().unwrap();

        let stored_w = img_obj.get("width").and_then(Value::as_u64);
        let stored_h = img_obj.get("height").and_then(Value::as_u64);
        if stored_w != Some(actual_width as u64) || stored_h != Some(actual_height as u64) {
            errors.push(format!(
                "Kích thước ảnh đã đổi: {ip_str} (trước {:?}×{:?}, nay {actual_width}×{actual_height}).",
                stored_w.unwrap_or(0),
                stored_h.unwrap_or(0)
            ));
            continue;
        }

        let Some(ann_arr) = img_obj.get("annotations").and_then(Value::as_array) else {
            errors.push(format!("Nhãn của ảnh bị hỏng: {ip_str}"));
            continue;
        };
        let mut cleaned_annotations = Vec::new();
        let mut image_invalid = false;
        let mut has_pending_ai = false;
        let mut image_pending_ai_count = 0usize;

        for ann in ann_arr {
            let Some(aobj) = ann.as_object() else {
                errors.push(format!("Nhãn của ảnh bị hỏng: {ip_str}"));
                image_invalid = true;
                continue;
            };
            let Some(cid) = aobj
                .get("class_id")
                .filter(|v| !v.is_boolean())
                .and_then(Value::as_i64)
                .filter(|c| valid_class_ids.contains(c))
            else {
                errors.push(format!("Ảnh có box thuộc lớp không còn nữa: {ip_str}"));
                image_invalid = true;
                continue;
            };
            let coords: Option<[f64; 4]> = (|| {
                let x1 = aobj.get("x_min")?.as_f64()?;
                let y1 = aobj.get("y_min")?.as_f64()?;
                let x2 = aobj.get("x_max")?.as_f64()?;
                let y2 = aobj.get("y_max")?.as_f64()?;
                if aobj.get("x_min")?.is_boolean()
                    || aobj.get("y_min")?.is_boolean()
                    || aobj.get("x_max")?.is_boolean()
                    || aobj.get("y_max")?.is_boolean()
                {
                    return None;
                }
                Some([x1, y1, x2, y2])
            })();
            let Some([x_min, y_min, x_max, y_max]) = coords else {
                errors.push(format!("Ảnh có box sai vị trí: {ip_str}"));
                image_invalid = true;
                continue;
            };
            if ![x_min, y_min, x_max, y_max].iter().all(|v| v.is_finite()) {
                errors.push(format!("Ảnh có box sai vị trí: {ip_str}"));
                image_invalid = true;
                continue;
            }
            if !(0.0 <= x_min
                && x_min < x_max
                && x_max <= actual_width as f64
                && 0.0 <= y_min
                && y_min < y_max
                && y_max <= actual_height as f64)
            {
                errors.push(format!("Ảnh có box rỗng hoặc tràn ra ngoài: {ip_str}"));
                image_invalid = true;
                continue;
            }
            let source = aobj
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or("manual");
            let review_status = aobj
                .get("review_status")
                .and_then(Value::as_str)
                .unwrap_or("unreviewed");
            if source != "manual" && source != "ai" {
                errors.push(format!("Nhãn của ảnh bị hỏng: {ip_str}"));
                image_invalid = true;
                continue;
            }
            if source == "manual" && !matches!(review_status, "unreviewed" | "reviewed") {
                errors.push(format!("Nhãn của ảnh bị hỏng: {ip_str}"));
                image_invalid = true;
                continue;
            }
            if source == "ai" && !matches!(review_status, "needs_review" | "reviewed" | "rejected")
            {
                errors.push(format!("Gợi ý AI của ảnh bị hỏng: {ip_str}"));
                image_invalid = true;
                continue;
            }
            let confidence = match aobj.get("confidence") {
                None | Some(Value::Null) => None,
                Some(v) if v.is_boolean() => {
                    errors.push(format!("Độ tin cậy của box không đúng: {ip_str}"));
                    image_invalid = true;
                    continue;
                }
                Some(v) => match v.as_f64() {
                    Some(c) if c.is_finite() && (0.0..=1.0).contains(&c) => Some(c),
                    _ => {
                        errors.push(format!("Độ tin cậy của box không đúng: {ip_str}"));
                        image_invalid = true;
                        continue;
                    }
                },
            };
            let source_model_id = aobj
                .get("source_model_id")
                .and_then(Value::as_str)
                .map(String::from);
            let checkpoint_sha256 = aobj
                .get("checkpoint_sha256")
                .and_then(Value::as_str)
                .map(String::from);
            if source == "manual" && (source_model_id.is_some() || checkpoint_sha256.is_some()) {
                errors.push(format!("Nhãn của ảnh bị hỏng: {ip_str}"));
                image_invalid = true;
                continue;
            }
            if source == "ai" && review_status == "reviewed" {
                let valid_prov = source_model_id
                    .as_deref()
                    .map(|s| !s.is_empty())
                    .unwrap_or(false)
                    && checkpoint_sha256
                        .as_deref()
                        .map(is_valid_sha256)
                        .unwrap_or(false);
                if !valid_prov {
                    errors.push(format!(
                        "Box AI đã duyệt không rõ từ model nào, hãy gợi ý lại ảnh: {ip_str}"
                    ));
                    image_invalid = true;
                    continue;
                }
            }
            if source == "ai" && review_status == "needs_review" {
                has_pending_ai = true;
                image_pending_ai_count += 1;
            }
            if source == "ai" && review_status != "reviewed" {
                continue;
            }
            cleaned_annotations.push(CleanAnn {
                class_id: cid,
                x_min,
                y_min,
                x_max,
                y_max,
                source: source.to_string(),
                review_status: review_status.to_string(),
                confidence,
                source_model_id,
                checkpoint_sha256,
            });
        }
        if image_invalid {
            continue;
        }
        let boxes: Vec<ObjectBox> = cleaned_annotations
            .iter()
            .map(|a: &CleanAnn| ObjectBox {
                class_id: a.class_id,
                bbox: [a.x_min, a.y_min, a.x_max, a.y_max],
                confidence: (a.source == "ai").then(|| a.confidence.unwrap_or(0.0)),
            })
            .collect();
        let mut redundant = redundant_boxes(&boxes, &class_names).into_iter();
        cleaned_annotations.retain(|_| !redundant.next().unwrap_or(false));
        redundant_box_count += boxes.len() - cleaned_annotations.len();
        pending_suggestion_count += image_pending_ai_count;

        let neg_cands = img_obj
            .get("negative_candidates")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let pending_cands: Vec<&Map<String, Value>> = neg_cands
            .iter()
            .filter_map(Value::as_object)
            .filter(|c| c.get("review_status").and_then(Value::as_str) == Some("needs_review"))
            .collect();
        let confirmed_cands: Vec<&Map<String, Value>> = neg_cands
            .iter()
            .filter_map(Value::as_object)
            .filter(|c| {
                c.get("review_status").and_then(Value::as_str) == Some("confirmed_negative")
            })
            .collect();
        if !pending_cands.is_empty() {
            pending_negative_candidate_count += pending_cands.len();
            candidate_negative_count += 1;
            continue;
        }

        let status = img_obj
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("ready");
        if status != "ready" && status != "reviewed" {
            errors.push(format!("Trạng thái duyệt của ảnh bị hỏng: {ip_str}"));
            continue;
        }
        if has_pending_ai {
            pending_ai_image_excluded_count += 1;
            continue;
        }
        if cleaned_annotations.is_empty() && status != "reviewed" {
            candidate_negative_count += 1;
            continue;
        }
        if !required.is_empty() {
            let present: BTreeSet<i64> = cleaned_annotations.iter().map(|a| a.class_id).collect();
            if !required.is_subset(&present) {
                missing_required_count += 1;
                continue;
            }
        }

        if cleaned_annotations.is_empty() && status == "reviewed" {
            let bad_cand = confirmed_cands.iter().any(|c| {
                c.get("image_fingerprint").and_then(Value::as_str) != Some(digest.as_str())
                    || c.get("source_model_id")
                        .and_then(Value::as_str)
                        .map(|s| s.is_empty())
                        .unwrap_or(true)
                    || c.get("checkpoint_sha256")
                        .and_then(Value::as_str)
                        .map(|s| s.len() != 64)
                        .unwrap_or(true)
            });
            if bad_cand {
                errors.push(format!(
                    "Ảnh trống đã bị sửa sau khi duyệt, hãy duyệt lại: {ip_str}"
                ));
                continue;
            }
        }

        let sk = source_key(img_obj);
        let loose = is_loose(sk.as_deref());
        let group_key = sk.clone().unwrap_or_default();
        if sk.is_some()
            && let Some(ts) = frame_time(img_obj, &fps_by_path)
        {
            frame_times.insert(ip_str.clone(), ts);
        }

        let fname = image_path
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        basename_groups
            .entry(fname)
            .or_default()
            .push(ip_str.clone());
        exact_hashes
            .entry(digest.clone())
            .or_default()
            .push(ip_str.clone());

        let neg_prov: Vec<Value> = if cleaned_annotations.is_empty() {
            confirmed_cands
                .iter()
                .map(|c| {
                    json!({
                        "candidate_id": c.get("id").cloned().unwrap_or(Value::Null),
                        "source_model_id": c.get("source_model_id").cloned().unwrap_or(Value::Null),
                        "checkpoint_sha256": c.get("checkpoint_sha256").cloned().unwrap_or(Value::Null),
                        "image_fingerprint": c.get("image_fingerprint").cloned().unwrap_or(Value::Null),
                        "review_status": c.get("review_status").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        samples.push(Sample {
            path: ip_str,
            source_path: img_obj
                .get("source_path")
                .and_then(Value::as_str)
                .map(String::from),
            source_id: img_obj
                .get("source_id")
                .and_then(Value::as_str)
                .map(String::from),
            timestamp_seconds: img_obj.get("timestamp_seconds").and_then(Value::as_f64),
            frame_index: img_obj.get("frame_index").and_then(Value::as_i64),
            width: actual_width,
            height: actual_height,
            status: status.to_string(),
            annotations: cleaned_annotations,
            sha256: digest,
            dhash: cached_dhash,
            group_key,
            loose,
            crop_rect: img_obj.get("crop_rect").cloned(),
            extraction_settings: img_obj.get("extraction_settings").cloned(),
            negative_candidate_provenance: neg_prov,
            split: "train".to_string(),
            kept: false,
            placed: false,
        });
    }

    if pending_ai_image_excluded_count > 0 {
        warnings.push(format!(
            "{pending_ai_image_excluded_count} ảnh chưa được xuất vì còn gợi ý AI chờ duyệt."
        ));
    }
    if missing_required_count > 0 {
        let req_names: Vec<&str> = required
            .iter()
            .filter_map(|&cid| class_names.get(cid as usize).map(String::as_str))
            .collect();
        warnings.push(format!(
            "{missing_required_count} ảnh không được xuất vì thiếu một trong các lớp đã chọn: {}.",
            req_names.join(", ")
        ));
    }
    if candidate_negative_count > 0 {
        warnings.push(format!(
            "{candidate_negative_count} ảnh không có box chưa được xuất vì bạn chưa duyệt."
        ));
    }
    if pending_suggestion_count > 0 {
        warnings.push(format!(
            "{pending_suggestion_count} box AI chưa duyệt không được xuất."
        ));
    }
    let exported = match &proj_file {
        Some(project_path) if options.keep_splits => exported_splits(project_path)?,
        _ => Vec::new(),
    };
    let kept_count = keep_exported_splits(&mut samples, &exported);
    let later_batch = kept_count > 0;
    if later_batch {
        warnings.push(format!(
            "{kept_count} ảnh đã xuất trước đây giữ nguyên tập cũ; tỷ lệ chỉ áp dụng cho {} ảnh mới.",
            samples.len() - kept_count
        ));
    }
    let loose = loose_images(&samples);
    follow_kept_images(&mut samples, &loose, &frame_times);
    group_loose_images(&mut samples, &loose);
    if !loose.is_empty() {
        warnings.push(format!(
            "{} ảnh không lấy từ video: ảnh liền tên và ảnh gần giống nhau được để chung một tập.",
            loose.len()
        ));
    }
    let dup_basename_groups = basename_groups.values().filter(|v| v.len() > 1).count();
    if dup_basename_groups > 0 {
        warnings.push(format!(
            "{dup_basename_groups} tên ảnh bị trùng, khi xuất sẽ được thêm số phía sau."
        ));
    }
    let exact_dup_before: usize = exact_hashes
        .values()
        .filter(|v| v.len() > 1)
        .map(|v| v.len() - 1)
        .sum();
    if exact_dup_before > 0 {
        warnings.push(format!(
            "{exact_dup_before} ảnh giống hệt nhau, được để chung một tập."
        ));
    }

    if config.split_mode == "auto" {
        // Whole videos keep a match out of both Train and Val, but need a video for each of them.
        let open: Vec<&Sample> = samples.iter().filter(|s| !s.placed).collect();
        let videos: HashSet<&str> = open.iter().map(|s| s.group_key.as_str()).collect();
        let ratios = SPLITS.iter().map(|s| config.ratio_for(s));
        let active = ratios.filter(|&ratio| ratio > 0.0);
        let wanted = if later_batch {
            // Nothing forces a later batch into Val, so it needs enough pieces to follow the ratios.
            (1.0 / active.fold(1.0, f64::min)).round() as usize
        } else {
            active.count()
        };
        if open.is_empty() || videos.len() >= wanted {
            config.split_mode = "source".to_owned();
        } else {
            config.split_mode = "segment".to_owned();
            // Short clips need shorter pieces, down to where neighbours start to look alike.
            let pieces = |seconds: f64| {
                let keys = open.iter().map(|s| segment_key(s, &frame_times, seconds));
                keys.collect::<HashSet<_>>().len()
            };
            while pieces(config.segment_seconds) < wanted
                && config.segment_seconds / 2.0 >= SHORTEST_AUTO_SEGMENT
            {
                config.segment_seconds /= 2.0;
            }
        }
    }
    if config.split_mode == "segment" {
        for sample in samples.iter_mut().filter(|s| !s.placed) {
            sample.group_key = segment_key(sample, &frame_times, config.segment_seconds);
        }
    }
    let open: Vec<&Sample> = samples.iter().filter(|s| !s.placed).collect();
    let (assignments, split_warnings) = split_groups(&open, &config, later_batch);
    warnings.extend(split_warnings);
    for s in samples.iter_mut().filter(|s| !s.placed) {
        s.split = assignments
            .get(&s.path)
            .cloned()
            .unwrap_or_else(|| "train".to_string());
    }

    let mut dhash_updates: Vec<(String, u64)> = Vec::new();
    keep_lookalikes_together(&mut samples, &loose, &mut dhash_updates);
    let (samples, neg_warnings, neg_summary) =
        sample_negative_images(samples, &config, &mut dhash_updates)?;
    warnings.extend(neg_warnings);

    // Persist any newly computed digests/dimensions/dHashes in one transaction.
    if (!cache_updates.is_empty() || !dhash_updates.is_empty())
        && let Some(p) = &proj_file
        && let Ok(mut conn) = connect(p)
    {
        let _ = ensure_image_digest_cache(&conn);
        if let Ok(tx) = conn.transaction() {
            if let Ok(mut stmt) = tx.prepare(
                        "INSERT OR REPLACE INTO image_digest_cache(path, size, mtime_ns, sha256, width, height, dhash)
                         VALUES(?1, ?2, ?3, ?4, ?5, ?6, NULL)",
                    ) {
                        for (path_str, size, mtime_ns, sha, w, h) in &cache_updates {
                            let _ = stmt.execute(params![
                                path_str,
                                size,
                                mtime_ns,
                                sha,
                                *w as i64,
                                *h as i64
                            ]);
                        }
                    }
            if let Ok(mut stmt) =
                tx.prepare("UPDATE image_digest_cache SET dhash = ?1 WHERE path = ?2")
            {
                for (path_str, dh) in &dhash_updates {
                    let _ = stmt.execute(params![*dh as i64, path_str]);
                }
            }
            let _ = tx.commit();
        }
    }

    let mut split_counts: BTreeMap<&str, usize> = SPLITS.iter().map(|&s| (s, 0)).collect();
    let mut split_group_keys: HashMap<&str, HashSet<String>> =
        SPLITS.iter().map(|&s| (s, HashSet::new())).collect();
    for s in &samples {
        let key = SPLITS
            .iter()
            .copied()
            .find(|&sp| sp == s.split)
            .unwrap_or("train");
        *split_counts.get_mut(key).unwrap() += 1;
        split_group_keys
            .get_mut(key)
            .unwrap()
            .insert(s.group_key.clone());
    }
    if split_counts["train"] == 0 && !samples.is_empty() {
        errors.push("Train không có ảnh nào. Hãy đổi tỷ lệ chia hoặc số xáo trộn.".to_string());
    }
    for sp in SPLITS {
        if config.ratio_for(sp) > 0.0 && split_counts[sp] == 0 {
            warnings.push(format!("Tập {sp} không có ảnh nào."));
        }
    }
    if !samples.is_empty() {
        for sp in SPLITS {
            let actual = (split_counts[sp] as f64) / (samples.len() as f64);
            let target = config.ratio_for(sp);
            if (actual - target).abs() > 0.15 {
                warnings.push(format!(
                    "Tập {sp} được {:.0}% thay vì {:.0}%, vì ảnh cùng video phải nằm chung một tập.",
                    actual * 100.0,
                    target * 100.0
                ));
            }
        }
    }

    if redundant_box_count > 0 {
        warnings.push(format!(
            "Đã bỏ {redundant_box_count} box trùng trên cùng một đối tượng."
        ));
    }

    let mut class_counts = vec![0usize; class_names.len()];
    let mut positive_count = 0usize;
    let mut reviewed_negative_count = 0usize;
    let mut annotation_count = 0usize;
    let mut exact_hash_counts: HashMap<&str, usize> = HashMap::new();
    for s in &samples {
        *exact_hash_counts.entry(&s.sha256).or_insert(0) += 1;
        if !s.annotations.is_empty() {
            positive_count += 1;
            annotation_count += s.annotations.len();
            for a in &s.annotations {
                if let Some(slot) = class_counts.get_mut(a.class_id as usize) {
                    *slot += 1;
                }
            }
        } else if s.status == "reviewed" {
            reviewed_negative_count += 1;
        }
    }
    let exact_dup_count: usize = exact_hash_counts
        .values()
        .filter(|&&c| c > 1)
        .map(|&c| c - 1)
        .sum();
    let class_distribution: Vec<Value> = class_names
        .iter()
        .enumerate()
        .map(|(cid, name)| {
            json!({
                "class_id": cid,
                "name": name,
                "box_count": class_counts[cid],
            })
        })
        .collect();
    let pos_class_counts: Vec<usize> = class_counts.iter().copied().filter(|&c| c > 0).collect();
    if class_counts.contains(&0) {
        let missing_names: Vec<&str> = class_names
            .iter()
            .enumerate()
            .filter(|(i, _)| class_counts[*i] == 0)
            .map(|(_, n)| n.as_str())
            .collect();
        warnings.push(format!(
            "Lớp chưa có box nào: {}.",
            missing_names.join(", ")
        ));
    } else if pos_class_counts.len() > 1 {
        let max_c = *pos_class_counts.iter().max().unwrap();
        let min_c = *pos_class_counts.iter().min().unwrap();
        if max_c > 10 * min_c {
            warnings.push(
                "Có lớp nhiều hơn lớp khác trên 10 lần. Nên thêm ảnh cho lớp ít.".to_string(),
            );
        }
    }
    if samples.is_empty() && !images.is_empty() {
        errors.push("Chưa có ảnh nào xuất được. Hãy vẽ box hoặc duyệt ảnh trước.".to_string());
    }

    let mut summary = Map::new();
    summary.insert("valid".into(), json!(errors.is_empty()));
    summary.insert(
        "project_name".into(),
        json!(
            project
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("Dự án FrameForge")
        ),
    );
    summary.insert("image_count".into(), json!(images.len()));
    summary.insert("included_image_count".into(), json!(samples.len()));
    summary.insert("positive_image_count".into(), json!(positive_count));
    summary.insert(
        "reviewed_negative_count".into(),
        json!(reviewed_negative_count),
    );
    summary.insert(
        "unreviewed_annotation_excluded_count".into(),
        json!(unreviewed_annotation_excluded_count),
    );
    summary.insert(
        "candidate_negative_excluded_count".into(),
        json!(candidate_negative_count),
    );
    summary.insert(
        "required_class_ids".into(),
        json!(config.required_class_ids),
    );
    summary.insert(
        "missing_required_excluded_count".into(),
        json!(missing_required_count),
    );
    summary.insert(
        "pending_ai_image_excluded_count".into(),
        json!(pending_ai_image_excluded_count),
    );
    summary.insert("annotation_count".into(), json!(annotation_count));
    summary.insert(
        "pending_suggestion_count".into(),
        json!(pending_suggestion_count),
    );
    summary.insert(
        "pending_negative_candidate_count".into(),
        json!(pending_negative_candidate_count),
    );
    summary.insert("class_distribution".into(), json!(class_distribution));
    summary.insert(
        "duplicate_basename_groups".into(),
        json!(dup_basename_groups),
    );
    summary.insert("exact_duplicate_count".into(), json!(exact_dup_count));
    summary.insert(
        "split_counts".into(),
        json!({
            "train": split_counts["train"],
            "val": split_counts["val"],
            "test": split_counts["test"],
        }),
    );
    summary.insert(
        "split_group_counts".into(),
        json!({
            "train": split_group_keys["train"].len(),
            "val": split_group_keys["val"].len(),
            "test": split_group_keys["test"].len(),
        }),
    );
    summary.insert("kept_split_count".into(), json!(kept_count));
    summary.insert("split_mode".into(), json!(config.split_mode));
    summary.insert("ratios".into(), config.ratios_json());
    summary.insert("seed".into(), json!(config.seed));
    summary.insert("segment_seconds".into(), json!(config.segment_seconds));
    for (k, v) in neg_summary {
        summary.insert(k, v);
    }
    summary.insert("errors".into(), json!(errors));
    summary.insert("warnings".into(), json!(warnings));

    Ok(Analysis {
        summary: Value::Object(summary),
        samples,
        project,
        config,
    })
}

pub fn validate_dataset(path_value: &str, options: &DatasetOptions<'_>) -> EngineResult<Value> {
    Ok(analyze(path_value, options)?.summary)
}

fn safe_filename(path: &Path, digest: &str, reserved: &mut HashSet<String>) -> String {
    let raw_stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let cleaned: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | ' ' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let collapsed = ws_re().replace_all(&cleaned, "_");
    let stem = collapsed.trim_matches(|c| matches!(c, ' ' | '.' | '_'));
    let stem = if stem.is_empty() { "image" } else { stem };
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_lowercase()))
        .unwrap_or_default();
    let mut name = format!("{stem}{ext}");
    if reserved.contains(&name.to_lowercase()) {
        name = format!("{stem}--{}{ext}", &digest[..8]);
    }
    let mut counter = 2usize;
    while reserved.contains(&name.to_lowercase()) {
        name = format!("{stem}--{}-{counter}{ext}", &digest[..8]);
        counter += 1;
    }
    reserved.insert(name.to_lowercase());
    name
}

fn project_annotation_revision(project: &Value) -> String {
    let mut hasher = Sha256::new();
    let classes = project
        .get("class_names")
        .cloned()
        .unwrap_or_else(|| json!([]));
    hasher.update(
        serde_json::to_string(&classes)
            .unwrap_or_default()
            .as_bytes(),
    );
    let mut images = project
        .get("images")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    images.sort_by(|a, b| {
        let pa = a.get("path").and_then(Value::as_str).unwrap_or("");
        let pb = b.get("path").and_then(Value::as_str).unwrap_or("");
        pa.cmp(pb)
    });
    for img in images {
        let val = json!({
            "annotations": img.get("annotations").cloned().unwrap_or_else(|| json!([])),
            "negative_candidates": img.get("negative_candidates").cloned().unwrap_or_else(|| json!([])),
            "path": img.get("path").cloned().unwrap_or(Value::Null),
            "status": img.get("status").cloned().unwrap_or(Value::Null),
        });
        hasher.update(serde_json::to_string(&val).unwrap_or_default().as_bytes());
        hasher.update(b"\n");
    }
    hex::encode(hasher.finalize())
}

pub fn export_yolo_dataset(
    path_value: &str,
    output_dir: &str,
    options: &DatasetOptions<'_>,
) -> EngineResult<Value> {
    let analysis = analyze(path_value, options)?;
    if analysis.summary["valid"].as_bool() != Some(true) {
        let errs: Vec<&str> = analysis.summary["errors"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        return Err(EngineError::msg(format!(
            "Chưa xuất được:\n- {}",
            errs.join("\n- ")
        )));
    }
    let destination_root = resolve_existing(output_dir)?;
    if !destination_root.is_dir() {
        return Err(EngineError::msg("Thư mục lưu dataset không dùng được."));
    }

    let dataset_id = Uuid::new_v4().to_string();
    let created_at = utc_now_iso();
    let stamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
    let dataset_name = format!("frameforge_dataset_{stamp}_{}", &dataset_id[..8]);
    let final_root = destination_root.join(&dataset_name);
    let temp_root = destination_root.join(format!(".{dataset_name}.tmp"));

    let export_res = (|| -> EngineResult<()> {
        fs::create_dir(&temp_root)?;
        for split in SPLITS {
            fs::create_dir_all(temp_root.join("images").join(split))?;
            fs::create_dir_all(temp_root.join("labels").join(split))?;
        }

        let mut reserved = HashSet::new();
        let mut manifest_images = Vec::with_capacity(analysis.samples.len());
        let mut source_files = BTreeSet::new();

        for sample in &analysis.samples {
            if let Some(sp) = &sample.source_path
                && !sp.is_empty()
            {
                source_files.insert(sp.clone());
            }
            let src = Path::new(&sample.path);
            let filename = safe_filename(src, &sample.sha256, &mut reserved);
            let stem = Path::new(&filename)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "image".to_string());
            let img_rel = format!("images/{}/{filename}", sample.split);
            let lbl_rel = format!("labels/{}/{stem}.txt", sample.split);
            let img_dest = temp_root.join("images").join(&sample.split).join(&filename);
            let lbl_dest = temp_root
                .join("labels")
                .join(&sample.split)
                .join(format!("{stem}.txt"));

            fs::copy(src, &img_dest)?;
            if sha256_file(&img_dest)? != sample.sha256 {
                return Err(EngineError::msg(format!(
                    "Ảnh bị sửa trong lúc xuất: {}",
                    sample.path
                )));
            }

            let mut lines = Vec::with_capacity(sample.annotations.len());
            let w = sample.width as f64;
            let h = sample.height as f64;
            for ann in &sample.annotations {
                let xc = ((ann.x_min + ann.x_max) / 2.0) / w;
                let yc = ((ann.y_min + ann.y_max) / 2.0) / h;
                let bw = (ann.x_max - ann.x_min) / w;
                let bh = (ann.y_max - ann.y_min) / h;
                lines.push(format!(
                    "{} {:.8} {:.8} {:.8} {:.8}",
                    ann.class_id, xc, yc, bw, bh
                ));
            }
            let mut label_text = lines.join("\n");
            if !lines.is_empty() {
                label_text.push('\n');
            }
            let label_bytes = label_text.as_bytes();
            fs::write(&lbl_dest, label_bytes)?;

            let ann_prov: Vec<Value> = sample
                .annotations
                .iter()
                .map(|a| {
                    json!({
                        "class_id": a.class_id,
                        "source": a.source,
                        "review_status": a.review_status,
                        "confidence": a.confidence,
                        "source_model_id": a.source_model_id,
                        "checkpoint_sha256": a.checkpoint_sha256,
                    })
                })
                .collect();

            manifest_images.push(json!({
                "source_image": sample.path,
                "exported_image": img_rel,
                "exported_label": lbl_rel,
                "sha256": sample.sha256,
                "label_sha256": sha256_bytes(label_bytes),
                "width": sample.width,
                "height": sample.height,
                "source_path": sample.source_path,
                "source_id": sample.source_id,
                "frame_index": sample.frame_index,
                "timestamp_seconds": sample.timestamp_seconds,
                "crop_rect": sample.crop_rect,
                "extraction_settings": sample.extraction_settings,
                "status": sample.status,
                "split": sample.split,
                "group_key": sample.group_key,
                "annotation_count": sample.annotations.len(),
                "annotation_provenance": ann_prov,
                "negative_candidate_provenance": sample.negative_candidate_provenance,
            }));
        }

        let class_names: Vec<String> = analysis
            .project
            .get("class_names")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        // Write Ultralytics data.yaml cleanly with integer keys under `names:`
        let mut names_map = BTreeMap::new();
        for (idx, name) in class_names.iter().enumerate() {
            names_map.insert(idx, name.clone());
        }
        #[derive(serde::Serialize)]
        struct DataYaml {
            train: &'static str,
            val: &'static str,
            test: &'static str,
            names: BTreeMap<usize, String>,
        }
        let yaml_text = serde_yaml_ng::to_string(&DataYaml {
            train: "images/train",
            val: "images/val",
            test: "images/test",
            names: names_map.clone(),
        })
        .map_err(|e| EngineError::msg(format!("Không ghi được data.yaml: {e}")))?;
        fs::write(temp_root.join("data.yaml"), yaml_text.as_bytes())?;

        let mut class_mapping_json = Map::new();
        for (idx, name) in &names_map {
            class_mapping_json.insert(idx.to_string(), json!(name));
        }

        let summary_keys = [
            "image_count",
            "included_image_count",
            "positive_image_count",
            "reviewed_negative_count",
            "unreviewed_annotation_excluded_count",
            "candidate_negative_excluded_count",
            "missing_required_excluded_count",
            "pending_ai_image_excluded_count",
            "negative_ratio_requested",
            "negative_ratio_actual",
            "negative_sample_target_count",
            "negative_samples_available_count",
            "negative_samples_excluded_count",
            "annotation_count",
            "pending_suggestion_count",
            "class_distribution",
            "exact_duplicate_count",
        ];
        let mut manifest_summary = Map::new();
        for k in summary_keys {
            if let Some(v) = analysis.summary.get(k) {
                manifest_summary.insert(k.to_string(), v.clone());
            }
        }

        let manifest = json!({
            "format": "FrameForge YOLO dataset",
            "dataset_id": dataset_id,
            "annotation_revision": project_annotation_revision(&analysis.project),
            "created_at": created_at,
            "project_id": analysis.project.get("id").cloned().unwrap_or(Value::Null),
            "project_name": analysis.project.get("name").cloned().unwrap_or(Value::Null),
            "class_mapping": Value::Object(class_mapping_json),
            "source_files": source_files.into_iter().collect::<Vec<_>>(),
            "split": {
                "algorithm": "stable-seeded-group-greedy-v1",
                "mode": analysis.config.split_mode,
                "ratios": analysis.config.ratios_json(),
                "seed": analysis.config.seed,
                "segment_seconds": analysis.config.segment_seconds,
                "negative_ratio": analysis.config.negative_ratio,
                "required_class_ids": analysis.config.required_class_ids,
                "counts": analysis.summary["split_counts"],
                "groups": analysis.summary["split_group_counts"],
                "kept_from_earlier_exports": analysis.summary["kept_split_count"],
            },
            "summary": Value::Object(manifest_summary),
            "warnings": analysis.summary["warnings"],
            "images": manifest_images,
        });
        let mut manifest_text = serde_json::to_string_pretty(&manifest)?;
        manifest_text.push('\n');
        fs::write(temp_root.join("manifest.json"), manifest_text.as_bytes())?;

        let mut conn = connect(&resolve_existing(path_value)?)?;
        ensure_export_splits(&conn)?;
        let tx = conn.transaction()?;
        if !options.keep_splits {
            tx.execute("DELETE FROM export_splits", [])?;
        }
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO export_splits(path, sha256, split) VALUES(?1, ?2, ?3)",
            )?;
            for sample in &analysis.samples {
                stmt.execute(params![sample.path, sample.sha256, sample.split])?;
            }
        }
        fs::rename(&temp_root, &final_root)?;
        tx.commit()?;
        Ok(())
    })();

    if export_res.is_err() {
        let _ = fs::remove_dir_all(&temp_root);
        export_res?;
    }

    Ok(json!({
        "dataset_id": dataset_id,
        "path": final_root.to_string_lossy(),
        "data_yaml": final_root.join("data.yaml").to_string_lossy(),
        "image_count": analysis.summary["included_image_count"],
        "split_counts": analysis.summary["split_counts"],
        "warnings": analysis.summary["warnings"],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_with_few_images_gets_enough_blocks_to_be_split() {
        let mut sizes = vec![(640, 640); 6000];
        sizes.extend(vec![(1920, 1080); 204]);
        sizes.extend(vec![(300, 200); 40]);
        let blocks = loose_blocks(&sizes, usual_block(sizes.len()));
        let count = |range: std::ops::Range<usize>| {
            blocks[range].iter().copied().collect::<HashSet<_>>().len()
        };
        assert_eq!(count(0..6000), 60);
        assert_eq!(count(6000..6204), 21);
        // Too rare to share out: it stays with its neighbours.
        assert_eq!(count(6204..6244), 1);
        assert!(blocks.is_sorted());
    }
}
