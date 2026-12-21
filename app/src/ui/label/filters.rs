use std::collections::HashMap;

use crate::state::keymap::Keymap;
use crate::state::project::ProjectImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageFilter {
    #[default]
    All,
    Todo,
    Reviewed,
    PendingAi,
    EmptyPending,
    Class(usize),
}

impl ImageFilter {
    /// Filter names of the command line; any other word is a class.
    pub fn parse(name: &str, class_names: &[String]) -> Option<Self> {
        Some(match name {
            "all" => Self::All,
            "todo" => Self::Todo,
            "reviewed" => Self::Reviewed,
            "pending" => Self::PendingAi,
            "empty" => Self::EmptyPending,
            class => Self::Class(class_names.iter().position(|known| known == class)?),
        })
    }
}

pub fn matches_filter(image: &ProjectImage, filter: ImageFilter) -> bool {
    match filter {
        ImageFilter::All => true,
        ImageFilter::Todo => image.status != "reviewed",
        ImageFilter::Reviewed => image.status == "reviewed",
        ImageFilter::PendingAi => image.has_pending_ai(),
        ImageFilter::EmptyPending => image.has_pending_negative(),
        ImageFilter::Class(class_id) => image
            .annotations
            .iter()
            .any(|a| a.review_status != "rejected" && a.class_id == class_id),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoxCount {
    #[default]
    Any,
    None,
    One,
    Many,
}

impl BoxCount {
    pub const ALL: [Self; 4] = [Self::Any, Self::None, Self::One, Self::Many];

    pub fn label(self) -> &'static str {
        match self {
            Self::Any => "Tất cả",
            Self::None => "Không có box",
            Self::One => "Một box",
            Self::Many => "Từ hai box",
        }
    }

    fn matches(self, count: usize) -> bool {
        match self {
            Self::Any => true,
            Self::None => count == 0,
            Self::One => count == 1,
            Self::Many => count > 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SortOrder {
    #[default]
    Folder,
    /// The image with the AI's least certain box first; images without AI boxes last.
    LeastCertain,
    /// The blurriest first; images of unknown sharpness last.
    LeastSharp,
}

impl SortOrder {
    pub const ALL: [Self; 3] = [Self::Folder, Self::LeastCertain, Self::LeastSharp];

    pub fn label(self) -> &'static str {
        match self {
            Self::Folder => "Theo tên",
            Self::LeastCertain => "AI chưa chắc trước",
            Self::LeastSharp => "Ảnh mờ trước",
        }
    }
}

/// Everything that decides which images are listed, and in what order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImageQuery {
    pub status: ImageFilter,
    pub search: String,
    pub class_id: Option<usize>,
    /// Path of the video the image was cut from.
    pub source: Option<String>,
    pub box_count: BoxCount,
    /// Has an AI box less certain than this many percent.
    pub confidence_below: Option<u32>,
    pub sort: SortOrder,
}

impl ImageQuery {
    pub fn status(status: ImageFilter) -> Self {
        Self {
            status,
            ..Self::default()
        }
    }

    pub fn matches(&self, image: &ProjectImage) -> bool {
        let ai_below = |percent: u32| {
            image.annotations.iter().any(|a| {
                a.review_status != "rejected"
                    && a.source == "ai"
                    && a.confidence.is_some_and(|c| c * 100.0 < percent as f64)
            })
        };
        matches_filter(image, self.status)
            && self
                .class_id
                .is_none_or(|id| matches_filter(image, ImageFilter::Class(id)))
            && self
                .source
                .as_deref()
                .is_none_or(|source| image.video_source() == Some(source))
            && self.box_count.matches(image.active_box_count())
            && self.confidence_below.is_none_or(ai_below)
    }

    /// Whether anything besides the search hides images.
    pub fn is_filtered(&self) -> bool {
        [
            self.status != ImageFilter::All,
            self.class_id.is_some(),
            self.source.is_some(),
            self.box_count != BoxCount::Any,
            self.confidence_below.is_some(),
            self.sort != SortOrder::Folder,
        ]
        .into_iter()
        .any(|on| on)
    }

    /// Back to every image; the search text stays.
    pub fn clear_filters(&mut self) {
        *self = Self {
            search: std::mem::take(&mut self.search),
            ..Self::default()
        };
    }

    /// Whether editing labels can change which images are listed.
    pub fn depends_on_labels(&self) -> bool {
        self.status != ImageFilter::All
            || self.class_id.is_some()
            || self.box_count != BoxCount::Any
            || self.confidence_below.is_some()
    }

    fn sort(&self, images: &[ProjectImage], indices: &mut [usize]) {
        let rank = |image: &ProjectImage| -> f64 {
            let value = match self.sort {
                SortOrder::Folder => None,
                // Rejected boxes count too, or rejecting one would move the image being reviewed.
                SortOrder::LeastCertain => image
                    .annotations
                    .iter()
                    .filter(|a| a.source == "ai")
                    .filter_map(|a| a.confidence)
                    .min_by(f64::total_cmp),
                SortOrder::LeastSharp => image.sharpness_score,
            };
            value.unwrap_or(f64::INFINITY)
        };
        if self.sort != SortOrder::Folder {
            indices.sort_by_cached_key(|&i| OrderedRank(rank(&images[i])));
        }
    }
}

struct OrderedRank(f64);

impl PartialEq for OrderedRank {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for OrderedRank {}
impl PartialOrd for OrderedRank {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrderedRank {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Parses `#123` jump queries into a 0-based index, or returns `None` for normal filename searches.
pub fn parse_image_jump_index(query: &str) -> Option<usize> {
    let trimmed = query.trim();
    let rest = trimmed.strip_prefix('#')?.trim_start();
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let one_based = rest.parse::<usize>().ok()?;
    one_based.checked_sub(1)
}

/// Linear O(n) image filter returning indices into `images` without cloning image structs.
pub fn filter_image_indices(images: &[ProjectImage], query: &ImageQuery) -> Vec<usize> {
    let trimmed = query.search.trim();
    if let Some(jump_idx) = parse_image_jump_index(trimmed) {
        return match images.get(jump_idx) {
            Some(img) if query.matches(img) => vec![jump_idx],
            _ => Vec::new(),
        };
    }

    let needle = trimmed.to_lowercase();
    let mut out = Vec::new();
    for (idx, img) in images.iter().enumerate() {
        if !query.matches(img) {
            continue;
        }
        if !needle.is_empty() && !img.file_name().to_lowercase().contains(&needle) {
            continue;
        }
        out.push(idx);
    }
    query.sort(images, &mut out);
    out
}

/// Class shortcuts: `1`–`9` by class ID order, plus unique first Unicode letter excluding active keymap keys.
pub fn class_shortcuts(class_names: &[String], keymap: &Keymap) -> HashMap<char, usize> {
    let reserved = keymap.reserved_class_chars();
    let mut keys = HashMap::new();
    for (class_id, _) in class_names.iter().take(9).enumerate() {
        if let Some(digit) = char::from_digit((class_id + 1) as u32, 10)
            && !reserved.contains(&digit)
        {
            keys.insert(digit, class_id);
        }
    }
    let mut by_letter: HashMap<char, Vec<usize>> = HashMap::new();
    for (class_id, name) in class_names.iter().enumerate() {
        if let Some(ch) = name.trim().chars().next()
            && let Some(lower) = ch.to_lowercase().next()
            && lower.is_alphabetic()
        {
            by_letter.entry(lower).or_default().push(class_id);
        }
    }
    for (letter, ids) in by_letter {
        if ids.len() == 1 && !reserved.contains(&letter) {
            keys.insert(letter, ids[0]);
        }
    }
    keys
}

pub fn shortcut_badge_for_class(shortcuts: &HashMap<char, usize>, class_id: usize) -> String {
    let mut labels: Vec<String> = shortcuts
        .iter()
        .filter(|(_, id)| **id == class_id)
        .map(|(ch, _)| ch.to_uppercase().to_string())
        .collect();
    labels.sort();
    labels.join(" / ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::project::{Annotation, NegativeCandidate};

    fn mk_img(path: &str, status: &str) -> ProjectImage {
        ProjectImage {
            path: path.to_owned(),
            source_path: None,
            source_id: None,
            frame_index: None,
            timestamp_seconds: None,
            crop_rect: None,
            sharpness_score: None,
            extraction_settings: None,
            width: 640,
            height: 640,
            status: status.to_owned(),
            annotations: Vec::new(),
            negative_candidates: Vec::new(),
            inference_attempts: Vec::new(),
        }
    }

    #[test]
    fn class_shortcuts_assign_digits_and_unique_letters_excluding_reserved() {
        let names: Vec<String> = [
            "head", "body", "arm", "drone", "neck", "van", "wheel", "eye", "person",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let km = Keymap::default();
        let sc = class_shortcuts(&names, &km);
        assert_eq!(sc.get(&'1'), Some(&0));
        assert_eq!(sc.get(&'2'), Some(&1));
        assert_eq!(sc.get(&'b'), Some(&1));
        assert_eq!(sc.get(&'p'), Some(&8));
        for r in ['a', 'd', 'n', 'v', 'w', 'h'] {
            assert!(!sc.contains_key(&r), "Reserved key {r} must not bind");
        }
    }

    #[test]
    fn class_shortcuts_skip_ambiguous_letters_and_cap_digits_at_9() {
        let names: Vec<String> = [
            "car", "cat", "bus", "c4", "c5", "c6", "c7", "c8", "c9", "zebra",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let sc = class_shortcuts(&names, &Keymap::default());
        assert!(!sc.contains_key(&'c'));
        assert_eq!(sc.get(&'b'), Some(&2));
        assert_eq!(sc.get(&'z'), Some(&9));
        assert_eq!(sc.get(&'9'), Some(&8));
    }

    #[test]
    fn matches_filter_separates_pending_ai_from_empty_pending() {
        let mut reviewed = mk_img("a.png", "reviewed");
        reviewed.annotations.push(Annotation {
            id: "1".into(),
            class_id: 0,
            x_min: 1.0,
            y_min: 1.0,
            x_max: 10.0,
            y_max: 10.0,
            confidence: None,
            source: "manual".into(),
            review_status: "reviewed".into(),
            source_model_id: None,
            checkpoint_sha256: None,
        });
        reviewed.annotations.push(Annotation {
            id: "2".into(),
            class_id: 1,
            x_min: 1.0,
            y_min: 1.0,
            x_max: 10.0,
            y_max: 10.0,
            confidence: Some(0.8),
            source: "ai".into(),
            review_status: "rejected".into(),
            source_model_id: None,
            checkpoint_sha256: None,
        });
        assert!(matches_filter(&reviewed, ImageFilter::Reviewed));
        assert!(!matches_filter(&reviewed, ImageFilter::Todo));
        assert!(matches_filter(&reviewed, ImageFilter::Class(0)));
        assert!(!matches_filter(&reviewed, ImageFilter::Class(1)));

        let mut pending_ai = mk_img("b.png", "ready");
        pending_ai.annotations.push(Annotation {
            id: "3".into(),
            class_id: 1,
            x_min: 1.0,
            y_min: 1.0,
            x_max: 10.0,
            y_max: 10.0,
            confidence: Some(0.9),
            source: "ai".into(),
            review_status: "needs_review".into(),
            source_model_id: None,
            checkpoint_sha256: None,
        });
        assert!(matches_filter(&pending_ai, ImageFilter::PendingAi));
        assert!(!matches_filter(&pending_ai, ImageFilter::EmptyPending));

        let mut pending_neg = mk_img("c.png", "ready");
        pending_neg.negative_candidates.push(NegativeCandidate {
            id: "n1".into(),
            source_model_id: "m1".into(),
            checkpoint_sha256: "abc".into(),
            image_fingerprint: "fp".into(),
            review_status: "needs_review".into(),
            created_at: "2026-11-30".into(),
            reviewed_at: None,
        });
        assert!(!matches_filter(&pending_neg, ImageFilter::PendingAi));
        assert!(matches_filter(&pending_neg, ImageFilter::EmptyPending));
    }

    #[test]
    fn filter_and_jump_index_work_linearly_across_100k_images() {
        assert_eq!(parse_image_jump_index("#1"), Some(0));
        assert_eq!(parse_image_jump_index(" #123 "), Some(122));
        assert_eq!(parse_image_jump_index("#0"), None);
        assert_eq!(parse_image_jump_index("frame_123"), None);

        let searching = |status, text: &str| ImageQuery {
            search: text.to_owned(),
            ..ImageQuery::status(status)
        };
        let images: Vec<ProjectImage> = (0..100_000)
            .map(|i| {
                mk_img(
                    &format!(r"C:\dataset\train_crop_20260728_{:06}.png", i + 1),
                    if i % 2 == 0 { "reviewed" } else { "ready" },
                )
            })
            .collect();

        let jumped = filter_image_indices(&images, &searching(ImageFilter::All, "#98765"));
        assert_eq!(jumped, vec![98_764]);

        let searched = filter_image_indices(&images, &searching(ImageFilter::Todo, "05432"));
        assert_eq!(searched.len(), 6);
        assert!(searched.iter().all(|&i| images[i].status == "ready"));
    }

    #[test]
    fn extra_filters_combine_and_sorting_survives_a_review() {
        let ai = |confidence: f64| Annotation {
            id: confidence.to_string(),
            class_id: 1,
            x_min: 1.0,
            y_min: 1.0,
            x_max: 10.0,
            y_max: 10.0,
            confidence: Some(confidence),
            source: "ai".into(),
            review_status: "needs_review".into(),
            source_model_id: None,
            checkpoint_sha256: None,
        };
        let mut images: Vec<ProjectImage> = ["a.png", "b.png", "c.png"]
            .iter()
            .map(|name| mk_img(name, "ready"))
            .collect();
        images[0].annotations = vec![ai(0.9)];
        images[1].annotations = vec![ai(0.4), ai(0.8)];
        for (image, source) in images.iter_mut().zip(["x.mp4", "y.mp4", "y.mp4"]) {
            image.source_path = Some(source.to_owned());
        }
        let found =
            |query: &ImageQuery, images: &[ProjectImage]| filter_image_indices(images, query);
        let mut query = ImageQuery {
            source: Some("y.mp4".to_owned()),
            class_id: Some(1),
            confidence_below: Some(50),
            box_count: BoxCount::Many,
            ..ImageQuery::default()
        };
        assert_eq!(found(&query, &images), [1]);
        assert!(query.is_filtered());
        query.clear_filters();
        assert!(!query.is_filtered());
        assert_eq!(found(&query, &images), [0, 1, 2]);

        query.sort = SortOrder::LeastCertain;
        assert_eq!(found(&query, &images), [1, 0, 2]);
        for a in &mut images[1].annotations {
            a.review_status = "rejected".into();
        }
        assert_eq!(found(&query, &images), [1, 0, 2]);
        query.box_count = BoxCount::None;
        assert_eq!(found(&query, &images), [1, 2]);
    }
}
