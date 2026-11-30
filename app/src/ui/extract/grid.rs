#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridTileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Mirrors engine `media::axis_starts` pixel-for-pixel so the preview grid matches extracted tiles.
pub fn axis_starts(source: u32, window_size: u32, overlap: f64) -> Vec<u32> {
    if source <= window_size {
        return vec![0];
    }
    let clamped = if overlap.is_finite() {
        overlap.clamp(0.0, 0.9)
    } else {
        0.0
    };
    let stride = (((window_size as f64) * (1.0 - clamped)).trunc() as u32).max(1);
    let mut starts = Vec::new();
    let limit = source - window_size;
    let mut pos = 0;
    while pos <= limit {
        starts.push(pos);
        pos = pos.saturating_add(stride);
    }
    if starts.last().copied() != Some(limit) {
        starts.push(limit);
    }
    starts
}

pub fn grid_crop_rects(
    source_width: u32,
    source_height: u32,
    tile_width: u32,
    tile_height: u32,
    overlap_x: f64,
    overlap_y: f64,
) -> Vec<GridTileRect> {
    if source_width == 0 || source_height == 0 || tile_width == 0 || tile_height == 0 {
        return Vec::new();
    }
    let xs = axis_starts(source_width, tile_width, overlap_x);
    let ys = axis_starts(source_height, tile_height, overlap_y);
    let clipped_w = source_width.min(tile_width);
    let clipped_h = source_height.min(tile_height);
    let mut rects = Vec::with_capacity(xs.len() * ys.len());
    for y in ys {
        for &x in &xs {
            rects.push(GridTileRect {
                x,
                y,
                width: clipped_w,
                height: clipped_h,
            });
        }
    }
    rects
}

/// Shortens a filesystem path from the middle while preserving the root prefix and trailing names.
pub fn shorten_middle_path(path: &str, max_length: usize) -> String {
    if path.chars().count() <= max_length {
        return path.to_owned();
    }
    let sep = if path.contains('\\') { "\\" } else { "/" };
    let parts: Vec<&str> = path.split(['\\', '/']).filter(|s| !s.is_empty()).collect();

    let bytes = path.as_bytes();
    let root = if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        &path[..3]
    } else if path.starts_with('/') {
        "/"
    } else {
        ""
    };

    if parts.len() >= 3 {
        let tail2 = format!("{}{sep}{}", parts[parts.len() - 2], parts[parts.len() - 1]);
        let prefix = if root.is_empty() {
            format!("…{sep}")
        } else {
            format!("{root}…{sep}")
        };
        if prefix.chars().count() + tail2.chars().count() <= max_length {
            return format!("{prefix}{tail2}");
        }
    }
    if parts.len() >= 2 {
        let tail1 = parts[parts.len() - 1];
        let prefix = if root.is_empty() {
            format!("…{sep}")
        } else {
            format!("{root}…{sep}")
        };
        if prefix.chars().count() + tail1.chars().count() <= max_length {
            return format!("{prefix}{tail1}");
        }
    }
    shorten_middle_text(path, max_length)
}

/// Shortens a single filename or label from the middle so its suffix/index remains visible.
pub fn shorten_middle_text(text: &str, max_length: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_length {
        return text.to_owned();
    }
    if max_length <= 3 {
        return chars[..max_length].iter().collect();
    }
    let tail_len = (((max_length - 1) as f64 * 0.55).floor() as usize).max(4);
    let head_len = (max_length - 1).saturating_sub(tail_len).max(1);
    let mut out = String::with_capacity(max_length + 4);
    out.extend(&chars[..head_len]);
    out.push('…');
    out.extend(&chars[chars.len() - tail_len..]);
    out
}

pub fn format_time(seconds: Option<f64>) -> String {
    let Some(secs) = seconds.filter(|s| s.is_finite()) else {
        return "--:--".to_owned();
    };
    let safe = secs.max(0.0).floor() as u64;
    let hours = safe / 3600;
    let minutes = (safe % 3600) / 60;
    let rest = safe % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{rest:02}")
    } else {
        format!("{minutes}:{rest:02}")
    }
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 * 1024 {
        let kb = ((bytes as f64) / 1024.0).round().max(1.0) as u64;
        format!("{kb} KB")
    } else {
        format!("{:.1} MB", (bytes as f64) / (1024.0 * 1024.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_starts_returns_zero_when_source_fits_window() {
        assert_eq!(axis_starts(320, 640, 0.2), vec![0]);
        assert_eq!(axis_starts(640, 640, 0.2), vec![0]);
    }

    #[test]
    fn axis_starts_matches_engine_stride_and_final_tile() {
        assert_eq!(axis_starts(1920, 640, 0.2), vec![0, 512, 1024, 1280]);
        assert_eq!(axis_starts(1080, 640, 0.2), vec![0, 440]);
    }

    #[test]
    fn grid_crop_rects_produces_row_major_tiles() {
        let tiles = grid_crop_rects(1920, 1080, 640, 640, 0.2, 0.2);
        assert_eq!(tiles.len(), 8);
        assert_eq!(
            tiles[0],
            GridTileRect {
                x: 0,
                y: 0,
                width: 640,
                height: 640
            }
        );
        assert_eq!(
            tiles[7],
            GridTileRect {
                x: 1280,
                y: 440,
                width: 640,
                height: 640
            }
        );
    }

    #[test]
    fn shorten_middle_path_preserves_windows_prefix_and_tail() {
        assert_eq!(
            shorten_middle_path(r"C:\datasets\out", 42),
            r"C:\datasets\out"
        );
        assert_eq!(
            shorten_middle_path(
                r"C:\Users\CiyE\Documents\projects\frameforge\exports\dataset_v1",
                36
            ),
            "C:\\…\\exports\\dataset_v1"
        );
        assert_eq!(
            shorten_middle_path(
                r"C:\Users\CiyE\very_long_intermediate_folder_name\final_out",
                24
            ),
            "C:\\…\\final_out"
        );
        assert_eq!(
            shorten_middle_path("/Users/alice/Documents/frameforge/datasets/run_01", 30),
            "/…/datasets/run_01"
        );
        let single = shorten_middle_path(
            r"C:\a_single_extremely_long_folder_name_that_exceeds_limit",
            24,
        );
        assert!(single.chars().count() <= 24);
        assert!(single.contains('…'));
        assert!(single.ends_with("limit"));
    }

    #[test]
    fn shorten_middle_text_keeps_trailing_frame_index() {
        let name = "train_crop_20260728_201224_932_000088.png";
        let shortened = shorten_middle_text(name, 26);
        assert!(shortened.chars().count() <= 26);
        assert!(shortened.starts_with("train_crop"));
        assert!(shortened.ends_with("000088.png"));
    }
}
