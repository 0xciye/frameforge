use egui::Color32;

use crate::state::project::Annotation;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeHandle {
    N,
    Ne,
    E,
    Se,
    S,
    Sw,
    W,
    Nw,
}

impl ResizeHandle {
    pub fn has_w(self) -> bool {
        matches!(self, Self::W | Self::Nw | Self::Sw)
    }
    pub fn has_e(self) -> bool {
        matches!(self, Self::E | Self::Ne | Self::Se)
    }
    pub fn has_n(self) -> bool {
        matches!(self, Self::N | Self::Nw | Self::Ne)
    }
    pub fn has_s(self) -> bool {
        matches!(self, Self::S | Self::Sw | Self::Se)
    }

    pub fn cursor_icon(self) -> egui::CursorIcon {
        match self {
            Self::N | Self::S => egui::CursorIcon::ResizeVertical,
            Self::E | Self::W => egui::CursorIcon::ResizeHorizontal,
            Self::Nw | Self::Se => egui::CursorIcon::ResizeNwSe,
            Self::Ne | Self::Sw => egui::CursorIcon::ResizeNeSw,
        }
    }
}

pub fn clamp_f64(value: f64, min: f64, max: f64) -> f64 {
    value.clamp(min, max)
}

/// Boxes under a point, smallest area first, so nested boxes stay reachable.
pub fn boxes_at<'a>(
    annotations: &'a [Annotation],
    point: Point,
    tolerance: f64,
) -> Vec<&'a Annotation> {
    let mut hits: Vec<&'a Annotation> = annotations
        .iter()
        .filter(|a| {
            a.review_status != "rejected"
                && point.x >= a.x_min - tolerance
                && point.x <= a.x_max + tolerance
                && point.y >= a.y_min - tolerance
                && point.y <= a.y_max + tolerance
        })
        .collect();
    hits.sort_by(|left, right| {
        let la = (left.x_max - left.x_min) * (left.y_max - left.y_min);
        let ra = (right.x_max - right.x_min) * (right.y_max - right.y_min);
        la.total_cmp(&ra)
    });
    hits
}

pub fn move_box(
    box_item: &Annotation,
    start: Point,
    current: Point,
    width: f64,
    height: f64,
) -> Annotation {
    let box_w = box_item.x_max - box_item.x_min;
    let box_h = box_item.y_max - box_item.y_min;
    let x_min = clamp_f64(
        box_item.x_min + current.x - start.x,
        0.0,
        (width - box_w).max(0.0),
    );
    let y_min = clamp_f64(
        box_item.y_min + current.y - start.y,
        0.0,
        (height - box_h).max(0.0),
    );
    let mut next = box_item.clone();
    next.x_min = x_min;
    next.y_min = y_min;
    next.x_max = x_min + box_w;
    next.y_max = y_min + box_h;
    next
}

pub fn resize_box(
    box_item: &Annotation,
    handle: ResizeHandle,
    point: Point,
    width: f64,
    height: f64,
) -> Annotation {
    let mut next = box_item.clone();
    if handle.has_w() {
        next.x_min = clamp_f64(point.x, 0.0, (box_item.x_max - 1.0).max(0.0));
    }
    if handle.has_e() {
        next.x_max = clamp_f64(point.x, (box_item.x_min + 1.0).min(width), width);
    }
    if handle.has_n() {
        next.y_min = clamp_f64(point.y, 0.0, (box_item.y_max - 1.0).max(0.0));
    }
    if handle.has_s() {
        next.y_max = clamp_f64(point.y, (box_item.y_min + 1.0).min(height), height);
    }
    next
}

pub fn class_name_for(class_names: &[String], class_id: usize) -> String {
    let raw = class_names.get(class_id).map(String::as_str).unwrap_or("");
    if raw.is_empty() {
        return format!("Lớp {class_id}");
    }
    display_class_name(raw)
}

/// A class name as every screen shows it: first letter upper case, the rest as saved.
pub fn display_class_name(raw: &str) -> String {
    let mut chars = raw.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(raw.len());
    out.extend(first.to_uppercase());
    out.push_str(chars.as_str());
    out
}

pub fn class_color(class_id: usize) -> Color32 {
    let h = (213.0 + 137.5 * (class_id as f32)) % 360.0;
    hsl_to_color32(h, 0.75, 0.70)
}

fn hsl_to_color32(h: f32, s: f32, l: f32) -> Color32 {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c * 0.5;
    let (r1, g1, b1) = match h {
        h if h < 60.0 => (c, x, 0.0),
        h if h < 120.0 => (x, c, 0.0),
        h if h < 180.0 => (0.0, c, x),
        h if h < 240.0 => (0.0, x, c),
        h if h < 300.0 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color32::from_rgb(
        ((r1 + m) * 255.0).round() as u8,
        ((g1 + m) * 255.0).round() as u8,
        ((b1 + m) * 255.0).round() as u8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_box(id: &str, x_min: f64, y_min: f64, x_max: f64, y_max: f64) -> Annotation {
        Annotation {
            id: id.to_owned(),
            class_id: 0,
            x_min,
            y_min,
            x_max,
            y_max,
            confidence: None,
            source: "manual".to_owned(),
            review_status: "reviewed".to_owned(),
            source_model_id: None,
            checkpoint_sha256: None,
        }
    }

    #[test]
    fn clamp_keeps_values_within_bounds() {
        assert_eq!(clamp_f64(5.0, 0.0, 10.0), 5.0);
        assert_eq!(clamp_f64(-3.0, 0.0, 10.0), 0.0);
        assert_eq!(clamp_f64(25.0, 0.0, 10.0), 10.0);
    }

    #[test]
    fn boxes_at_orders_overlapping_hits_smallest_area_first() {
        let outer = mk_box("body", 10.0, 10.0, 110.0, 210.0);
        let inner = mk_box("head", 40.0, 20.0, 70.0, 50.0);
        let outside = mk_box("far", 200.0, 200.0, 240.0, 240.0);
        let list = [outer, inner, outside];
        let hits = boxes_at(&list, Point { x: 50.0, y: 30.0 }, 0.0);
        let ids: Vec<&str> = hits.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(ids, vec!["head", "body"]);
    }

    #[test]
    fn boxes_at_includes_tolerance() {
        let inner = [mk_box("head", 40.0, 20.0, 70.0, 50.0)];
        let hits = boxes_at(&inner, Point { x: 38.5, y: 20.0 }, 2.0);
        assert_eq!(hits.len(), 1);
        assert!(boxes_at(&inner, Point { x: 37.0, y: 20.0 }, 2.0).is_empty());
    }

    #[test]
    fn move_box_translates_and_clamps_without_shrinking() {
        let b = mk_box("b1", 20.0, 30.0, 70.0, 90.0);
        let moved = move_box(
            &b,
            Point { x: 25.0, y: 35.0 },
            Point { x: 45.0, y: 50.0 },
            200.0,
            200.0,
        );
        assert_eq!(
            (moved.x_min, moved.y_min, moved.x_max, moved.y_max),
            (40.0, 45.0, 90.0, 105.0)
        );

        let right = move_box(
            &b,
            Point { x: 0.0, y: 0.0 },
            Point { x: 500.0, y: 500.0 },
            100.0,
            120.0,
        );
        assert_eq!(
            (right.x_min, right.y_min, right.x_max, right.y_max),
            (50.0, 60.0, 100.0, 120.0)
        );

        let left = move_box(
            &b,
            Point { x: 50.0, y: 50.0 },
            Point {
                x: -100.0,
                y: -100.0,
            },
            100.0,
            120.0,
        );
        assert_eq!(
            (left.x_min, left.y_min, left.x_max, left.y_max),
            (0.0, 0.0, 50.0, 60.0)
        );
    }

    #[test]
    fn resize_box_keeps_at_least_1px_within_bounds() {
        let b = mk_box("b1", 20.0, 30.0, 70.0, 90.0);
        let nw = resize_box(
            &b,
            ResizeHandle::Nw,
            Point { x: 10.0, y: 15.0 },
            200.0,
            200.0,
        );
        assert_eq!(
            (nw.x_min, nw.y_min, nw.x_max, nw.y_max),
            (10.0, 15.0, 70.0, 90.0)
        );

        let se = resize_box(
            &b,
            ResizeHandle::Se,
            Point { x: 500.0, y: 500.0 },
            100.0,
            120.0,
        );
        assert_eq!(
            (se.x_min, se.y_min, se.x_max, se.y_max),
            (20.0, 30.0, 100.0, 120.0)
        );

        assert_eq!(
            resize_box(
                &b,
                ResizeHandle::W,
                Point { x: 99.0, y: 50.0 },
                200.0,
                200.0
            )
            .x_min,
            69.0
        );
        assert_eq!(
            resize_box(&b, ResizeHandle::E, Point { x: 5.0, y: 50.0 }, 200.0, 200.0).x_max,
            21.0
        );
        assert_eq!(
            resize_box(
                &b,
                ResizeHandle::N,
                Point { x: 40.0, y: 99.0 },
                200.0,
                200.0
            )
            .y_min,
            89.0
        );
        assert_eq!(
            resize_box(
                &b,
                ResizeHandle::S,
                Point { x: 40.0, y: 10.0 },
                200.0,
                200.0
            )
            .y_max,
            31.0
        );
    }
}
