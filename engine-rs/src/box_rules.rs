//! One object keeps one box per class: the one with the highest confidence.

/// Two boxes of one class are the same object from this overlap on. In the 8.035 VALORANT boxes these
/// limits were tuned on, every same-class pair above them was one object labelled twice.
const SAME_CLASS_IOU: f64 = 0.3;
const SAME_CLASS_CONTAINMENT: f64 = 0.5;
/// A far smaller box inside a big one is another, more distant object rather than a duplicate.
const MIN_CONTAINED_AREA_RATIO: f64 = 0.1;
/// Boxes of different classes that cover each other this closely are one object with two classes.
/// A head inside its body stays far below it.
const ANY_CLASS_IOU: f64 = 0.7;
/// A head belongs to a body when its centre lies in this part of the body's height.
const HEAD_TOP: f64 = -0.1;
const HEAD_BOTTOM: f64 = 0.4;

#[derive(Debug, Clone, Copy)]
pub struct ObjectBox {
    pub class_id: i64,
    /// `x_min, y_min, x_max, y_max` in image pixels.
    pub bbox: [f64; 4],
    /// `None` for a box drawn by the user, which always wins over an AI box.
    pub confidence: Option<f64>,
}

fn area(b: &[f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

/// Returns intersection over union and intersection over the smaller box.
fn overlap(a: &[f64; 4], b: &[f64; 4]) -> (f64, f64) {
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = width * height;
    if inter <= 0.0 {
        return (0.0, 0.0);
    }
    let (area_a, area_b) = (area(a), area(b));
    (
        inter / (area_a + area_b - inter),
        inter / area_a.min(area_b),
    )
}

fn same_object(a: &ObjectBox, b: &ObjectBox) -> bool {
    let (iou, containment) = overlap(&a.bbox, &b.bbox);
    if a.class_id == b.class_id {
        let (area_a, area_b) = (area(&a.bbox), area(&b.bbox));
        let comparable = area_a.min(area_b) >= MIN_CONTAINED_AREA_RATIO * area_a.max(area_b);
        iou >= SAME_CLASS_IOU || (comparable && containment >= SAME_CLASS_CONTAINMENT)
    } else {
        iou >= ANY_CLASS_IOU
    }
}

fn class_named(class_names: &[String], name: &str) -> Option<i64> {
    class_names
        .iter()
        .position(|n| n.trim().eq_ignore_ascii_case(name))
        .map(|i| i as i64)
}

/// How far a head is from where the head of `body` should be, `None` when it cannot belong to it.
fn head_distance(head: &[f64; 4], body: &[f64; 4]) -> Option<f64> {
    let (width, height) = (body[2] - body[0], body[3] - body[1]);
    let x = ((head[0] + head[2]) / 2.0 - body[0]) / width;
    let y = ((head[1] + head[3]) / 2.0 - body[1]) / height;
    ((0.0..=1.0).contains(&x) && (HEAD_TOP..=HEAD_BOTTOM).contains(&y))
        .then(|| (x - 0.5).abs() + y.abs())
}

/// Marks the boxes to drop so every object keeps only its most confident box of each class.
/// Later boxes count as newer, so a box the user draws replaces the older one under it.
pub fn redundant_boxes(boxes: &[ObjectBox], class_names: &[String]) -> Vec<bool> {
    let rank = |i: usize| boxes[i].confidence.unwrap_or(f64::INFINITY);
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)).then(b.cmp(&a)));

    let mut drop = vec![false; boxes.len()];
    let mut kept: Vec<usize> = Vec::with_capacity(boxes.len());
    for &i in &order {
        if kept.iter().any(|&k| same_object(&boxes[k], &boxes[i])) {
            drop[i] = true;
        } else {
            kept.push(i);
        }
    }

    // Two heads that do not touch can still be one person, e.g. a shoulder detected as a head.
    let (Some(head), Some(body)) = (
        class_named(class_names, "head"),
        class_named(class_names, "body"),
    ) else {
        return drop;
    };
    let bodies: Vec<usize> = kept
        .iter()
        .copied()
        .filter(|&i| boxes[i].class_id == body)
        .collect();
    let mut has_head = vec![false; boxes.len()];
    for &i in kept.iter().filter(|&&i| boxes[i].class_id == head) {
        let owner = bodies
            .iter()
            .filter_map(|&b| head_distance(&boxes[i].bbox, &boxes[b].bbox).map(|d| (b, d)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(b, _)| b);
        let Some(owner) = owner else {
            continue;
        };
        // Heads the user drew apart on purpose stay; only AI boxes are second-guessed here.
        if has_head[owner] && boxes[i].confidence.is_some() {
            drop[i] = true;
        }
        has_head[owner] = true;
    }
    drop
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Vec<String> {
        ["body", "head", "tm"].map(String::from).to_vec()
    }

    fn ai(class_id: i64, bbox: [f64; 4], confidence: f64) -> ObjectBox {
        ObjectBox {
            class_id,
            bbox,
            confidence: Some(confidence),
        }
    }

    fn manual(class_id: i64, bbox: [f64; 4]) -> ObjectBox {
        ObjectBox {
            class_id,
            bbox,
            confidence: None,
        }
    }

    #[test]
    fn only_the_most_confident_head_of_an_object_stays() {
        // Boxes taken from real VALORANT labels that had two heads on one person.
        let overlapping = [
            ai(0, [274.0, 321.0, 299.0, 368.0], 0.85),
            ai(1, [283.0, 320.0, 294.0, 333.0], 0.44),
            ai(1, [280.0, 322.0, 291.0, 334.0], 0.62),
        ];
        assert_eq!(
            redundant_boxes(&overlapping, &names()),
            [false, true, false]
        );
        let shoulder = [
            ai(0, [316.0, 292.0, 343.0, 340.0], 0.82),
            ai(1, [327.0, 292.0, 337.0, 303.0], 0.87),
            ai(1, [315.0, 299.0, 321.0, 307.0], 0.42),
        ];
        assert_eq!(redundant_boxes(&shoulder, &names()), [false, false, true]);
        let hair_buns = [
            ai(0, [317.0, 328.0, 344.0, 366.0], 0.64),
            ai(1, [319.0, 329.0, 327.0, 339.0], 0.37),
            ai(1, [329.0, 328.0, 336.0, 337.0], 0.51),
        ];
        assert_eq!(redundant_boxes(&hair_buns, &names()), [false, true, false]);
        let torso_as_head = [
            ai(1, [296.0, 308.0, 314.0, 328.0], 0.4),
            ai(1, [302.0, 305.0, 308.0, 312.0], 0.6),
        ];
        assert_eq!(redundant_boxes(&torso_as_head, &names()), [true, false]);
    }

    #[test]
    fn different_people_keep_their_own_head_and_body() {
        let near_and_far = [
            ai(0, [100.0, 100.0, 200.0, 300.0], 0.9),
            ai(1, [135.0, 105.0, 165.0, 140.0], 0.9),
            // A distant enemy between the legs of the near one.
            ai(0, [150.0, 240.0, 160.0, 262.0], 0.5),
            ai(1, [153.0, 241.0, 157.0, 246.0], 0.5),
        ];
        assert_eq!(redundant_boxes(&near_and_far, &names()), [false; 4]);
        let side_by_side = [
            ai(0, [312.0, 172.0, 367.0, 273.0], 0.9),
            ai(0, [286.0, 219.0, 316.0, 277.0], 0.8),
            ai(1, [330.0, 174.0, 345.0, 192.0], 0.9),
            ai(1, [296.0, 221.0, 305.0, 231.0], 0.8),
        ];
        assert_eq!(redundant_boxes(&side_by_side, &names()), [false; 4]);
    }

    #[test]
    fn one_object_does_not_keep_two_classes() {
        let boxes = [
            ai(0, [10.0, 10.0, 50.0, 90.0], 0.6),
            ai(2, [11.0, 10.0, 50.0, 91.0], 0.8),
        ];
        assert_eq!(redundant_boxes(&boxes, &names()), [true, false]);
    }

    #[test]
    fn a_new_manual_box_replaces_the_one_under_it_and_beats_ai() {
        let boxes = [
            ai(1, [10.0, 10.0, 20.0, 20.0], 0.99),
            manual(1, [11.0, 10.0, 21.0, 20.0]),
            manual(1, [10.0, 11.0, 20.0, 21.0]),
        ];
        assert_eq!(redundant_boxes(&boxes, &names()), [true, true, false]);
        let apart = [
            ai(0, [0.0, 0.0, 100.0, 200.0], 0.9),
            manual(1, [10.0, 10.0, 30.0, 30.0]),
            manual(1, [60.0, 10.0, 80.0, 30.0]),
        ];
        assert_eq!(redundant_boxes(&apart, &names()), [false; 3]);
    }
}
