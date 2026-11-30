use std::collections::HashMap;

use crate::state::project::Annotation;

#[derive(Debug, Clone)]
pub struct AnnotationSnapshot {
    pub annotations: Vec<Annotation>,
    pub status: String,
}

#[derive(Debug, Default)]
struct ImageHistory {
    past: Vec<AnnotationSnapshot>,
    future: Vec<AnnotationSnapshot>,
}

#[derive(Debug, Default)]
pub struct AnnotationHistoryStore {
    by_path: HashMap<String, ImageHistory>,
}

const MAX_HISTORY_PER_IMAGE: usize = 64;

impl AnnotationHistoryStore {
    pub fn push(&mut self, path: &str, annotations: &[Annotation], status: &str) {
        let entry = self.by_path.entry(path.to_owned()).or_default();
        entry.past.push(AnnotationSnapshot {
            annotations: annotations.to_vec(),
            status: status.to_owned(),
        });
        if entry.past.len() > MAX_HISTORY_PER_IMAGE {
            entry.past.remove(0);
        }
        entry.future.clear();
    }

    pub fn pop_undo(
        &mut self,
        path: &str,
        current_annotations: &[Annotation],
        current_status: &str,
    ) -> Option<AnnotationSnapshot> {
        let entry = self.by_path.get_mut(path)?;
        let prev = entry.past.pop()?;
        entry.future.push(AnnotationSnapshot {
            annotations: current_annotations.to_vec(),
            status: current_status.to_owned(),
        });
        Some(prev)
    }

    pub fn pop_redo(
        &mut self,
        path: &str,
        current_annotations: &[Annotation],
        current_status: &str,
    ) -> Option<AnnotationSnapshot> {
        let entry = self.by_path.get_mut(path)?;
        let next = entry.future.pop()?;
        entry.past.push(AnnotationSnapshot {
            annotations: current_annotations.to_vec(),
            status: current_status.to_owned(),
        });
        Some(next)
    }

    pub fn can_undo(&self, path: &str) -> bool {
        self.by_path
            .get(path)
            .is_some_and(|entry| !entry.past.is_empty())
    }

    pub fn can_redo(&self, path: &str) -> bool {
        self.by_path
            .get(path)
            .is_some_and(|entry| !entry.future.is_empty())
    }

    pub fn delete_for_path(&mut self, path: &str) {
        self.by_path.remove(path);
    }

    pub fn clear_all(&mut self) {
        self.by_path.clear();
    }
}
