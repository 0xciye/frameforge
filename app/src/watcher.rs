use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use frameforge_engine::media::{is_image_ext, is_video_ext};
use frameforge_engine::workspace::STATE_DIR;
use notify::event::{EventKind, ModifyKind};
use notify::{RecommendedWatcher, RecursiveMode, Watcher};

/// Files being pasted keep firing events; wait until they settle, but not forever.
const SETTLE: Duration = Duration::from_millis(700);
const MAX_WAIT: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Default)]
struct Pending {
    first: Option<Instant>,
    last: Option<Instant>,
    media: bool,
    labels: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FolderChange {
    Media,
    LabelsOnly,
}

/// Reports changes made to the open folder by Explorer or other tools.
pub struct FolderWatcher {
    _watcher: RecommendedWatcher,
    pending: Arc<Mutex<Pending>>,
}

impl FolderWatcher {
    pub fn new(
        folder: &Path,
        repaint: impl Fn(Duration) + Send + 'static,
    ) -> Result<Self, notify::Error> {
        let pending = Arc::new(Mutex::new(Pending::default()));
        let shared = Arc::clone(&pending);
        let mut watcher = notify::recommended_watcher(move |event| {
            let (media, labels) = match event {
                Ok(event) => classify(&event),
                // Events were dropped (buffer overflow): look at the whole folder.
                Err(_) => (true, true),
            };
            if !media && !labels {
                return;
            }
            let now = Instant::now();
            let mut p = shared.lock().unwrap_or_else(PoisonError::into_inner);
            p.first.get_or_insert(now);
            p.last = Some(now);
            p.media |= media;
            p.labels |= labels;
            drop(p);
            repaint(SETTLE);
        })?;
        watcher.watch(folder, RecursiveMode::Recursive)?;
        Ok(Self {
            _watcher: watcher,
            pending,
        })
    }

    /// The change to act on now, or how long to wait for files still being written.
    pub fn poll(&self) -> Result<Option<FolderChange>, Duration> {
        let mut p = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let (Some(first), Some(last)) = (p.first, p.last) else {
            return Ok(None);
        };
        let quiet = last.elapsed();
        if quiet < SETTLE && first.elapsed() < MAX_WAIT {
            return Err(SETTLE - quiet);
        }
        let change = if p.media {
            FolderChange::Media
        } else {
            FolderChange::LabelsOnly
        };
        *p = Pending::default();
        Ok(Some(change))
    }
}

fn classify(event: &notify::Event) -> (bool, bool) {
    if event.need_rescan() {
        return (true, true);
    }
    let (mut media, mut labels) = (false, false);
    let content_only = match event.kind {
        EventKind::Access(_) => return (false, false),
        EventKind::Modify(ModifyKind::Name(_)) => false,
        EventKind::Modify(_) => true,
        _ => false,
    };
    for path in &event.paths {
        let hidden = path.components().any(|c| {
            let name = c.as_os_str();
            name.eq_ignore_ascii_case(STATE_DIR)
        });
        if hidden {
            continue;
        }
        if is_image_ext(path) || is_video_ext(path) {
            media = true;
        } else if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            labels = true;
        } else if path.extension().is_none() && !content_only {
            // A folder was added, renamed or removed; its files may not be reported one by one.
            media = true;
        }
    }
    (media, labels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(watcher: &FolderWatcher) -> Option<FolderChange> {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(10) {
            if let Ok(Some(change)) = watcher.poll() {
                return Some(change);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        None
    }

    #[test]
    fn pasted_images_are_reported_and_database_writes_are_not() {
        let dir = tempfile::TempDir::new().unwrap();
        let state = dir.path().join(STATE_DIR);
        std::fs::create_dir(&state).unwrap();
        let watcher = FolderWatcher::new(dir.path(), |_| {}).unwrap();

        std::fs::write(state.join("project.ffproj"), b"x").unwrap();
        std::fs::write(dir.path().join("ghi-chu.txt"), b"x").unwrap();
        std::thread::sleep(Duration::from_millis(1200));
        assert_eq!(watcher.poll(), Ok(None));

        std::fs::write(dir.path().join("a.json"), b"{}").unwrap();
        assert_eq!(wait(&watcher), Some(FolderChange::LabelsOnly));

        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        assert_eq!(wait(&watcher), Some(FolderChange::Media));
    }
}
