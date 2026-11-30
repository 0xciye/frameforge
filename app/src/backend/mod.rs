pub mod security;
pub mod types;
pub mod worker;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use crossbeam_channel::{Receiver, Sender, unbounded};
use serde_json::{Value, json};

use crate::backend::types::{BackendEvent, JobId};
use crate::backend::worker::WorkerManager;
use crate::state::project::ProjectState;

struct Task {
    job_id: JobId,
    command: String,
    payload: TaskPayload,
}

/// Large project payloads are converted to and from JSON on the engine threads, never on the UI thread.
enum TaskPayload {
    Json(Value),
    LoadProject {
        path: String,
    },
    SaveProject {
        path: String,
        project: Box<ProjectState>,
    },
    SaveSession {
        project: Box<ProjectState>,
        session: Value,
    },
}

const READ_POOL_THREADS: usize = 3;

pub struct Backend {
    next_id: AtomicU64,
    read_tx: Sender<Task>,
    write_tx: Sender<Task>,
    event_tx: Sender<BackendEvent>,
    event_rx: Receiver<BackendEvent>,
    workers: WorkerManager,
    app_data_dir: PathBuf,
    repaint: Arc<dyn Fn() + Send + Sync>,
}

impl Backend {
    pub fn new(repaint: Arc<dyn Fn() + Send + Sync>) -> Self {
        Self::with_app_data_dir(frameforge_engine::util::app_data_dir(), repaint)
    }

    pub fn with_app_data_dir(app_data_dir: PathBuf, repaint: Arc<dyn Fn() + Send + Sync>) -> Self {
        let (read_tx, read_rx) = unbounded::<Task>();
        let (write_tx, write_rx) = unbounded::<Task>();
        let (event_tx, event_rx) = unbounded::<BackendEvent>();

        for idx in 0..READ_POOL_THREADS {
            let rx = read_rx.clone();
            let tx = event_tx.clone();
            let rp = Arc::clone(&repaint);
            let _ = thread::Builder::new()
                .name(format!("ff-engine-read-{idx}"))
                .spawn(move || run_in_process_loop(rx, tx, rp));
        }

        // Single dedicated thread serializes every .ffproj and session write in strict FIFO order.
        {
            let tx = event_tx.clone();
            let rp = Arc::clone(&repaint);
            let _ = thread::Builder::new()
                .name("ff-engine-write".to_owned())
                .spawn(move || run_in_process_loop(write_rx, tx, rp));
        }

        Self {
            next_id: AtomicU64::new(1),
            read_tx,
            write_tx,
            event_tx,
            event_rx,
            workers: WorkerManager::default(),
            app_data_dir,
            repaint,
        }
    }

    fn alloc_id(&self) -> JobId {
        JobId(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    pub fn run_short(&self, command: impl Into<String>, arguments: Value) -> JobId {
        let job_id = self.alloc_id();
        let _ = self.read_tx.send(Task {
            job_id,
            command: command.into(),
            payload: TaskPayload::Json(arguments),
        });
        job_id
    }

    /// Loads through the write queue so every label save queued earlier is already in the result.
    pub fn load_project(&self, path: &str) -> JobId {
        self.send_write(
            "load_project".to_owned(),
            TaskPayload::LoadProject {
                path: path.to_owned(),
            },
        )
    }

    pub fn save_project(&self, path: &str, project: ProjectState) -> JobId {
        self.send_write(
            "save_project".to_owned(),
            TaskPayload::SaveProject {
                path: path.to_owned(),
                project: Box::new(project),
            },
        )
    }

    pub fn save_session(&self, project: ProjectState, session: Value) -> JobId {
        self.send_write(
            "save_session".to_owned(),
            TaskPayload::SaveSession {
                project: Box::new(project),
                session,
            },
        )
    }

    pub fn run_write(&self, command: impl Into<String>, arguments: Value) -> JobId {
        let command = command.into();
        if command == "delete_model" {
            self.workers.release_warm();
        }
        self.send_write(command, TaskPayload::Json(arguments))
    }

    fn send_write(&self, command: String, payload: TaskPayload) -> JobId {
        let job_id = self.alloc_id();
        let _ = self.write_tx.send(Task {
            job_id,
            command,
            payload,
        });
        job_id
    }

    pub fn run_worker(&self, command: impl Into<String>, arguments: Value) -> JobId {
        let job_id = self.alloc_id();
        let command = command.into();
        if command == "auto_label_project" {
            self.workers.release_warm();
        }
        self.workers.spawn_job(
            job_id,
            command,
            arguments,
            self.app_data_dir.clone(),
            self.event_tx.clone(),
            Arc::clone(&self.repaint),
        );
        job_id
    }

    pub fn cancel_worker(&self, job_id: JobId) -> Result<bool, String> {
        self.workers.cancel(job_id)
    }

    pub fn cancel_all_workers(&self) {
        self.workers.cancel_all();
    }

    pub fn has_active_worker_jobs(&self) -> bool {
        self.workers.has_active_jobs()
    }

    pub fn poll_events(&self) -> Vec<BackendEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        out
    }

    pub fn app_data_dir(&self) -> &PathBuf {
        &self.app_data_dir
    }
}

fn run_in_process_loop(
    rx: Receiver<Task>,
    tx: Sender<BackendEvent>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    while let Ok(task) = rx.recv() {
        let job_id = task.job_id;
        let command = task.command;
        let typed_load = matches!(task.payload, TaskPayload::LoadProject { .. });
        let arguments = match task.payload {
            TaskPayload::Json(arguments) => arguments,
            TaskPayload::LoadProject { path } => json!({ "path": path }),
            TaskPayload::SaveProject { path, project } => match serde_json::to_value(project) {
                Ok(project) => json!({ "path": path, "project": project }),
                Err(err) => {
                    finish(&tx, &repaint, job_id, command, Err(err.to_string()));
                    continue;
                }
            },
            TaskPayload::SaveSession { project, session } => match serde_json::to_value(project) {
                Ok(project) => json!({ "project": project, "session": session }),
                Err(err) => {
                    finish(&tx, &repaint, job_id, command, Err(err.to_string()));
                    continue;
                }
            },
        };
        let progress_tx = tx.clone();
        let progress_rp = Arc::clone(&repaint);
        let mut on_progress = move |payload: Value| {
            let _ = progress_tx.send(BackendEvent::Progress { job_id, payload });
            progress_rp();
        };

        let raw = if command == "delete_project_class" {
            handle_delete_project_class(&arguments)
        } else {
            let request = json!({
                "id": format!("job-{}", job_id.0),
                "command": command,
                "arguments": arguments,
            });
            frameforge_engine::handle_request(request, Some(&mut on_progress))
        };
        let result = parse_engine_response(raw);
        if typed_load {
            let result = result.and_then(|data| {
                serde_json::from_value::<ProjectState>(data)
                    .map(Box::new)
                    .map_err(|err| err.to_string())
            });
            let _ = tx.send(BackendEvent::ProjectLoaded { job_id, result });
            repaint();
        } else {
            finish(&tx, &repaint, job_id, command, result);
        }
    }
}

fn finish(
    tx: &Sender<BackendEvent>,
    repaint: &Arc<dyn Fn() + Send + Sync>,
    job_id: JobId,
    command: String,
    result: Result<Value, String>,
) {
    let _ = tx.send(BackendEvent::Finished {
        job_id,
        command,
        result,
    });
    repaint();
}

fn handle_delete_project_class(args: &Value) -> Value {
    let Some(path) = args.get("path").and_then(Value::as_str) else {
        return json!({ "ok": false, "error": { "message": "Thiếu đường dẫn dự án." } });
    };
    let Some(class_id) = args.get("class_id").and_then(Value::as_u64) else {
        return json!({ "ok": false, "error": { "message": "Thiếu mã lớp cần xóa." } });
    };
    if let Err(err) = frameforge_engine::sidecar::sync_project(path, None, &[]) {
        return json!({ "ok": false, "error": { "message": err.to_string() } });
    }
    match frameforge_engine::project_store::delete_project_class(path, class_id as usize) {
        Ok(data) => {
            let _ = frameforge_engine::sidecar::write_project(path, None);
            json!({ "ok": true, "data": data })
        }
        Err(err) => json!({ "ok": false, "error": { "message": err.to_string() } }),
    }
}

fn parse_engine_response(raw: Value) -> Result<Value, String> {
    if raw.get("ok").and_then(Value::as_bool) == Some(true) {
        let Value::Object(mut raw) = raw else {
            return Ok(Value::Null);
        };
        Ok(raw.remove("data").unwrap_or(Value::Null))
    } else {
        let msg = raw
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("Lệnh engine thất bại.");
        Err(msg.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn noop_repaint() -> Arc<dyn Fn() + Send + Sync> {
        Arc::new(|| {})
    }

    fn wait_for_n(backend: &Backend, count: usize, timeout: Duration) -> Vec<BackendEvent> {
        let start = Instant::now();
        let mut out = Vec::new();
        while out.len() < count && start.elapsed() < timeout {
            out.extend(backend.poll_events());
            if out.len() < count {
                thread::sleep(Duration::from_millis(5));
            }
        }
        out
    }

    #[test]
    fn write_queue_preserves_strict_fifo_order() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Backend::with_app_data_dir(dir.path().to_path_buf(), noop_repaint());
        let proj = dir.path().join("fifo.ffproj");
        let proj_str = proj.to_string_lossy().into_owned();

        let id1 = backend.run_write(
            "create_project",
            json!({ "path": proj_str, "name": "FIFO" }),
        );
        let id2 = backend.run_write(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head"] }),
        );
        let id3 = backend.run_write(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head", "body"] }),
        );

        let events = wait_for_n(&backend, 3, Duration::from_secs(5));
        assert_eq!(events.len(), 3);
        let ids: Vec<JobId> = events
            .iter()
            .map(|e| match e {
                BackendEvent::Finished { job_id, result, .. } => {
                    assert!(result.is_ok(), "Write failed: {result:?}");
                    *job_id
                }
                _ => panic!("Unexpected progress event"),
            })
            .collect();
        assert_eq!(ids, vec![id1, id2, id3]);
    }

    #[test]
    fn delete_project_class_removes_boxes_and_reindexes_remaining_classes() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Backend::with_app_data_dir(dir.path().to_path_buf(), noop_repaint());
        let proj = dir.path().join("del_class.ffproj");
        let proj_str = proj.to_string_lossy().into_owned();
        let img = dir.path().join("a.png");
        image::RgbImage::new(64, 64).save(&img).unwrap();
        // The engine stores canonical paths; a temp dir may be given in its short 8.3 form.
        let img_str = dunce::canonicalize(&img)
            .unwrap()
            .to_string_lossy()
            .into_owned();

        backend.run_write("create_project", json!({ "path": proj_str, "name": "Del" }));
        backend.run_write(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head", "body", "weapon"] }),
        );
        backend.run_write(
            "import_images",
            json!({ "path": proj_str, "paths": [img_str], "mark_reviewed": false, "dry_run": false }),
        );
        let setup_events = wait_for_n(&backend, 3, Duration::from_secs(5));
        assert_eq!(setup_events.len(), 3);

        let (_, _, _, fp) = frameforge_engine::media::decode_rgb_with_fingerprint(&img).unwrap();
        backend.run_write(
            "save_annotations",
            json!({
                "path": proj_str,
                "image_path": img_str,
                "image_fingerprint": fp,
                "status": "reviewed",
                "annotations": [
                    { "id": "b1", "class_id": 0, "x_min": 5.0, "y_min": 5.0, "x_max": 20.0, "y_max": 20.0, "source": "manual", "review_status": "reviewed" },
                    { "id": "b2", "class_id": 2, "x_min": 25.0, "y_min": 25.0, "x_max": 50.0, "y_max": 50.0, "source": "manual", "review_status": "reviewed" }
                ]
            }),
        );
        backend.run_write(
            "delete_project_class",
            json!({ "path": proj_str, "class_id": 0 }),
        );
        let events = wait_for_n(&backend, 2, Duration::from_secs(5));
        assert_eq!(events.len(), 2);
        match &events[1] {
            BackendEvent::Finished {
                result: Ok(data), ..
            } => {
                assert_eq!(data["class_names"], json!(["body", "weapon"]));
                assert_eq!(data["deleted_boxes"], json!(1));
            }
            other => panic!("Expected delete_project_class success, got {other:?}"),
        }

        backend.run_short("load_project", json!({ "path": proj_str }));
        let loaded = wait_for_n(&backend, 1, Duration::from_secs(5));
        match &loaded[0] {
            BackendEvent::Finished {
                result: Ok(data), ..
            } => {
                assert_eq!(data["class_names"], json!(["body", "weapon"]));
                let anns = data["images"][0]["annotations"].as_array().unwrap();
                assert_eq!(anns.len(), 1);
                // Old class_id 2 ("weapon") must shift to 1.
                assert_eq!(anns[0]["class_id"], json!(1));
            }
            other => panic!("Expected load_project success, got {other:?}"),
        }
    }

    #[test]
    fn typed_load_sees_every_write_queued_before_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Backend::with_app_data_dir(dir.path().to_path_buf(), noop_repaint());
        let proj = dir.path().join("load.ffproj");
        let proj_str = proj.to_string_lossy().into_owned();
        backend.run_write("create_project", json!({ "path": proj_str, "name": "Nạp" }));
        backend.run_write(
            "set_project_classes",
            json!({ "path": proj_str, "class_names": ["head", "body"] }),
        );
        let id = backend.load_project(&proj_str);
        let events = wait_for_n(&backend, 3, Duration::from_secs(5));
        match &events[2] {
            BackendEvent::ProjectLoaded {
                job_id,
                result: Ok(project),
            } => {
                assert_eq!(*job_id, id);
                assert_eq!(project.class_names, ["head", "body"]);
            }
            other => panic!("expected typed project, got {other:?}"),
        }
    }

    /// The import dialog decides from the dry-run counters, so their names are part of the contract.
    #[test]
    fn import_dry_run_reports_new_images() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Backend::with_app_data_dir(dir.path().to_path_buf(), noop_repaint());
        let proj_str = dir
            .path()
            .join("nhap.ffproj")
            .to_string_lossy()
            .into_owned();
        let folder = dir.path().join("ảnh");
        std::fs::create_dir_all(&folder).unwrap();
        image::RgbImage::new(32, 32)
            .save(folder.join("a.png"))
            .unwrap();
        let args = json!({
            "path": proj_str,
            "paths": [folder.to_string_lossy()],
            "dry_run": true,
            "mark_reviewed": false,
        });
        backend.run_write(
            "create_project",
            json!({ "path": proj_str, "name": "Nhập" }),
        );
        backend.run_write("import_images", args.clone());
        let mut commit = args.clone();
        commit["dry_run"] = json!(false);
        backend.run_write("import_images", commit);
        backend.run_write("import_images", args);
        let counts: Vec<crate::backend::types::ImportDryRun> =
            wait_for_n(&backend, 4, Duration::from_secs(5))
                .into_iter()
                .enumerate()
                .filter(|(i, _)| *i == 1 || *i == 3)
                .map(|(_, ev)| match ev {
                    BackendEvent::Finished {
                        result: Ok(data), ..
                    } => serde_json::from_value(data).unwrap(),
                    other => panic!("unexpected {other:?}"),
                })
                .collect();
        assert_eq!((counts[0].found_images, counts[0].new_images), (1, 1));
        assert_eq!((counts[1].found_images, counts[1].new_images), (1, 0));
    }

    #[test]
    fn engine_error_returns_vietnamese_message() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Backend::with_app_data_dir(dir.path().to_path_buf(), noop_repaint());
        let missing = dir.path().join("khong_ton_tai.ffproj");
        backend.run_short("load_project", json!({ "path": missing.to_string_lossy() }));

        let events = wait_for_n(&backend, 1, Duration::from_secs(5));
        assert_eq!(events.len(), 1);
        match &events[0] {
            BackendEvent::Finished {
                result: Err(msg), ..
            } => {
                assert!(!msg.is_empty());
            }
            other => panic!("Expected Vietnamese error, got: {other:?}"),
        }
    }

    #[test]
    fn health_and_inference_capabilities_run_in_process() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Backend::with_app_data_dir(dir.path().to_path_buf(), noop_repaint());
        backend.run_short("health", json!({}));
        backend.run_short("inference_capabilities", json!({}));

        let events = wait_for_n(&backend, 2, Duration::from_secs(5));
        assert_eq!(events.len(), 2);
        for ev in events {
            match ev {
                BackendEvent::Finished {
                    command, result, ..
                } => {
                    let data = result.unwrap_or_else(|e| panic!("{command} failed: {e}"));
                    if command == "health" {
                        assert_eq!(data["status"], "ok");
                        assert_eq!(data["runtime"], "rust");
                    } else if command == "inference_capabilities" {
                        assert!(data["providers"].is_array());
                    }
                }
                _ => panic!("Unexpected event"),
            }
        }
    }
}
