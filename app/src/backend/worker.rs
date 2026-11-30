use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crossbeam_channel::Sender;
use serde_json::{Value, json};

use crate::backend::types::{BackendEvent, JobId};

pub const WORKER_CANCELLED: &str = "Đã dừng tác vụ theo yêu cầu.";
pub const MAX_ENGINE_DIAGNOSTIC_BYTES: usize = 256 * 1024;
#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct WorkerHandle {
    child: Arc<Mutex<Child>>,
    cancelled: Arc<AtomicBool>,
    cancel_marker: Option<PathBuf>,
}

/// How long the single-image inference process keeps its model loaded after the last request.
const WARM_WORKER_IDLE: Duration = Duration::from_secs(120);

struct WorkerProcess {
    child: Arc<Mutex<Child>>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    diagnostics: thread::JoinHandle<String>,
}

#[derive(Default)]
struct WarmSlot {
    epoch: u64,
    process: Option<WorkerProcess>,
}

#[derive(Clone, Default)]
pub struct WorkerManager {
    active: Arc<Mutex<HashMap<JobId, WorkerHandle>>>,
    warm: Arc<Mutex<WarmSlot>>,
}

impl WorkerManager {
    pub fn has_active_jobs(&self) -> bool {
        self.active
            .lock()
            .map(|map| !map.is_empty())
            .unwrap_or(false)
    }

    pub fn cancel(&self, job_id: JobId) -> Result<bool, String> {
        let handle = {
            let map = self
                .active
                .lock()
                .map_err(|_| "Không truy cập được danh sách tác vụ nền.".to_owned())?;
            map.get(&job_id).map(|h| {
                (
                    Arc::clone(&h.child),
                    Arc::clone(&h.cancelled),
                    h.cancel_marker.clone(),
                )
            })
        };
        let Some((child, cancelled, marker)) = handle else {
            return Ok(false);
        };
        cancelled.store(true, Ordering::SeqCst);
        if let Some(marker_path) = marker {
            let _ = fs::write(marker_path, b"cancel");
            return Ok(true);
        }
        let mut proc = child
            .lock()
            .map_err(|_| "Không truy cập được tiến trình engine.".to_owned())?;
        match proc.kill() {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::InvalidInput => Ok(false),
            Err(err) => Err(format!("Không hủy được tác vụ: {err}")),
        }
    }

    /// Ends the idle inference process so its model file and GPU memory are free again.
    pub fn release_warm(&self) {
        if let Some(process) = take_warm(&self.warm) {
            stop_process(process);
        }
    }

    pub fn cancel_all(&self) {
        let ids: Vec<JobId> = self
            .active
            .lock()
            .map(|map| map.keys().copied().collect())
            .unwrap_or_default();
        for id in ids {
            let _ = self.cancel(id);
        }
    }

    pub fn spawn_job(
        &self,
        job_id: JobId,
        command: String,
        mut arguments: Value,
        app_data_dir: PathBuf,
        tx: Sender<BackendEvent>,
        repaint: Arc<dyn Fn() + Send + Sync>,
    ) {
        let manager = self.clone();
        thread::spawn(move || {
            let result = manager.run_job(
                job_id,
                &command,
                &mut arguments,
                &app_data_dir,
                &tx,
                &repaint,
            );
            let _ = tx.send(BackendEvent::Finished {
                job_id,
                command,
                result,
            });
            repaint();
        });
    }
}

pub fn locate_worker_command() -> Result<(PathBuf, Vec<&'static str>), String> {
    if let Ok(exe) = std::env::current_exe()
        && exe
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("frameforge.exe"))
    {
        return Ok((exe, vec!["--engine-worker"]));
    }
    locate_engine_exe().map(|p| (p, Vec::new()))
}

pub fn locate_engine_exe() -> Result<PathBuf, String> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let portable = dir
            .join("engine-runtime")
            .join("frameforge-engine")
            .join("frameforge-engine.exe");
        if portable.is_file() {
            return Ok(portable);
        }
        let sibling = dir.join("frameforge-engine.exe");
        if sibling.is_file() {
            return Ok(sibling);
        }
        // In `cargo test`, test binaries live inside `target/debug/deps/`.
        if let Some(parent) = dir.parent() {
            let parent_bin = parent.join("frameforge-engine.exe");
            if parent_bin.is_file() {
                return Ok(parent_bin);
            }
        }
    }

    for candidate in [
        "target/release/frameforge-engine.exe",
        "target/debug/frameforge-engine.exe",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Ok(p);
        }
    }

    Err("Không tìm thấy frameforge-engine.exe để chạy tác vụ nền.".to_owned())
}

pub fn read_bounded_diagnostics<R: Read>(mut reader: R) -> String {
    let mut retained = Vec::with_capacity(4096);
    let mut buf = [0u8; 8192];
    let mut truncated = false;
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let avail = MAX_ENGINE_DIAGNOSTIC_BYTES.saturating_sub(retained.len());
                let keep = avail.min(n);
                retained.extend_from_slice(&buf[..keep]);
                truncated |= keep < n;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let mut text = String::from_utf8_lossy(&retained).trim().to_owned();
    if truncated {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str("[Đã rút gọn log stderr vượt 256 KiB]");
    }
    text
}

fn configure_no_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn take_warm(warm: &Arc<Mutex<WarmSlot>>) -> Option<WorkerProcess> {
    let mut slot = warm.lock().ok()?;
    slot.epoch += 1;
    slot.process.take()
}

fn stop_process(process: WorkerProcess) {
    let WorkerProcess { child, stdin, .. } = process;
    drop(stdin);
    if let Ok(mut child) = child.lock() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Parks a healthy process for the next single-image request and ends it once it stays idle.
fn park_warm(warm: &Arc<Mutex<WarmSlot>>, process: WorkerProcess) {
    let (epoch, replaced) = match warm.lock() {
        Ok(mut slot) => {
            slot.epoch += 1;
            (slot.epoch, slot.process.replace(process))
        }
        Err(_) => return stop_process(process),
    };
    if let Some(old) = replaced {
        stop_process(old);
    }
    let warm = Arc::clone(warm);
    thread::spawn(move || {
        thread::sleep(WARM_WORKER_IDLE);
        let expired = warm
            .lock()
            .ok()
            .and_then(|mut slot| (slot.epoch == epoch).then(|| slot.process.take()).flatten());
        if let Some(process) = expired {
            stop_process(process);
        }
    });
}

fn spawn_process(app_data_dir: &Path) -> Result<WorkerProcess, String> {
    let (engine_exe, worker_args) = locate_worker_command()?;
    let mut cmd = Command::new(&engine_exe);
    cmd.args(&worker_args)
        .env("FRAMEFORGE_APP_DATA", app_data_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_no_window(&mut cmd);
    let mut child = cmd.spawn().map_err(|err| {
        format!(
            "Không khởi chạy được tiến trình engine ({}): {err}",
            engine_exe.display()
        )
    })?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Không mở được kênh stdout của engine.".to_owned())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "Không mở được kênh stderr của engine.".to_owned())?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Không mở được kênh stdin của engine.".to_owned())?;
    Ok(WorkerProcess {
        child: Arc::new(Mutex::new(child)),
        stdin,
        stdout: BufReader::new(stdout),
        diagnostics: thread::spawn(move || read_bounded_diagnostics(stderr)),
    })
}

#[derive(Debug, PartialEq)]
enum WorkerLine {
    Ignored,
    Progress(Value),
    Final(Value),
}

/// Progress lines carry `event`; the only other line of a request is its final response.
fn classify_worker_line(line: &str, request_id: &str) -> WorkerLine {
    let Ok(Value::Object(mut msg)) = serde_json::from_str::<Value>(line) else {
        return WorkerLine::Ignored;
    };
    if msg.get("id").and_then(Value::as_str) != Some(request_id) {
        return WorkerLine::Ignored;
    }
    if let Some(event) = msg.remove("event") {
        return WorkerLine::Progress(event);
    }
    if msg.get("ok").is_some_and(Value::is_boolean) {
        WorkerLine::Final(Value::Object(msg))
    } else {
        WorkerLine::Ignored
    }
}

fn final_result(msg: Value) -> Result<Value, String> {
    let Value::Object(mut msg) = msg else {
        return Err("Phản hồi engine không hợp lệ.".to_owned());
    };
    if msg.get("ok").and_then(Value::as_bool) == Some(true) {
        return Ok(msg.remove("data").unwrap_or(Value::Null));
    }
    Err(msg
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("Tác vụ engine thất bại.")
        .to_owned())
}

impl WorkerManager {
    fn run_job(
        &self,
        job_id: JobId,
        command: &str,
        arguments: &mut Value,
        app_data_dir: &Path,
        tx: &Sender<BackendEvent>,
        repaint: &Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Value, String> {
        let request_id = format!("job-{}", job_id.0);
        let keep_warm = command == "predict_crops";

        let mut cancel_marker = None;
        if matches!(command, "predict_crops" | "auto_label_project") {
            let cancel_dir = app_data_dir.join("inference").join("cancel");
            fs::create_dir_all(&cancel_dir)
                .map_err(|err| format!("Không tạo được thư mục điều khiển tác vụ: {err}"))?;
            // Job ids restart at 1 with every app run, so a marker left by a crash must not cancel this job.
            let marker = cancel_dir.join(format!("{}-{request_id}.cancel", std::process::id()));
            let _ = fs::remove_file(&marker);
            if let Some(obj) = arguments.as_object_mut() {
                obj.insert("cancel_file".to_owned(), json!(marker));
            }
            cancel_marker = Some(marker);
        }

        let mut payload = serde_json::to_vec(&json!({
            "id": request_id,
            "command": command,
            "arguments": arguments,
        }))
        .map_err(|err| err.to_string())?;
        payload.push(b'\n');

        let cancelled = Arc::new(AtomicBool::new(false));
        let mut reusable = if keep_warm {
            take_warm(&self.warm)
        } else {
            None
        };
        let outcome = loop {
            let reused = reusable.is_some();
            let mut process = match reusable.take() {
                Some(process) => process,
                None => match spawn_process(app_data_dir) {
                    Ok(process) => process,
                    Err(err) => break Err(err),
                },
            };
            match self.active.lock() {
                Ok(mut map) => {
                    map.insert(
                        job_id,
                        WorkerHandle {
                            child: Arc::clone(&process.child),
                            cancelled: Arc::clone(&cancelled),
                            cancel_marker: cancel_marker.clone(),
                        },
                    );
                }
                Err(_) => {
                    stop_process(process);
                    break Err("Không đăng ký được tác vụ nền.".to_owned());
                }
            }

            let sent = process
                .stdin
                .write_all(&payload)
                .and_then(|()| process.stdin.flush());
            let mut response = None;
            if sent.is_ok() {
                let mut line = String::new();
                loop {
                    line.clear();
                    match process.stdout.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                    match classify_worker_line(&line, &request_id) {
                        WorkerLine::Ignored => {}
                        WorkerLine::Progress(payload) => {
                            let _ = tx.send(BackendEvent::Progress {
                                job_id,
                                command: command.to_owned(),
                                payload,
                            });
                            repaint();
                        }
                        WorkerLine::Final(msg) => {
                            response = Some(msg);
                            break;
                        }
                    }
                }
            }

            if let Some(msg) = response {
                if keep_warm {
                    park_warm(&self.warm, process);
                } else {
                    // End of input lets the process exit on its own.
                    drop(process.stdin);
                    if let Ok(mut child) = process.child.lock() {
                        let _ = child.wait();
                    }
                }
                break final_result(msg);
            }
            // An idle process may have died since its last request; start a fresh one once.
            if reused && !cancelled.load(Ordering::SeqCst) {
                stop_process(process);
                continue;
            }

            let WorkerProcess {
                child,
                stdin,
                diagnostics,
                ..
            } = process;
            drop(stdin);
            let status = child.lock().ok().and_then(|mut child| child.wait().ok());
            let diag = diagnostics.join().unwrap_or_default();
            break if cancelled.load(Ordering::SeqCst) {
                Err(WORKER_CANCELLED.to_owned())
            } else if let Err(err) = sent {
                Err(format!("Không gửi được lệnh tới engine: {err}"))
            } else if status.is_some_and(|status| status.success()) {
                Err("Engine kết thúc nhưng không trả kết quả.".to_owned())
            } else if diag.is_empty() {
                let code = status.and_then(|status| status.code()).unwrap_or(-1);
                Err(format!(
                    "Tiến trình engine dừng bất thường: mã thoát {code}"
                ))
            } else {
                Err(format!("Tiến trình engine dừng bất thường: {diag}"))
            };
        };

        if let Ok(mut map) = self.active.lock() {
            map.remove(&job_id);
        }
        if let Some(marker) = cancel_marker {
            let _ = fs::remove_file(marker);
        }
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served_lines(request: Value) -> Vec<String> {
        let mut input = request.to_string();
        input.push('\n');
        let mut output = Vec::new();
        frameforge_engine::serve_json_lines(input.as_bytes(), &mut output).unwrap();
        String::from_utf8(output)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    /// The app must read the exact lines its own worker process writes, progress included.
    #[test]
    fn engine_progress_and_final_lines_match_what_the_app_reads() {
        let dir = tempfile::TempDir::new().unwrap();
        let source = dir.path().join("nguồn.png");
        let mut image = image::RgbImage::new(96, 96);
        for (x, y, px) in image.enumerate_pixels_mut() {
            *px = image::Rgb([(x * 7) as u8, (y * 11) as u8, ((x ^ y) * 5) as u8]);
        }
        image.save(&source).unwrap();
        let lines = served_lines(json!({
            "id": "job-3",
            "command": "extract_frames",
            "arguments": {
                "paths": [source.to_string_lossy()],
                "output_dir": dir.path().join("ra").to_string_lossy(),
                "options": { "output_width": 64, "output_height": 64, "filter_blurry": false },
            },
        }));
        let parsed: Vec<WorkerLine> = lines
            .iter()
            .map(|line| classify_worker_line(line, "job-3"))
            .collect();
        let (last, progress) = parsed.split_last().unwrap();
        assert!(!progress.is_empty(), "{lines:?}");
        for line in progress {
            match line {
                WorkerLine::Progress(event) => assert!(event.get("source_index").is_some()),
                other => panic!("progress read as {other:?}"),
            }
        }
        match last {
            WorkerLine::Final(msg) => {
                let data = final_result(msg.clone()).unwrap();
                assert_eq!(data["images"].as_array().unwrap().len(), 1);
            }
            other => panic!("final line read as {other:?}"),
        }
    }

    #[test]
    fn failed_response_is_final_and_foreign_lines_are_ignored() {
        let lines = served_lines(json!({ "id": "job-9", "command": "không-có" }));
        match classify_worker_line(&lines[0], "job-9") {
            WorkerLine::Final(msg) => assert!(final_result(msg).is_err()),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(
            classify_worker_line(&lines[0], "job-1"),
            WorkerLine::Ignored
        );
        assert_eq!(
            classify_worker_line(r#"{"type":"progress","id":"job-9"}"#, "job-9"),
            WorkerLine::Ignored
        );
    }

    #[test]
    fn diagnostics_reader_drains_and_caps_at_256_kib() {
        let oversized = vec![b'a'; MAX_ENGINE_DIAGNOSTIC_BYTES + 4096];
        let out = read_bounded_diagnostics(std::io::Cursor::new(oversized));
        assert!(out.contains("256 KiB"));
        assert!(out.len() <= MAX_ENGINE_DIAGNOSTIC_BYTES + 64);
    }
}
