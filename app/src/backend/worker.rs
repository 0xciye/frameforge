use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crossbeam_channel::Sender;
use serde_json::{Value, json};

use crate::backend::types::{BackendEvent, JobId};

pub const MAX_ENGINE_DIAGNOSTIC_BYTES: usize = 256 * 1024;
#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct WorkerHandle {
    child: Arc<Mutex<Child>>,
    cancelled: Arc<AtomicBool>,
    cancel_marker: Option<PathBuf>,
}

#[derive(Clone, Default)]
pub struct WorkerManager {
    active: Arc<Mutex<HashMap<JobId, WorkerHandle>>>,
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
        let active = Arc::clone(&self.active);
        thread::spawn(move || {
            let result = run_worker_process(
                &active,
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
        "engine/dist/frameforge-engine/frameforge-engine.exe",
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

fn run_worker_process(
    active: &Arc<Mutex<HashMap<JobId, WorkerHandle>>>,
    job_id: JobId,
    command: &str,
    arguments: &mut Value,
    app_data_dir: &Path,
    tx: &Sender<BackendEvent>,
    repaint: &Arc<dyn Fn() + Send + Sync>,
) -> Result<Value, String> {
    let (engine_exe, worker_args) = locate_worker_command()?;
    let request_id = format!("job-{}", job_id.0);

    let mut cancel_marker = None;
    if matches!(command, "predict_crops" | "auto_label_project") {
        let cancel_dir = app_data_dir.join("inference").join("cancel");
        fs::create_dir_all(&cancel_dir)
            .map_err(|err| format!("Không tạo được thư mục điều khiển tác vụ: {err}"))?;
        let marker = cancel_dir.join(format!("{request_id}.cancel"));
        if let Some(obj) = arguments.as_object_mut() {
            obj.insert("cancel_file".to_owned(), json!(marker));
        }
        cancel_marker = Some(marker);
    }

    let payload = json!({
        "id": request_id,
        "command": command,
        "arguments": arguments,
    });
    let payload_bytes = serde_json::to_vec(&payload).map_err(|err| err.to_string())?;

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
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Không mở được kênh stdin của engine.".to_owned())?;

    if let Err(err) = stdin
        .write_all(&payload_bytes)
        .and_then(|_| stdin.write_all(b"\n"))
    {
        let _ = child.kill();
        return Err(format!("Không gửi được lệnh tới engine: {err}"));
    }
    drop(stdin);

    let child_arc = Arc::new(Mutex::new(child));
    let cancelled = Arc::new(AtomicBool::new(false));
    {
        let mut map = active
            .lock()
            .map_err(|_| "Không đăng ký được tác vụ nền.".to_owned())?;
        map.insert(
            job_id,
            WorkerHandle {
                child: Arc::clone(&child_arc),
                cancelled: Arc::clone(&cancelled),
                cancel_marker: cancel_marker.clone(),
            },
        );
    }

    let outcome = (|| -> Result<Value, String> {
        let stderr_thread = thread::spawn(move || read_bounded_diagnostics(stderr));
        let mut final_res: Option<Value> = None;

        for line in BufReader::new(stdout).lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };
            if line.trim().is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if msg.get("id").and_then(Value::as_str) != Some(request_id.as_str()) {
                continue;
            }
            if msg.get("event").is_some() {
                let _ = tx.send(BackendEvent::Progress {
                    job_id,
                    command: command.to_owned(),
                    payload: msg,
                });
                repaint();
            } else {
                final_res = Some(msg);
                break;
            }
        }

        let status = child_arc
            .lock()
            .map_err(|_| "Không chờ được tiến trình engine.".to_owned())?
            .wait()
            .map_err(|err| format!("Lỗi chờ tiến trình engine: {err}"))?;
        let diag = stderr_thread.join().unwrap_or_default();

        if let Some(res) = final_res {
            if res.get("ok").and_then(Value::as_bool) == Some(true) {
                return Ok(res.get("data").cloned().unwrap_or(Value::Null));
            }
            let msg = res
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("Tác vụ engine thất bại.");
            return Err(msg.to_owned());
        }

        if cancelled.load(Ordering::SeqCst) {
            return Err("Đã dừng tác vụ theo yêu cầu.".to_owned());
        }
        if !status.success() {
            let detail = if diag.is_empty() {
                format!("mã thoát {}", status.code().unwrap_or(-1))
            } else {
                diag
            };
            return Err(format!("Tiến trình engine dừng bất thường: {detail}"));
        }
        Err("Engine kết thúc nhưng không trả kết quả.".to_owned())
    })();

    if let Ok(mut map) = active.lock() {
        map.remove(&job_id);
    }
    if let Some(marker) = cancel_marker {
        let _ = fs::remove_file(marker);
    }

    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_reader_drains_and_caps_at_256_kib() {
        let oversized = vec![b'a'; MAX_ENGINE_DIAGNOSTIC_BYTES + 4096];
        let out = read_bounded_diagnostics(std::io::Cursor::new(oversized));
        assert!(out.contains("256 KiB"));
        assert!(out.len() <= MAX_ENGINE_DIAGNOSTIC_BYTES + 64);
    }
}
