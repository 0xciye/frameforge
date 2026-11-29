use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_opener::OpenerExt;

const UHD_WIDTH: u64 = 3840;
const UHD_HEIGHT: u64 = 2160;
const MAX_ENGINE_DIAGNOSTIC_BYTES: usize = 256 * 1024;

fn read_engine_diagnostics<R: Read>(mut reader: R) -> String {
    let mut retained = Vec::with_capacity(MAX_ENGINE_DIAGNOSTIC_BYTES);
    let mut buffer = [0; 8192];
    let mut truncated = false;
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => {
                let available = MAX_ENGINE_DIAGNOSTIC_BYTES.saturating_sub(retained.len());
                let keep = available.min(count);
                retained.extend_from_slice(&buffer[..keep]);
                truncated |= keep < count;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let mut diagnostics = String::from_utf8_lossy(&retained).into_owned();
    if truncated {
        diagnostics.push_str("\n[Đã rút gọn log engine vượt 256 KiB.]");
    }
    diagnostics
}

#[derive(Clone, Default)]
struct EngineJobs(Arc<Mutex<HashMap<String, JobHandle>>>);

/// Canonical project and output directories observed through validated engine requests.
/// `open_directory` only reveals existing directories inside one of these roots.
#[derive(Clone, Default)]
struct AllowedOpenRoots(Arc<Mutex<HashSet<PathBuf>>>);

impl AllowedOpenRoots {
    fn record_dir(&self, path: &Path) {
        if let Ok(canonical) = dunce::canonicalize(path)
            && canonical.is_dir()
            && let Ok(mut roots) = self.0.lock()
        {
            roots.insert(canonical);
        }
    }

    fn record_parent_of(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            self.record_dir(parent);
        }
    }

    fn snapshot(&self) -> Result<HashSet<PathBuf>, String> {
        self.0
            .lock()
            .map(|roots| roots.clone())
            .map_err(|_| "Không truy cập được danh sách thư mục hợp lệ.".to_string())
    }
}

fn validate_open_directory(
    path: &str,
    allowed_roots: &HashSet<PathBuf>,
) -> Result<PathBuf, String> {
    if path.trim().is_empty() {
        return Err("Thiếu đường dẫn thư mục cần mở.".to_string());
    }
    let canonical = dunce::canonicalize(path)
        .map_err(|_| "Thư mục không tồn tại để mở trong Explorer.".to_string())?;
    if !canonical.is_dir() {
        return Err("Chỉ cho phép mở thư mục đã tồn tại.".to_string());
    }
    if !allowed_roots.iter().any(|root| canonical.starts_with(root)) {
        return Err("Thư mục không nằm trong thư mục dự án hoặc thư mục xuất.".to_string());
    }
    Ok(canonical)
}

fn record_allowed_roots_from_request(
    roots: &AllowedOpenRoots,
    command: &str,
    arguments: &Value,
    response: Option<&Value>,
) {
    let Some(args) = arguments.as_object() else {
        return;
    };
    if matches!(
        command,
        "create_project"
            | "load_project"
            | "save_project"
            | "validate_dataset"
            | "export_yolo_dataset"
    ) && let Some(project) = args.get("path").and_then(Value::as_str)
    {
        roots.record_parent_of(Path::new(project));
    }
    if matches!(command, "extract_frames" | "export_yolo_dataset")
        && let Some(output_dir) = args.get("output_dir").and_then(Value::as_str)
    {
        roots.record_dir(Path::new(output_dir));
    }
    if command == "export_yolo_dataset"
        && let Some(exported_path) = response
            .and_then(|data| data.get("path"))
            .and_then(Value::as_str)
    {
        roots.record_dir(Path::new(exported_path));
    }
}

/// Engines kept running between short requests: starting a fresh engine process (and loading
/// onnxruntime) is a cost every image switch, autosave and thumbnail batch would otherwise pay. Cancellable jobs
/// (extraction, inference) still get their own process so cancelling can stop it.
#[derive(Clone, Default)]
struct EnginePool(Arc<Mutex<Vec<PooledEngine>>>);

const MAX_IDLE_ENGINES: usize = 3;

struct PooledEngine {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    diagnostics: Arc<Mutex<String>>,
}

impl PooledEngine {
    fn kill(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_pooled_engine(app: &AppHandle, app_data_dir: &Path) -> Result<PooledEngine, String> {
    let (engine_program, engine_script) = engine_invocation(app)?;
    let mut command = Command::new(engine_program);
    if let Some(script) = engine_script {
        command.arg(script);
    }
    command
        .env("FRAMEFORGE_APP_DATA", app_data_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_engine_command(&mut command);
    let mut child = command.spawn().map_err(|error| {
        format!("Không chạy được engine tích hợp. Hãy đóng rồi mở lại ứng dụng. ({error})")
    })?;
    let stdin = child
        .stdin
        .take()
        .ok_or("Không mở được kênh gửi lệnh tới engine.")?;
    let stdout = child
        .stdout
        .take()
        .ok_or("Không mở được kênh nhận dữ liệu từ engine.")?;
    let stderr = child
        .stderr
        .take()
        .ok_or("Không mở được kênh chẩn đoán của engine.")?;
    // Drain stderr for the engine's whole life, keeping only the latest part for error messages.
    let diagnostics = Arc::new(Mutex::new(String::new()));
    let sink = diagnostics.clone();
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Ok(mut text) = sink.lock() {
                if text.len() > MAX_ENGINE_DIAGNOSTIC_BYTES {
                    let cut = text.len() - MAX_ENGINE_DIAGNOSTIC_BYTES / 2;
                    let cut = (cut..text.len())
                        .find(|index| text.is_char_boundary(*index))
                        .unwrap_or(text.len());
                    text.drain(..cut);
                }
                text.push_str(&line);
                text.push('\n');
            }
        }
    });
    Ok(PooledEngine {
        child,
        stdin,
        stdout: BufReader::new(stdout),
        diagnostics,
    })
}

/// Sends one request to a pooled engine and reads its progress events and final response.
fn exchange(
    engine: &mut PooledEngine,
    app: &AppHandle,
    request_id: &str,
    request_bytes: &[u8],
) -> Result<Value, String> {
    engine
        .stdin
        .write_all(request_bytes)
        .and_then(|_| engine.stdin.write_all(b"\n"))
        .and_then(|_| engine.stdin.flush())
        .map_err(|error| format!("Không gửi được yêu cầu tới engine: {error}"))?;
    let mut line = String::new();
    loop {
        line.clear();
        let read = engine
            .stdout
            .read_line(&mut line)
            .map_err(|error| format!("Không đọc được phản hồi từ engine: {error}"))?;
        if read == 0 {
            return Err("engine-exited".to_string());
        }
        if line.trim().is_empty() {
            continue;
        }
        let response: Value = serde_json::from_str(&line)
            .map_err(|error| format!("Phản hồi JSON-lines không hợp lệ: {error}"))?;
        if response.get("id").and_then(Value::as_str) != Some(request_id) {
            return Err("Mã phản hồi không khớp với yêu cầu.".to_string());
        }
        if let Some(event) = response.get("event") {
            let _ = app.emit(
                "engine-progress",
                json!({"id": request_id, "progress": event}),
            );
            continue;
        }
        return Ok(response);
    }
}

fn run_pooled_request(
    app: &AppHandle,
    pool: &EnginePool,
    app_data_dir: &Path,
    request_id: &str,
    request_bytes: &[u8],
) -> Result<Value, String> {
    let mut attempts = 0;
    let response = loop {
        attempts += 1;
        let idle = pool.0.lock().ok().and_then(|mut idle| idle.pop());
        let reused = idle.is_some();
        let mut engine = match idle {
            Some(engine) => engine,
            None => spawn_pooled_engine(app, app_data_dir)?,
        };
        match exchange(&mut engine, app, request_id, request_bytes) {
            Ok(response) => {
                let mut idle = pool
                    .0
                    .lock()
                    .map_err(|_| "Không truy cập được engine.".to_string())?;
                if idle.len() < MAX_IDLE_ENGINES {
                    idle.push(engine);
                } else {
                    drop(idle);
                    engine.kill();
                }
                break response;
            }
            // An idle engine that died meanwhile: retry once on a fresh one.
            Err(error) if error == "engine-exited" && reused && attempts == 1 => {
                engine.kill();
                continue;
            }
            Err(error) => {
                let detail = engine
                    .diagnostics
                    .lock()
                    .map(|text| text.trim().to_string())
                    .unwrap_or_default();
                engine.kill();
                return Err(if error == "engine-exited" {
                    if detail.is_empty() {
                        "Engine dừng trước khi trả dữ liệu.".to_string()
                    } else {
                        format!("Engine gặp lỗi: {detail}")
                    }
                } else {
                    error
                });
            }
        }
    };
    if response.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(response
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("Engine từ chối yêu cầu.")
            .to_string());
    }
    response
        .get("data")
        .cloned()
        .ok_or_else(|| "Phản hồi thành công thiếu trường data.".to_string())
}

#[derive(Clone)]
struct JobHandle {
    child: Arc<Mutex<Child>>,
    cancelled: Arc<AtomicBool>,
    cancellation_marker: Option<PathBuf>,
}

#[tauri::command]
async fn engine_request(
    app: AppHandle,
    jobs: tauri::State<'_, EngineJobs>,
    pool: tauri::State<'_, EnginePool>,
    allowed_roots: tauri::State<'_, AllowedOpenRoots>,
    request: Value,
) -> Result<Value, String> {
    let jobs = jobs.inner().clone();
    let pool = pool.inner().clone();
    let allowed_roots = allowed_roots.inner().clone();
    let command = request
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let arguments = request.get("arguments").cloned().unwrap_or(Value::Null);
    let result =
        tauri::async_runtime::spawn_blocking(move || run_engine_request(app, jobs, pool, request))
            .await
            .map_err(|error| format!("Tác vụ engine bị gián đoạn: {error}"))?;
    if let Ok(ref data) = result {
        record_allowed_roots_from_request(&allowed_roots, &command, &arguments, Some(data));
    }
    result
}

#[tauri::command]
fn open_directory(
    app: AppHandle,
    allowed_roots: tauri::State<'_, AllowedOpenRoots>,
    path: String,
) -> Result<(), String> {
    let roots = allowed_roots.snapshot()?;
    let target = validate_open_directory(&path, &roots)?;
    app.opener()
        .open_path(target.to_string_lossy().as_ref(), None::<&str>)
        .map_err(|error| format!("Không mở được thư mục: {error}"))
}

#[tauri::command]
fn cancel_engine_request(
    jobs: tauri::State<'_, EngineJobs>,
    request_id: String,
) -> Result<bool, String> {
    let handle = jobs
        .0
        .lock()
        .map_err(|_| "Không truy cập được danh sách tác vụ engine.".to_string())?
        .get(&request_id)
        .cloned();

    let Some(handle) = handle else {
        return Ok(false);
    };
    if let Some(marker) = handle.cancellation_marker {
        if let Some(parent) = marker.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Không tạo được thư mục hủy an toàn: {error}"))?;
        }
        std::fs::write(marker, b"cancel")
            .map_err(|error| format!("Không ghi được yêu cầu dừng an toàn: {error}"))?;
        return Ok(true);
    }
    handle.cancelled.store(true, Ordering::SeqCst);
    let mut child = handle
        .child
        .lock()
        .map_err(|_| "Không truy cập được tiến trình engine.".to_string())?;
    match child.kill() {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => Ok(false),
        Err(error) => Err(format!("Không hủy được tác vụ: {error}")),
    }
}

fn run_engine_request(
    app: AppHandle,
    jobs: EngineJobs,
    pool: EnginePool,
    request: Value,
) -> Result<Value, String> {
    let mut request = request;
    let request_id = request
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "Yêu cầu engine thiếu mã request.".to_string())?
        .to_owned();
    let command = request
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "Yêu cầu engine thiếu tên lệnh.".to_string())?
        .to_owned();
    if request_id.len() > 128 {
        return Err("Mã request không được dài quá 128 ký tự.".to_string());
    }
    let app_data_dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Không xác định được thư mục dữ liệu FrameForge: {error}"))?;
    let mut cancellation_marker = None;
    if matches!(command.as_str(), "predict_crops" | "auto_label_project") {
        let marker_dir = app_data_dir.join("inference").join("cancel");
        std::fs::create_dir_all(&marker_dir)
            .map_err(|error| format!("Không tạo được thư mục điều khiển tác vụ: {error}"))?;
        let safe_id: String = request_id
            .bytes()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let marker = marker_dir.join(format!("{safe_id}.cancel"));
        let arguments = request
            .get_mut("arguments")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| "Arguments phải là một JSON object.".to_string())?;
        arguments.insert("cancel_file".to_string(), json!(marker));
        cancellation_marker = Some(marker);
    }
    validate_request(&command, request.get("arguments").unwrap_or(&Value::Null))?;
    let request_bytes = serde_json::to_vec(&request).map_err(|error| error.to_string())?;
    if request_bytes.len() > 64 * 1024 * 1024 {
        return Err("Yêu cầu engine vượt giới hạn 64 MiB.".to_string());
    }
    let cancellable = matches!(
        command.as_str(),
        "extract_frames" | "predict_crops" | "auto_label_project" | "find_similar_images"
    );
    if !cancellable {
        return run_pooled_request(&app, &pool, &app_data_dir, &request_id, &request_bytes);
    }
    if jobs
        .0
        .lock()
        .map_err(|_| "Không truy cập được danh sách tác vụ engine.".to_string())?
        .contains_key(&request_id)
    {
        return Err("Mã tác vụ đang được sử dụng.".to_string());
    }

    let (engine_program, engine_script) = engine_invocation(&app)?;
    let mut engine_command = Command::new(engine_program);
    if let Some(script) = engine_script {
        engine_command.arg(script);
    }
    engine_command
        .env("FRAMEFORGE_APP_DATA", &app_data_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_engine_command(&mut engine_command);
    let mut child = engine_command.spawn().map_err(|error| {
        format!("Không chạy được engine tích hợp. Hãy đóng rồi mở lại ứng dụng. ({error})")
    })?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Không mở được kênh nhận dữ liệu từ engine.".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "Không mở được kênh chẩn đoán của engine.".to_string())?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Không mở được kênh gửi lệnh tới engine.".to_string())?;
    if let Err(error) = stdin
        .write_all(&request_bytes)
        .and_then(|_| stdin.write_all(b"\n"))
    {
        let _ = child.kill();
        return Err(format!("Không gửi được yêu cầu tới engine: {error}"));
    }
    drop(stdin);

    let child = Arc::new(Mutex::new(child));
    let cancelled = Arc::new(AtomicBool::new(false));
    if cancellable {
        let mut running = jobs
            .0
            .lock()
            .map_err(|_| "Không đăng ký được tác vụ engine.".to_string())?;
        if running.contains_key(&request_id) {
            if let Ok(mut process) = child.lock() {
                let _ = process.kill();
                let _ = process.wait();
            }
            return Err("Mã tác vụ đang được sử dụng.".to_string());
        }
        running.insert(
            request_id.clone(),
            JobHandle {
                child: child.clone(),
                cancelled: cancelled.clone(),
                cancellation_marker: cancellation_marker.clone(),
            },
        );
    }

    let result = (|| -> Result<Value, String> {
        let stderr_reader = thread::spawn(move || read_engine_diagnostics(stderr));

        let mut final_response = None;
        let mut read_error = None;
        for line in BufReader::new(stdout).lines() {
            match line {
                Ok(line) if line.trim().is_empty() => continue,
                Ok(line) => match serde_json::from_str::<Value>(&line) {
                    Ok(response) => {
                        let response_id = response.get("id").and_then(Value::as_str);
                        if response_id != Some(request_id.as_str()) {
                            read_error = Some("Mã phản hồi không khớp với yêu cầu.".to_string());
                            break;
                        }
                        if let Some(event) = response.get("event") {
                            let _ = app.emit(
                                "engine-progress",
                                json!({"id": request_id, "progress": event}),
                            );
                        } else {
                            final_response = Some(response);
                        }
                    }
                    Err(error) => {
                        read_error = Some(format!("Phản hồi JSON-lines không hợp lệ: {error}"));
                        break;
                    }
                },
                Err(error) => {
                    read_error = Some(format!("Không đọc được phản hồi từ engine: {error}"));
                    break;
                }
            }
        }

        let status = child
            .lock()
            .map_err(|_| "Không truy cập được tiến trình engine.".to_string())?
            .wait()
            .map_err(|error| format!("Không chờ được tiến trình engine: {error}"))?;
        let diagnostics = stderr_reader.join().unwrap_or_default();
        if cancelled.load(Ordering::SeqCst) {
            return Err("Đã hủy tác vụ.".to_string());
        }
        if let Some(error) = read_error {
            return Err(error);
        }
        if !status.success() {
            let detail = diagnostics.trim();
            return Err(if detail.is_empty() {
                format!("Engine thoát với mã {:?}.", status.code())
            } else {
                format!("Engine gặp lỗi: {detail}")
            });
        }

        let response = final_response.ok_or_else(|| {
            if diagnostics.trim().is_empty() {
                "Engine không trả dữ liệu.".to_string()
            } else {
                format!("Engine không trả dữ liệu: {}", diagnostics.trim())
            }
        })?;
        if response.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(response
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("Engine từ chối yêu cầu.")
                .to_string());
        }
        response
            .get("data")
            .cloned()
            .ok_or_else(|| "Phản hồi thành công thiếu trường data.".to_string())
    })();

    if cancellable && let Ok(mut running) = jobs.0.lock() {
        running.remove(&request_id);
    }
    if let Some(marker) = cancellation_marker {
        let _ = std::fs::remove_file(marker);
    }
    result
}

const IMAGE_EXTENSIONS: &[&str] = &["bmp", "jpeg", "jpg", "png", "tif", "tiff", "webp"];

fn is_image_extension(path: &Path) -> bool {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    IMAGE_EXTENSIONS.contains(&extension.as_str())
}

fn require_project(arguments: &serde_json::Map<String, Value>) -> Result<(), String> {
    let path = arguments
        .get("path")
        .and_then(Value::as_str)
        .ok_or("Thiếu đường dẫn dự án.")?;
    validate_existing_project_path(path)
}

fn require_new_project(arguments: &serde_json::Map<String, Value>) -> Result<(), String> {
    let path = arguments
        .get("path")
        .and_then(Value::as_str)
        .ok_or("Thiếu đường dẫn dự án.")?;
    validate_new_project_path(path)
}

fn require_checkpoint(
    arguments: &serde_json::Map<String, Value>,
    key: &str,
    missing_message: &str,
    invalid_message: &str,
) -> Result<(), String> {
    let checkpoint = canonical_existing_path(
        arguments
            .get(key)
            .and_then(Value::as_str)
            .ok_or(missing_message)?,
    )?;
    if !checkpoint.is_file()
        || !checkpoint
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"))
    {
        return Err(invalid_message.to_string());
    }
    Ok(())
}

fn require_image_path(
    arguments: &serde_json::Map<String, Value>,
    key: &str,
    invalid_message: &str,
) -> Result<(), String> {
    let image_path = arguments
        .get(key)
        .and_then(Value::as_str)
        .ok_or("Thiếu đường dẫn ảnh.")?;
    let image_path = validate_media_path(image_path, false)?;
    if !is_image_extension(&image_path) {
        return Err(invalid_message.to_string());
    }
    Ok(())
}

fn require_existing_paths(
    arguments: &serde_json::Map<String, Value>,
    key: &str,
    max_len: usize,
    allow_directory: bool,
    images_only: bool,
    empty_message: &str,
    item_message: &str,
) -> Result<(), String> {
    let paths = arguments
        .get(key)
        .and_then(Value::as_array)
        .filter(|paths| !paths.is_empty() && paths.len() <= max_len)
        .ok_or_else(|| empty_message.to_string())?;
    if paths.len() <= 16 {
        for path in paths {
            let resolved =
                validate_media_path(path.as_str().ok_or(item_message)?, allow_directory)?;
            if images_only && !is_image_extension(&resolved) {
                return Err("Inference chỉ nhận ảnh đã trích xuất.".to_string());
            }
        }
        return Ok(());
    }

    // For large path batches, canonicalize + list each unique parent directory once instead of
    // running canonicalize() + is_dir() + is_file() per file (3 syscalls per file on Windows).
    type DirEntries = HashMap<String, (bool, bool, bool)>;
    let mut dir_cache: HashMap<PathBuf, Option<DirEntries>> = HashMap::new();

    for path in paths {
        let raw = path.as_str().ok_or(item_message)?;
        let candidate = Path::new(raw);
        if !candidate.is_absolute() {
            return Err("Đường dẫn phải là đường dẫn tuyệt đối.".to_string());
        }
        let has_parent_dir = candidate
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir));
        let (Some(parent), Some(file_name)) = (candidate.parent(), candidate.file_name()) else {
            let resolved = validate_media_path(raw, allow_directory)?;
            if images_only && !is_image_extension(&resolved) {
                return Err("Inference chỉ nhận ảnh đã trích xuất.".to_string());
            }
            continue;
        };
        if has_parent_dir {
            let resolved = validate_media_path(raw, allow_directory)?;
            if images_only && !is_image_extension(&resolved) {
                return Err("Inference chỉ nhận ảnh đã trích xuất.".to_string());
            }
            continue;
        }

        let parent_buf = parent.to_path_buf();
        let entries_opt = dir_cache.entry(parent_buf).or_insert_with(|| {
            let canon_parent = canonical_existing_path(&parent.to_string_lossy()).ok()?;
            let rd = std::fs::read_dir(&canon_parent).ok()?;
            let mut map = HashMap::new();
            for entry in rd.flatten() {
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                map.insert(name, (ft.is_dir(), ft.is_file(), ft.is_symlink()));
            }
            Some(map)
        });

        let name_key = file_name.to_string_lossy().to_ascii_lowercase();
        if let Some(entries) = entries_opt
            && let Some(&(is_dir, is_file, is_symlink)) = entries.get(&name_key)
            && !is_symlink
        {
            if is_dir && allow_directory {
                if images_only && !is_image_extension(candidate) {
                    return Err("Inference chỉ nhận ảnh đã trích xuất.".to_string());
                }
                continue;
            }
            if is_file && is_allowed_media_extension(candidate) {
                if images_only && !is_image_extension(candidate) {
                    return Err("Inference chỉ nhận ảnh đã trích xuất.".to_string());
                }
                continue;
            }
            return Err("Nguồn media không tồn tại hoặc có định dạng không hỗ trợ.".to_string());
        }

        let resolved = validate_media_path(raw, allow_directory)?;
        if images_only && !is_image_extension(&resolved) {
            return Err("Inference chỉ nhận ảnh đã trích xuất.".to_string());
        }
    }
    Ok(())
}

fn require_fingerprint(arguments: &serde_json::Map<String, Value>) -> Result<(), String> {
    let fingerprint = arguments
        .get("image_fingerprint")
        .and_then(Value::as_str)
        .ok_or("Thiếu fingerprint ảnh đã preview.")?;
    if fingerprint.len() != 64 || !fingerprint.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("Fingerprint ảnh không hợp lệ.".to_string());
    }
    Ok(())
}

fn optional_bool(
    arguments: &serde_json::Map<String, Value>,
    key: &str,
    invalid_message: &str,
) -> Result<(), String> {
    if arguments.get(key).is_some_and(|value| !value.is_boolean()) {
        return Err(invalid_message.to_string());
    }
    Ok(())
}

fn optional_number(
    arguments: &serde_json::Map<String, Value>,
    key: &str,
    default: f64,
    min: f64,
    max: f64,
    type_message: &str,
    range_message: &str,
) -> Result<f64, String> {
    let value = match arguments.get(key) {
        None => default,
        Some(value) => value
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or(type_message)?,
    };
    if !(min..=max).contains(&value) {
        return Err(range_message.to_string());
    }
    Ok(value)
}

fn validate_inference_thresholds(arguments: &serde_json::Map<String, Value>) -> Result<(), String> {
    for (key, default) in [("confidence_threshold", 0.35), ("iou_threshold", 0.7)] {
        optional_number(
            arguments,
            key,
            default,
            0.0,
            1.0,
            "Confidence threshold và NMS IoU phải là số hữu hạn.",
            "Confidence threshold và NMS IoU phải nằm trong khoảng 0–1.",
        )?;
    }
    Ok(())
}

fn validate_request(command: &str, arguments: &Value) -> Result<(), String> {
    let arguments = arguments
        .as_object()
        .ok_or_else(|| "Arguments phải là một JSON object.".to_string())?;
    match command {
        "health" | "inference_capabilities" | "list_models" | "load_session" => Ok(()),
        "save_session" => {
            if arguments
                .get("project")
                .and_then(Value::as_object)
                .is_none()
                || arguments
                    .get("session")
                    .and_then(Value::as_object)
                    .is_none()
            {
                return Err("Thiếu project hoặc metadata phiên làm việc.".to_string());
            }
            Ok(())
        }
        "predict_crops" => {
            require_checkpoint(
                arguments,
                "checkpoint",
                "Thiếu checkpoint inference.",
                "Chọn model `.onnx` đã đăng ký trong FrameForge.",
            )?;
            require_existing_paths(
                arguments,
                "images",
                500,
                false,
                true,
                "Inference nhận từ 1 đến 500 ảnh mỗi lượt.",
                "Đường dẫn ảnh inference không hợp lệ.",
            )?;
            validate_inference_thresholds(arguments)?;
            if let Some(classes) = arguments.get("class_ids").filter(|value| !value.is_null()) {
                let classes = classes
                    .as_array()
                    .filter(|classes| classes.len() <= 256)
                    .ok_or("Bộ lọc class inference không hợp lệ.")?;
                let mut unique = HashSet::new();
                for class_id in classes {
                    let class_id = class_id
                        .as_u64()
                        .filter(|class_id| *class_id <= u32::MAX as u64)
                        .ok_or("Class ID phải là số nguyên không âm.")?;
                    if !unique.insert(class_id) {
                        return Err("Danh sách class ID không được trùng.".to_string());
                    }
                }
            }
            Ok(())
        }
        "auto_label_project" => {
            require_project(arguments)?;
            require_checkpoint(
                arguments,
                "checkpoint",
                "Thiếu checkpoint inference.",
                "Chọn model `.onnx` đã đăng ký trong FrameForge.",
            )?;
            validate_inference_thresholds(arguments)?;
            optional_bool(arguments, "replace", "Tùy chọn gợi ý lại không hợp lệ.")
        }
        "inspect_sources" => require_existing_paths(
            arguments,
            "paths",
            500,
            true,
            false,
            "Chọn từ 1 đến 500 nguồn media.",
            "Đường dẫn nguồn không hợp lệ.",
        ),
        "image_thumbnails" => {
            let paths = arguments
                .get("paths")
                .and_then(Value::as_array)
                .filter(|paths| !paths.is_empty() && paths.len() <= 64)
                .ok_or("Mỗi lần chỉ tải từ 1 đến 64 thumbnail.")?;
            for path in paths {
                let path = PathBuf::from(path.as_str().ok_or("Đường dẫn thumbnail không hợp lệ.")?);
                if !path.is_absolute() {
                    return Err("Đường dẫn thumbnail phải là đường dẫn tuyệt đối.".to_string());
                }
                if !is_image_extension(&path) {
                    return Err("Thumbnail chỉ dành cho tệp ảnh.".to_string());
                }
            }
            Ok(())
        }
        "preview_frame" => {
            validate_media_path(
                arguments
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("Thiếu đường dẫn media.")?,
                false,
            )?;
            if arguments
                .get("frame_index")
                .and_then(Value::as_u64)
                .is_none()
            {
                return Err("Chỉ số frame phải là số nguyên không âm.".to_string());
            }
            optional_bool(arguments, "lossless", "Tùy chọn preview không hợp lệ.")
        }
        "preview_center_crop" => {
            validate_media_path(
                arguments
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("Thiếu đường dẫn media.")?,
                false,
            )?;
            if arguments
                .get("frame_index")
                .and_then(Value::as_u64)
                .is_none()
            {
                return Err("Chỉ số frame phải là số nguyên không âm.".to_string());
            }
            for (key, maximum) in [("width", UHD_WIDTH), ("height", UHD_HEIGHT)] {
                let size = arguments
                    .get(key)
                    .and_then(Value::as_u64)
                    .ok_or_else(|| format!("Thiếu kích thước crop {key}."))?;
                if !(1..=maximum).contains(&size) {
                    return Err(format!(
                        "Kích thước crop tối đa là {} × {} px (4K UHD).",
                        UHD_WIDTH, UHD_HEIGHT
                    ));
                }
            }
            Ok(())
        }
        "import_yolo_checkpoint" => {
            require_checkpoint(
                arguments,
                "path",
                "Thiếu đường dẫn checkpoint YOLO.",
                "Chọn một model YOLO `.onnx` hợp lệ.",
            )?;
            if arguments.get("trust_source").and_then(Value::as_bool) != Some(true) {
                return Err(
                    "Hãy xác nhận bạn tin cậy nguồn model trước khi nạp tệp `.onnx`.".to_string(),
                );
            }
            Ok(())
        }
        "extract_frames" => {
            require_existing_paths(
                arguments,
                "paths",
                500,
                true,
                false,
                "Chọn ít nhất một nguồn media để trích xuất.",
                "Đường dẫn nguồn không hợp lệ.",
            )?;
            let output = arguments
                .get("output_dir")
                .and_then(Value::as_str)
                .ok_or("Thiếu thư mục đầu ra.")?;
            let requested = PathBuf::from(output);
            let output_path = if requested.exists() {
                canonical_existing_path(output)?
            } else {
                let parent = requested
                    .parent()
                    .filter(|parent| requested.is_absolute() && parent.is_dir())
                    .ok_or("Thư mục đầu ra không hợp lệ.")?;
                canonical_existing_path(&parent.to_string_lossy())?.join(
                    requested
                        .file_name()
                        .ok_or("Thư mục đầu ra không hợp lệ.")?,
                )
            };
            if output_path.exists() && !output_path.is_dir() {
                return Err("Thư mục đầu ra không hợp lệ.".to_string());
            }
            let options = arguments
                .get("options")
                .and_then(Value::as_object)
                .ok_or("Thiếu cài đặt trích xuất.")?;
            let mode = options
                .get("crop_mode")
                .and_then(Value::as_str)
                .unwrap_or("letterbox");
            if !["center", "letterbox", "grid"].contains(&mode) {
                return Err("Chế độ crop chưa khả dụng.".to_string());
            }
            let minimum_size = if mode == "center" { 1 } else { 16 };
            for (key, maximum) in [("output_width", UHD_WIDTH), ("output_height", UHD_HEIGHT)] {
                let size = options
                    .get(key)
                    .and_then(Value::as_u64)
                    .ok_or_else(|| format!("Thiếu kích thước đầu ra {key}."))?;
                if !(minimum_size..=maximum).contains(&size) {
                    return Err(format!(
                        "Kích thước đầu ra phải từ {minimum_size} đến {maximum} px."
                    ));
                }
            }
            Ok(())
        }
        "create_project" | "save_project" => require_new_project(arguments),
        "save_annotations" => {
            require_project(arguments)?;
            require_image_path(arguments, "image_path", "Chỉ lưu nhãn cho tệp ảnh.")?;
            if arguments
                .get("annotations")
                .and_then(Value::as_array)
                .is_none_or(|annotations| annotations.len() > 10000)
            {
                return Err("Danh sách nhãn phải có tối đa 10000 box.".to_string());
            }
            require_fingerprint(arguments)?;
            if !matches!(
                arguments.get("status").and_then(Value::as_str),
                Some("ready" | "reviewed")
            ) {
                return Err("Trạng thái ảnh không hợp lệ.".to_string());
            }
            Ok(())
        }
        "save_ai_suggestions" => {
            require_project(arguments)?;
            require_image_path(arguments, "image_path", "Chỉ lưu gợi ý cho tệp ảnh.")?;
            require_checkpoint(
                arguments,
                "checkpoint",
                "Thiếu checkpoint inference.",
                "Chọn model `.onnx` đã đăng ký trong FrameForge.",
            )?;
            if arguments
                .get("predictions")
                .and_then(Value::as_array)
                .is_none_or(|predictions| predictions.len() > 300)
            {
                return Err("Danh sách gợi ý phải có tối đa 300 box.".to_string());
            }
            require_fingerprint(arguments)?;
            if let Some(value) = arguments.get("skipped_large_objects")
                && value.as_u64().is_none_or(|count| count > 300)
            {
                return Err("Số box bị bỏ qua do chạm biên crop không hợp lệ.".to_string());
            }
            optional_bool(arguments, "replace", "Tùy chọn gợi ý lại không hợp lệ.")
        }
        "find_similar_images" => {
            require_project(arguments)?;
            for key in ["filter_duplicates", "filter_blurry"] {
                optional_bool(arguments, key, "Tùy chọn bộ lọc không hợp lệ.")?;
            }
            for (key, default, maximum) in [
                ("similarity_threshold", 5.0, 100.0),
                ("blur_threshold", 60.0, 100000.0),
            ] {
                optional_number(
                    arguments,
                    key,
                    default,
                    0.0,
                    maximum,
                    "Ngưỡng lọc ảnh không hợp lệ.",
                    "Ngưỡng lọc ảnh không hợp lệ.",
                )?;
            }
            Ok(())
        }
        "delete_images" => {
            require_project(arguments)?;
            let images = arguments
                .get("image_paths")
                .and_then(Value::as_array)
                .filter(|images| !images.is_empty() && images.len() <= 10000)
                .ok_or("Hãy chọn từ 1 đến 10000 ảnh để xóa.")?;
            for image in images {
                let image = image.as_str().ok_or("Đường dẫn ảnh không hợp lệ.")?;
                if !Path::new(image).is_absolute() {
                    return Err("Đường dẫn ảnh phải là đường dẫn tuyệt đối.".to_string());
                }
            }
            Ok(())
        }
        "delete_model" => {
            arguments
                .get("run_id")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty() && value.len() <= 128)
                .ok_or("Mã model không hợp lệ.")?;
            Ok(())
        }
        "relocate_images" => {
            require_project(arguments)?;
            if let Some(root) = arguments.get("root").filter(|root| !root.is_null()) {
                let root = root.as_str().ok_or("Thư mục ảnh không hợp lệ.")?;
                if !Path::new(root).is_absolute() || !canonical_existing_path(root)?.is_dir() {
                    return Err("Thư mục ảnh không hợp lệ.".to_string());
                }
            }
            Ok(())
        }
        "review_images" => {
            require_project(arguments)?;
            let images = arguments
                .get("image_paths")
                .and_then(Value::as_array)
                .filter(|images| !images.is_empty() && images.len() <= 1_000_000)
                .ok_or("Hãy chọn từ 1 đến 1000000 ảnh để duyệt.")?;
            if images.iter().any(|image| {
                image
                    .as_str()
                    .is_none_or(|image| !Path::new(image).is_absolute())
            }) {
                return Err("Đường dẫn ảnh phải là đường dẫn tuyệt đối.".to_string());
            }
            Ok(())
        }
        "import_images" => {
            require_project(arguments)?;
            require_existing_paths(
                arguments,
                "paths",
                10000,
                true,
                false,
                "Hãy chọn từ 1 đến 10000 ảnh hoặc thư mục.",
                "Đường dẫn ảnh không hợp lệ.",
            )?;
            for flag in ["mark_reviewed", "dry_run"] {
                optional_bool(arguments, flag, "Tùy chọn nhập ảnh không hợp lệ.")?;
            }
            Ok(())
        }
        "import_labelme_folder" => {
            require_project(arguments)?;
            let folder = canonical_existing_path(
                arguments
                    .get("folder")
                    .and_then(Value::as_str)
                    .ok_or("Thiếu thư mục LabelMe/X-AnyLabeling.")?,
            )?;
            if !folder.is_dir() {
                return Err("Hãy chọn thư mục chứa ảnh và JSON LabelMe/X-AnyLabeling.".to_string());
            }
            optional_bool(
                arguments,
                "mark_reviewed",
                "Tùy chọn đánh dấu đã review không hợp lệ.",
            )
        }
        "set_project_classes" => {
            require_project(arguments)?;
            let names = arguments
                .get("class_names")
                .and_then(Value::as_array)
                .filter(|names| !names.is_empty() && names.len() <= 1000)
                .ok_or("Danh sách class phải có từ 1 đến 1000 tên.")?;
            if names.iter().any(|name| {
                name.as_str()
                    .is_none_or(|value| value.trim().is_empty() || value.chars().count() > 200)
            }) {
                return Err("Tên class phải là chuỗi không rỗng, tối đa 200 ký tự.".to_string());
            }
            Ok(())
        }
        "review_ai_negative_candidate" => {
            require_project(arguments)?;
            arguments
                .get("candidate_id")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty() && value.len() <= 128)
                .ok_or("Mã candidate không hợp lệ.")?;
            let action = arguments
                .get("action")
                .and_then(Value::as_str)
                .ok_or("Thiếu thao tác review candidate.")?;
            if !matches!(action, "confirmed_negative" | "rejected") {
                return Err("Thao tác review candidate không hợp lệ.".to_string());
            }
            if action == "confirmed_negative" {
                require_fingerprint(arguments)?;
            }
            Ok(())
        }
        "validate_dataset" | "export_yolo_dataset" => {
            require_project(arguments)?;
            let mode = arguments
                .get("split_mode")
                .and_then(Value::as_str)
                .unwrap_or("source");
            if !["source", "segment"].contains(&mode) {
                return Err("Cách chia dataset không hợp lệ.".to_string());
            }
            let train = optional_number(
                arguments,
                "train_ratio",
                0.8,
                0.0,
                1.0,
                "Tỷ lệ train/val/test phải từ 0 đến 1.",
                "Tỷ lệ train/val/test phải từ 0 đến 1.",
            )?;
            let val = optional_number(
                arguments,
                "val_ratio",
                0.1,
                0.0,
                1.0,
                "Tỷ lệ train/val/test phải từ 0 đến 1.",
                "Tỷ lệ train/val/test phải từ 0 đến 1.",
            )?;
            let test = optional_number(
                arguments,
                "test_ratio",
                0.1,
                0.0,
                1.0,
                "Tỷ lệ train/val/test phải từ 0 đến 1.",
                "Tỷ lệ train/val/test phải từ 0 đến 1.",
            )?;
            if train <= 0.0 || (train + val + test - 1.0).abs() > 1e-6 {
                return Err("Tổng tỷ lệ phải bằng 100% và train phải lớn hơn 0%.".to_string());
            }
            optional_number(
                arguments,
                "negative_ratio",
                0.1,
                0.0,
                1.0,
                "Tỷ lệ ảnh negative phải là số từ 0 đến 100%.",
                "Tỷ lệ ảnh negative phải từ 0 đến 100%.",
            )?;
            if let Some(value) = arguments.get("required_class_ids") {
                let ids = value
                    .as_array()
                    .ok_or("Danh sách class bắt buộc không hợp lệ.")?;
                if ids.len() > 1000 || ids.iter().any(|id| id.as_u64().is_none()) {
                    return Err("Danh sách class bắt buộc không hợp lệ.".to_string());
                }
            }
            let seed = arguments.get("seed").and_then(Value::as_u64).unwrap_or(42);
            if seed > u32::MAX as u64 {
                return Err("Seed phải nằm trong khoảng 0 đến 4294967295.".to_string());
            }
            optional_number(
                arguments,
                "segment_seconds",
                30.0,
                1.0,
                3600.0,
                "Độ dài đoạn video phải từ 1 đến 3600 giây.",
                "Độ dài đoạn video phải từ 1 đến 3600 giây.",
            )?;
            if command == "export_yolo_dataset" {
                let output = arguments
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .ok_or("Thiếu thư mục export dataset.")?;
                if !canonical_existing_path(output)?.is_dir() {
                    return Err("Thư mục export dataset không hợp lệ.".to_string());
                }
            }
            Ok(())
        }
        "load_project" => {
            require_project(arguments)?;
            optional_bool(arguments, "compact", "Tùy chọn tải dự án không hợp lệ.")
        }
        _ => Err("Lệnh engine không được phép.".to_string()),
    }
}

fn is_allowed_media_extension(path: &Path) -> bool {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let allowed = [
        "avi", "bmp", "jpeg", "jpg", "mkv", "mov", "mp4", "png", "tif", "tiff", "webp", "webm",
    ];
    allowed.contains(&extension.as_str())
}

fn validate_media_path(value: &str, allow_directory: bool) -> Result<PathBuf, String> {
    let path = canonical_existing_path(value)?;
    if path.is_dir() && allow_directory {
        return Ok(path);
    }
    if path.is_file() && is_allowed_media_extension(&path) {
        Ok(path)
    } else {
        Err("Nguồn media không tồn tại hoặc có định dạng không hỗ trợ.".to_string())
    }
}

fn canonical_existing_path(value: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(value);
    if !path.is_absolute() {
        return Err("Đường dẫn phải là đường dẫn tuyệt đối.".to_string());
    }
    path.canonicalize()
        .map_err(|error| format!("Đường dẫn không hợp lệ: {error}"))
}

fn validate_new_project_path(value: &str) -> Result<(), String> {
    let path = PathBuf::from(value);
    if !path.is_absolute()
        || !path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("ffproj"))
    {
        return Err("Tệp dự án phải là đường dẫn tuyệt đối có đuôi .ffproj.".to_string());
    }
    let parent = path
        .parent()
        .filter(|parent| parent.is_dir())
        .ok_or_else(|| "Thư mục dự án không tồn tại.".to_string())?;
    parent
        .canonicalize()
        .map_err(|error| format!("Không xác định được thư mục dự án: {error}"))?;
    Ok(())
}

fn validate_existing_project_path(value: &str) -> Result<(), String> {
    let path = canonical_existing_path(value)?;
    if path.is_file()
        && path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("ffproj"))
    {
        Ok(())
    } else {
        Err("Hãy chọn một tệp dự án .ffproj hợp lệ.".to_string())
    }
}

fn engine_binary_path(resource_dir: &Path) -> PathBuf {
    resource_dir
        .join("engine-runtime")
        .join("frameforge-engine")
        .join("frameforge-engine.exe")
}

fn engine_invocation(app: &AppHandle) -> Result<(PathBuf, Option<PathBuf>), String> {
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|error| format!("Không xác định được thư mục tài nguyên: {error}"))?;
    let bundled_engine = engine_binary_path(&resource_dir);
    if bundled_engine.is_file() {
        return Ok((bundled_engine, None));
    }

    if !cfg!(debug_assertions) {
        return Err("Không tìm thấy engine tích hợp trong app bundle.".to_string());
    }

    let root = project_root();
    for profile in ["release", "debug"] {
        let rust_engine = root
            .join("engine-rs")
            .join("target")
            .join(profile)
            .join("frameforge-engine.exe");
        if rust_engine.is_file() {
            return Ok((rust_engine, None));
        }
    }

    Err(
        "Không tìm thấy engine Rust (`engine-rs/target/{release,debug}/frameforge-engine.exe`). Hãy chạy `pnpm build:engine` trước."
            .to_string(),
    )
}

fn configure_engine_command(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    // CREATE_NO_WINDOW: the engine runs without a console window.
    command.creation_flags(0x08000000);
}

fn project_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(EngineJobs::default())
        .manage(EnginePool::default())
        .manage(AllowedOpenRoots::default())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            engine_request,
            cancel_engine_request,
            open_directory
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_ENGINE_DIAGNOSTIC_BYTES, engine_binary_path, read_engine_diagnostics,
        validate_open_directory, validate_request,
    };
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    #[test]
    fn packaged_engine_path_is_inside_app_resources() {
        let path = engine_binary_path(Path::new("/app/Resources"));
        assert_eq!(
            path,
            PathBuf::from("/app/Resources/engine-runtime/frameforge-engine")
                .join("frameforge-engine.exe")
        );
    }

    #[test]
    fn image_import_takes_existing_absolute_paths() {
        let root = std::env::temp_dir().join(format!("ff-images-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let project = root.join("p.ffproj");
        std::fs::write(&project, b"").unwrap();
        let project = project.to_string_lossy().into_owned();
        let folder = root.to_string_lossy().into_owned();
        let request = |paths: Value, dry_run: Value| {
            validate_request(
                "import_images",
                &json!({"path": project, "paths": paths, "dry_run": dry_run}),
            )
        };
        assert!(request(json!([folder]), json!(true)).is_ok());
        assert!(request(json!([]), json!(true)).is_err());
        assert!(request(json!(["relative/folder"]), json!(false)).is_err());
        assert!(
            request(json!([project]), json!(false)).is_err(),
            "a project is not an image"
        );
        assert!(request(json!([folder]), json!("yes")).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn labelme_import_needs_a_project_and_a_folder() {
        let root = std::env::temp_dir().join(format!("ff-labelme-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let project = root.join("p.ffproj");
        std::fs::write(&project, b"").unwrap();
        let folder = root.to_string_lossy().into_owned();
        let project = project.to_string_lossy().into_owned();
        let request = |folder: &str, reviewed: Value| {
            validate_request(
                "import_labelme_folder",
                &json!({"path": project, "folder": folder, "mark_reviewed": reviewed}),
            )
        };
        assert!(request(&folder, json!(true)).is_ok());
        assert!(
            request(&project, json!(true)).is_err(),
            "a file is not a folder"
        );
        assert!(request(&folder, json!("yes")).is_err());
        assert!(request("relative/folder", json!(false)).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn bulk_review_takes_absolute_image_paths() {
        let root = std::env::temp_dir().join(format!("ff-review-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let project = root.join("p.ffproj");
        std::fs::write(&project, b"").unwrap();
        let project = project.to_string_lossy().into_owned();
        let image = root.join("a.png").to_string_lossy().into_owned();
        let request = |images: Value| {
            validate_request(
                "review_images",
                &json!({"path": project, "image_paths": images}),
            )
        };
        assert!(request(json!([image])).is_ok());
        assert!(request(json!([])).is_err());
        assert!(request(json!(["relative.png"])).is_err());
        assert!(request(json!([1])).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn relocation_takes_an_optional_absolute_image_folder() {
        let root = std::env::temp_dir().join(format!("ff-relocate-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let project = root.join("p.ffproj");
        std::fs::write(&project, b"").unwrap();
        let project = project.to_string_lossy().into_owned();
        let folder = root.to_string_lossy().into_owned();
        assert!(validate_request("relocate_images", &json!({"path": project})).is_ok());
        assert!(
            validate_request("relocate_images", &json!({"path": project, "root": folder})).is_ok()
        );
        assert!(
            validate_request(
                "relocate_images",
                &json!({"path": project, "root": "relative"})
            )
            .is_err()
        );
        assert!(
            validate_request(
                "relocate_images",
                &json!({"path": project, "root": project})
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn engine_diagnostics_are_bounded_and_the_pipe_is_drained() {
        let contents = vec![b'x'; MAX_ENGINE_DIAGNOSTIC_BYTES + 8192];
        let mut reader = Cursor::new(contents);

        let diagnostics = read_engine_diagnostics(&mut reader);

        assert_eq!(
            reader.position(),
            (MAX_ENGINE_DIAGNOSTIC_BYTES + 8192) as u64
        );
        assert!(diagnostics.starts_with(&"x".repeat(MAX_ENGINE_DIAGNOSTIC_BYTES)));
        assert!(diagnostics.ends_with("[Đã rút gọn log engine vượt 256 KiB.]"));
    }

    #[test]
    fn open_directory_only_accepts_existing_dirs_inside_allowed_roots() {
        let base = std::env::temp_dir().join(format!("ff-open-dir-{}", std::process::id()));
        let allowed_root = base.join("project_dir");
        let child_dir = allowed_root.join("frames");
        let outside_dir = base.join("outside");
        std::fs::create_dir_all(&child_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        let file_inside = allowed_root.join("a.txt");
        std::fs::write(&file_inside, b"hi").unwrap();

        let mut roots = HashSet::new();
        roots.insert(dunce::canonicalize(&allowed_root).unwrap());

        assert!(validate_open_directory(&allowed_root.to_string_lossy(), &roots).is_ok());
        let opened = validate_open_directory(&child_dir.to_string_lossy(), &roots).unwrap();
        // Explorer receives this path: it must be a plain `C:\...` path, not a `\\?\` verbatim one.
        assert!(!opened.to_string_lossy().starts_with(r"\\?\"));
        assert!(validate_open_directory(&outside_dir.to_string_lossy(), &roots).is_err());
        assert!(validate_open_directory(&file_inside.to_string_lossy(), &roots).is_err());
        assert!(
            validate_open_directory(&allowed_root.join("missing").to_string_lossy(), &roots)
                .is_err()
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn all_allowlisted_commands_validate_good_and_bad_requests() {
        let base = std::env::temp_dir().join(format!("ff-validate-all-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let project = base.join("demo.ffproj");
        std::fs::write(&project, b"").unwrap();
        let new_project = base.join("fresh.ffproj");
        let image = base.join("frame.png");
        std::fs::write(&image, b"png").unwrap();
        let checkpoint = base.join("model.onnx");
        std::fs::write(&checkpoint, b"onnx").unwrap();
        let text_file = base.join("note.txt");
        std::fs::write(&text_file, b"txt").unwrap();

        let proj_s = project.to_string_lossy().into_owned();
        let new_proj_s = new_project.to_string_lossy().into_owned();
        let img_s = image.to_string_lossy().into_owned();
        let pt_s = checkpoint.to_string_lossy().into_owned();
        let txt_s = text_file.to_string_lossy().into_owned();
        let dir_s = base.to_string_lossy().into_owned();
        let fp = "a".repeat(64);

        // Zero-arg commands & unknown command
        for cmd in [
            "health",
            "inference_capabilities",
            "list_models",
            "load_session",
        ] {
            assert!(validate_request(cmd, &json!({})).is_ok(), "{cmd}");
            assert!(
                validate_request(cmd, &json!("not-object")).is_err(),
                "{cmd}"
            );
        }
        assert!(validate_request("unknown_cmd", &json!({})).is_err());

        // save_session
        assert!(validate_request("save_session", &json!({"project": {}, "session": {}})).is_ok());
        assert!(validate_request("save_session", &json!({"project": {}})).is_err());

        // predict_crops
        assert!(
            validate_request(
                "predict_crops",
                &json!({"checkpoint": pt_s, "images": [img_s]})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "predict_crops",
                &json!({"checkpoint": txt_s, "images": [img_s]})
            )
            .is_err()
        );
        assert!(
            validate_request(
                "predict_crops",
                &json!({"checkpoint": pt_s, "images": [img_s], "confidence_threshold": 1.5})
            )
            .is_err()
        );
        assert!(
            validate_request(
                "predict_crops",
                &json!({"checkpoint": pt_s, "images": [img_s], "class_ids": [0, 0]})
            )
            .is_err()
        );

        // auto_label_project
        assert!(
            validate_request(
                "auto_label_project",
                &json!({"path": proj_s, "checkpoint": pt_s, "replace": true})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "auto_label_project",
                &json!({"path": proj_s, "checkpoint": pt_s, "replace": "yes"})
            )
            .is_err()
        );
        assert!(
            validate_request(
                "auto_label_project",
                &json!({"path": proj_s, "checkpoint": pt_s, "iou_threshold": -0.1})
            )
            .is_err()
        );

        // inspect_sources
        assert!(validate_request("inspect_sources", &json!({"paths": [img_s, dir_s]})).is_ok());
        assert!(validate_request("inspect_sources", &json!({"paths": []})).is_err());

        // image_thumbnails
        assert!(validate_request("image_thumbnails", &json!({"paths": [img_s]})).is_ok());
        assert!(validate_request("image_thumbnails", &json!({"paths": [txt_s]})).is_err());
        assert!(validate_request("image_thumbnails", &json!({"paths": ["rel.png"]})).is_err());

        // preview_frame
        assert!(
            validate_request(
                "preview_frame",
                &json!({"path": img_s, "frame_index": 0, "lossless": true})
            )
            .is_ok()
        );
        assert!(
            validate_request("preview_frame", &json!({"path": img_s, "frame_index": -1})).is_err()
        );
        assert!(
            validate_request(
                "preview_frame",
                &json!({"path": img_s, "frame_index": 0, "lossless": 1})
            )
            .is_err()
        );

        // preview_center_crop
        assert!(
            validate_request(
                "preview_center_crop",
                &json!({"path": img_s, "frame_index": 0, "width": 320, "height": 320})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "preview_center_crop",
                &json!({"path": img_s, "frame_index": 0, "width": 4000, "height": 320})
            )
            .is_err()
        );

        // import_yolo_checkpoint
        assert!(
            validate_request(
                "import_yolo_checkpoint",
                &json!({"path": pt_s, "trust_source": true})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "import_yolo_checkpoint",
                &json!({"path": pt_s, "trust_source": false})
            )
            .is_err()
        );

        // extract_frames
        let new_out = base.join("frames_new").to_string_lossy().into_owned();
        assert!(
            validate_request(
                "extract_frames",
                &json!({
                    "paths": [img_s],
                    "output_dir": new_out,
                    "options": {"crop_mode": "center", "output_width": 320, "output_height": 320}
                })
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "extract_frames",
                &json!({
                    "paths": [img_s],
                    "output_dir": txt_s,
                    "options": {"crop_mode": "center", "output_width": 320, "output_height": 320}
                })
            )
            .is_err()
        );
        assert!(
            validate_request(
                "extract_frames",
                &json!({
                    "paths": [img_s],
                    "output_dir": dir_s,
                    "options": {"crop_mode": "letterbox", "output_width": 8, "output_height": 320}
                })
            )
            .is_err()
        );

        // create_project & save_project
        assert!(validate_request("create_project", &json!({"path": new_proj_s})).is_ok());
        assert!(validate_request("create_project", &json!({"path": txt_s})).is_err());
        assert!(validate_request("save_project", &json!({"path": proj_s})).is_ok());
        assert!(validate_request("save_project", &json!({"path": "relative.ffproj"})).is_err());

        // save_annotations
        assert!(validate_request("save_annotations", &json!({
            "path": proj_s, "image_path": img_s, "annotations": [], "image_fingerprint": fp, "status": "reviewed"
        })).is_ok());
        assert!(validate_request("save_annotations", &json!({
            "path": proj_s, "image_path": img_s, "annotations": [], "image_fingerprint": "short", "status": "reviewed"
        })).is_err());

        // save_ai_suggestions
        assert!(validate_request("save_ai_suggestions", &json!({
            "path": proj_s, "image_path": img_s, "checkpoint": pt_s, "predictions": [], "image_fingerprint": fp, "skipped_large_objects": 0, "replace": false
        })).is_ok());
        assert!(validate_request("save_ai_suggestions", &json!({
            "path": proj_s, "image_path": img_s, "checkpoint": pt_s, "predictions": [], "image_fingerprint": fp, "skipped_large_objects": 500
        })).is_err());

        // find_similar_images
        assert!(validate_request("find_similar_images", &json!({"path": proj_s, "filter_duplicates": true, "similarity_threshold": 5.0, "blur_threshold": 60.0})).is_ok());
        assert!(
            validate_request(
                "find_similar_images",
                &json!({"path": proj_s, "similarity_threshold": 150.0})
            )
            .is_err()
        );

        // delete_images
        assert!(
            validate_request(
                "delete_images",
                &json!({"path": proj_s, "image_paths": [img_s]})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "delete_images",
                &json!({"path": proj_s, "image_paths": ["rel.png"]})
            )
            .is_err()
        );

        // delete_model
        assert!(validate_request("delete_model", &json!({"run_id": "run-1"})).is_ok());
        assert!(validate_request("delete_model", &json!({"run_id": ""})).is_err());

        // set_project_classes
        assert!(
            validate_request(
                "set_project_classes",
                &json!({"path": proj_s, "class_names": ["head", "body"]})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "set_project_classes",
                &json!({"path": proj_s, "class_names": [""]})
            )
            .is_err()
        );

        // review_ai_negative_candidate
        assert!(validate_request("review_ai_negative_candidate", &json!({"path": proj_s, "candidate_id": "c1", "action": "confirmed_negative", "image_fingerprint": fp})).is_ok());
        assert!(
            validate_request(
                "review_ai_negative_candidate",
                &json!({"path": proj_s, "candidate_id": "c1", "action": "rejected"})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "review_ai_negative_candidate",
                &json!({"path": proj_s, "candidate_id": "c1", "action": "confirmed_negative"})
            )
            .is_err()
        );

        // validate_dataset & export_yolo_dataset
        assert!(validate_request("validate_dataset", &json!({"path": proj_s, "train_ratio": 0.8, "val_ratio": 0.1, "test_ratio": 0.1, "negative_ratio": 0.1, "required_class_ids": [0]})).is_ok());
        assert!(
            validate_request(
                "validate_dataset",
                &json!({"path": proj_s, "train_ratio": 0.5, "val_ratio": 0.1, "test_ratio": 0.1})
            )
            .is_err()
        );
        assert!(
            validate_request(
                "export_yolo_dataset",
                &json!({"path": proj_s, "output_dir": dir_s})
            )
            .is_ok()
        );
        assert!(
            validate_request(
                "export_yolo_dataset",
                &json!({"path": proj_s, "output_dir": txt_s})
            )
            .is_err()
        );

        // load_project
        assert!(validate_request("load_project", &json!({"path": proj_s})).is_ok());
        assert!(
            validate_request("load_project", &json!({"path": proj_s, "compact": true})).is_ok()
        );
        assert!(
            validate_request("load_project", &json!({"path": proj_s, "compact": "yes"})).is_err()
        );
        assert!(validate_request("load_project", &json!({"path": txt_s})).is_err());

        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn large_path_array_validation_is_fast_and_strict() {
        let base = std::env::temp_dir().join(format!("ff-t7-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let img_dir = base.join("frames");
        std::fs::create_dir_all(&img_dir).unwrap();
        let proj = base.join("p.ffproj");
        std::fs::write(&proj, b"").unwrap();
        let proj_s = proj.to_string_lossy().into_owned();

        let count = 2000usize;
        let mut paths = Vec::with_capacity(count);
        for i in 0..count {
            let p = img_dir.join(format!("frame_{i:05}.png"));
            std::fs::write(&p, b"").unwrap();
            paths.push(Value::String(p.to_string_lossy().into_owned()));
        }

        let t0 = std::time::Instant::now();
        let ok = validate_request("import_images", &json!({"path": proj_s, "paths": paths}));
        let import_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(ok.is_ok(), "import_images failed: {ok:?}");

        // Reject bad extension even in large batch
        let bad_txt = img_dir.join("note.txt");
        std::fs::write(&bad_txt, b"").unwrap();
        let mut bad_paths = paths.clone();
        bad_paths.push(Value::String(bad_txt.to_string_lossy().into_owned()));
        assert!(
            validate_request(
                "import_images",
                &json!({"path": proj_s, "paths": bad_paths})
            )
            .is_err()
        );

        // Reject missing file even in large batch
        let mut missing_paths = paths.clone();
        missing_paths.push(Value::String(
            img_dir.join("missing.png").to_string_lossy().into_owned(),
        ));
        assert!(
            validate_request(
                "import_images",
                &json!({"path": proj_s, "paths": missing_paths})
            )
            .is_err()
        );

        // Reject relative path even in large batch
        let mut rel_paths = paths;
        rel_paths.push(Value::String("relative.png".to_string()));
        assert!(
            validate_request(
                "import_images",
                &json!({"path": proj_s, "paths": rel_paths})
            )
            .is_err()
        );

        // review_images with 100,000 paths
        let review_paths: Vec<Value> = (0..100_000)
            .map(|i| {
                Value::String(
                    img_dir
                        .join(format!("img_{i:06}.png"))
                        .to_string_lossy()
                        .into_owned(),
                )
            })
            .collect();
        let t1 = std::time::Instant::now();
        let rev_ok = validate_request(
            "review_images",
            &json!({"path": proj_s, "image_paths": review_paths}),
        );
        let review_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(rev_ok.is_ok(), "review_images failed: {rev_ok:?}");

        println!(
            "[T7] import_images ({count} files): {import_ms:.2} ms | review_images (100,000 paths): {review_ms:.2} ms"
        );
        assert!(
            review_ms < 1000.0,
            "review_images (100k) took {review_ms:.2} ms"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
