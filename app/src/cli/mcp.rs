//! Model Context Protocol over stdin/stdout: the commands of the command line offered as tools.

use std::cell::Cell;
use std::collections::HashSet;
use std::io::{BufRead, Cursor, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::Duration;

use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::{RgbImage, imageops};
use serde_json::{Map, Value, json};

use super::spec::{Hooks, Spec, commands};
use super::{CliError, execute};
use crate::ui::extract::options::ExtractionProgress;

/// Newest first; a client asking for anything else is offered the first.
const PROTOCOL_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// Longest side of a picture sent to the client.
const MAX_PICTURE_EDGE: u32 = 1600;

const INSTRUCTIONS: &str = "\
FrameForge tạo dataset YOLO từ video và ảnh trong một thư mục. Thứ tự thường dùng: status → extract \
(ai=true chỉ giữ ảnh có đối tượng) → label → view với filter=pending để nhìn box → boxes để sửa ảnh \
sai → review ảnh đúng → check → export. Gợi ý AI chỉ vào dataset sau khi được duyệt, và model có thể \
nhầm: hãy xem ảnh trước khi duyệt. Dùng đường dẫn đầy đủ. App đang mở cùng thư mục tự cập nhật theo.";

/// Calls received and not answered yet.
#[derive(Default)]
struct Pending {
    waiting: HashSet<String>,
    cancelled: HashSet<String>,
    /// The call being carried out and the file that stops it.
    running: Option<(String, PathBuf)>,
}

#[derive(Default)]
struct Calls(Mutex<Pending>);

impl Calls {
    fn lock(&self) -> MutexGuard<'_, Pending> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn cancel(&self, id: &str) {
        let mut pending = self.lock();
        if !pending.waiting.contains(id) {
            return;
        }
        pending.cancelled.insert(id.to_owned());
        if let Some((running, stop)) = &pending.running
            && running == id
        {
            let _ = std::fs::write(stop, b"cancel");
        }
    }

    fn cancel_all(&self) {
        let waiting: Vec<String> = self.lock().waiting.iter().cloned().collect();
        for id in waiting {
            self.cancel(&id);
        }
    }

    /// Returns false when the call was cancelled before it began.
    fn begin(&self, id: &str, stop: PathBuf) -> bool {
        let mut pending = self.lock();
        pending.running = Some((id.to_owned(), stop));
        !pending.cancelled.contains(id)
    }

    /// Returns whether the client still wants the answer.
    fn finish(&self, id: &str) -> bool {
        let mut pending = self.lock();
        pending.running = None;
        pending.waiting.remove(id);
        !pending.cancelled.remove(id)
    }
}

struct Call {
    id: Value,
    params: Value,
}

fn send<W: Write>(output: &Mutex<W>, message: &Value) {
    let mut output = output.lock().unwrap_or_else(PoisonError::into_inner);
    let _ = writeln!(output, "{message}");
    let _ = output.flush();
}

fn answer(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn refusal(id: &Value, code: i32, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

pub fn run() {
    let input = std::io::BufReader::new(std::io::stdin());
    serve(input, std::io::stdout(), |calls| {
        // The client is gone: let short calls finish, then stop a long one.
        std::thread::sleep(Duration::from_secs(5));
        calls.cancel_all();
        std::thread::sleep(Duration::from_secs(20));
        std::process::exit(0);
    });
}

/// Serves until `input` ends and every received call is answered. `closed` runs on the reading
/// thread once the client hangs up.
fn serve<W: Write + Send + 'static>(
    input: impl BufRead + Send + 'static,
    output: W,
    closed: impl FnOnce(&Calls) + Send + 'static,
) {
    let output = Arc::new(Mutex::new(output));
    let calls = Arc::new(Calls::default());
    let (queue, received) = mpsc::channel::<Call>();
    {
        // Reading on its own thread keeps ping and cancel working during a long call.
        let (output, calls) = (Arc::clone(&output), Arc::clone(&calls));
        std::thread::spawn(move || {
            for line in input.lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                if let Some(reply) = receive(&line, &calls, &queue) {
                    send(&output, &reply);
                }
            }
            drop(queue);
            closed(&calls);
        });
    }
    let tools = commands();
    for (number, call) in received.into_iter().enumerate() {
        let key = call.id.to_string();
        let stop = stop_file(number);
        let _ = std::fs::remove_file(&stop);
        let reply = calls
            .begin(&key, stop.clone())
            .then(|| run_tool(&tools, &call, stop.clone(), &output));
        let wanted = calls.finish(&key);
        let _ = std::fs::remove_file(&stop);
        if let Some(reply) = reply.filter(|_| wanted) {
            send(&output, &reply);
        }
    }
}

/// The engine only accepts stop files from this directory.
fn stop_file(number: usize) -> PathBuf {
    let dir = frameforge_engine::util::app_data_dir()
        .join("inference")
        .join("cancel");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{}-mcp-{number}.cancel", std::process::id()))
}

/// Handles one message; tool calls are queued and answered later.
fn receive(line: &str, calls: &Calls, queue: &mpsc::Sender<Call>) -> Option<Value> {
    let Ok(message) = serde_json::from_str::<Value>(line) else {
        return Some(refusal(&Value::Null, -32700, "Parse error"));
    };
    let id = message.get("id").filter(|id| !id.is_null());
    let params = message.get("params").cloned().unwrap_or_default();
    let Some(method) = message.get("method").and_then(Value::as_str) else {
        // Answers to requests this server never makes need no reply.
        let is_answer = message.get("result").is_some() || message.get("error").is_some();
        return (!is_answer)
            .then(|| refusal(id.unwrap_or(&Value::Null), -32600, "Invalid Request"));
    };
    let Some(id) = id else {
        if method == "notifications/cancelled"
            && let Some(request) = params.get("requestId")
        {
            calls.cancel(&request.to_string());
        }
        return None;
    };
    match method {
        "initialize" => {
            let asked = params["protocolVersion"].as_str().unwrap_or_default();
            let version = PROTOCOL_VERSIONS
                .iter()
                .find(|known| **known == asked)
                .unwrap_or(&PROTOCOL_VERSIONS[0]);
            Some(answer(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "frameforge", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": INSTRUCTIONS,
                }),
            ))
        }
        "ping" => Some(answer(id, json!({}))),
        "tools/list" => {
            let tools: Vec<Value> = commands()
                .iter()
                .filter(|c| !c.command_line_only)
                .map(Spec::tool)
                .collect();
            Some(answer(id, json!({ "tools": tools })))
        }
        "tools/call" => {
            calls.lock().waiting.insert(id.to_string());
            let call = Call {
                id: id.clone(),
                params,
            };
            let _ = queue.send(call);
            None
        }
        _ => Some(refusal(id, -32601, "Method not found")),
    }
}

fn run_tool<W: Write + Send + 'static>(
    tools: &[Spec],
    call: &Call,
    stop: PathBuf,
    output: &Arc<Mutex<W>>,
) -> Value {
    let name = call.params["name"].as_str().unwrap_or_default();
    let Some(tool) = tools
        .iter()
        .find(|t| !t.command_line_only && t.tool_name() == name)
    else {
        return refusal(&call.id, -32602, &format!("Unknown tool: {name}"));
    };
    let empty = Map::new();
    let arguments = call.params["arguments"].as_object().unwrap_or(&empty);
    let result = tool.read_json(arguments).and_then(|mut args| {
        args.hooks = Hooks {
            progress: progress_reporter(&call.params["_meta"]["progressToken"], output),
            cancel_file: Some(stop),
            shows_pictures: true,
        };
        execute(tool.name, args)
    });
    let content = match result {
        Ok(done) => {
            let mut content = vec![json!({ "type": "text", "text": done.data.to_string() })];
            content.extend(done.picture.as_ref().and_then(picture_content));
            json!({ "content": content, "isError": false })
        }
        Err(CliError::Usage(error) | CliError::Failed(error)) => {
            json!({ "content": [{ "type": "text", "text": error }], "isError": true })
        }
    };
    answer(&call.id, content)
}

fn picture_content(picture: &RgbImage) -> Option<Value> {
    let (width, height) = picture.dimensions();
    let longest = width.max(height);
    let smaller;
    let picture = if longest > MAX_PICTURE_EDGE {
        let side = |length: u32| (length * MAX_PICTURE_EDGE / longest).max(1);
        let filter = imageops::FilterType::Triangle;
        smaller = imageops::resize(picture, side(width), side(height), filter);
        &smaller
    } else {
        picture
    };
    let mut bytes = Cursor::new(Vec::new());
    picture
        .write_with_encoder(JpegEncoder::new_with_quality(&mut bytes, 88))
        .ok()?;
    let data = base64::engine::general_purpose::STANDARD.encode(bytes.into_inner());
    Some(json!({ "type": "image", "data": data, "mimeType": "image/jpeg" }))
}

/// Forwards engine progress when the client asked for it.
fn progress_reporter<W: Write + Send + 'static>(
    token: &Value,
    output: &Arc<Mutex<W>>,
) -> Option<Box<dyn Fn(Value)>> {
    if token.is_null() {
        return None;
    }
    let (token, output) = (token.clone(), Arc::clone(output));
    // The protocol wants every report to be higher than the one before.
    let last = Cell::new(0.0);
    Some(Box::new(move |event| {
        let Some((percent, message)) = progress_of(&event).filter(|(p, _)| *p > last.get()) else {
            return;
        };
        last.set(percent);
        send(
            &output,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": token, "progress": percent, "total": 100, "message": message,
                },
            }),
        );
    }))
}

fn progress_of(event: &Value) -> Option<(f64, String)> {
    if let Some(total) = event["total_images"].as_f64().filter(|total| *total > 0.0) {
        let done = event["completed_images"].as_f64()?;
        return Some((
            (done / total * 100.0).round(),
            format!("{done}/{total} ảnh"),
        ));
    }
    event.get("source_total")?;
    let progress: ExtractionProgress = serde_json::from_value(event.clone()).ok()?;
    let percent = (progress.fraction() as f64 * 100.0).round();
    let message = format!("{}: {} ảnh", progress.source_name, progress.exported_images);
    Some((percent, message))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn talk(messages: &[Value]) -> Vec<Value> {
        let input: String = messages.iter().map(|m| format!("{m}\n")).collect();
        let output = Shared::default();
        serve(Cursor::new(input), output.clone(), |_| {});
        let bytes = output.0.lock().unwrap().clone();
        String::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn call(id: u32, name: &str, arguments: Value) -> Value {
        json!({
            "jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        })
    }

    #[test]
    fn a_client_can_connect_list_tools_and_see_pictures() {
        let dir = tempfile::TempDir::new().unwrap();
        RgbImage::from_fn(64, 64, |x, y| image::Rgb([(x * y % 251) as u8; 3]))
            .save(dir.path().join("a.png"))
            .unwrap();
        let folder = dir.path().to_str().unwrap();
        let add = json!([{ "class": "body", "box": [4, 4, 20, 24] }]);
        let replies = talk(&[
            json!({ "jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": { "protocolVersion": "2025-06-18" } }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": "danh-sách", "method": "tools/list" }),
            call(1, "classes", json!({ "folder": folder, "names": ["body"] })),
            call(
                2,
                "boxes",
                json!({ "folder": folder, "image": "a.png", "add": add }),
            ),
            call(3, "view", json!({ "folder": folder, "filter": "body" })),
            call(4, "status", json!({})),
            call(5, "images", json!({ "folder": folder, "limit": "một" })),
            call(6, "call", json!({ "command": "health" })),
            json!({ "jsonrpc": "2.0", "id": 7, "method": "prompts/list" }),
        ]);
        let reply = |id: Value| replies.iter().find(|r| r["id"] == id).unwrap();
        assert_eq!(replies.len(), 9, "notifications get no reply");
        assert_eq!(reply(json!(0))["result"]["protocolVersion"], "2025-06-18");
        let listed = &reply(json!("danh-sách"))["result"]["tools"];
        let tools = listed.as_array().unwrap();
        assert!(tools.iter().any(|t| t["name"] == "import_model"));
        assert!(tools.iter().all(|t| t["name"] != "call"));
        let edited = &reply(json!(2))["result"]["content"][0]["text"];
        assert!(edited.as_str().unwrap().contains("\"reviewed\":true"));
        let view = &reply(json!(3))["result"];
        assert_eq!(view["isError"], false);
        assert_eq!(view["content"][1]["mimeType"], "image/jpeg");
        assert_eq!(reply(json!(4))["result"]["isError"], true);
        assert_eq!(reply(json!(5))["result"]["isError"], true);
        assert_eq!(reply(json!(6))["error"]["code"], -32602);
        assert_eq!(reply(json!(7))["error"]["code"], -32601);
    }

    #[test]
    fn a_cancelled_call_stops_and_is_not_answered() {
        let calls = Calls::default();
        let stop = stop_file(usize::MAX);
        let (queue, received) = mpsc::channel();
        assert!(receive(&call(1, "extract", json!({})).to_string(), &calls, &queue).is_none());
        assert!(received.try_recv().is_ok());
        assert!(calls.begin("1", stop.clone()));
        let cancel = |id: u32| {
            json!({ "jsonrpc": "2.0", "method": "notifications/cancelled",
                "params": { "requestId": id } })
            .to_string()
        };
        assert!(receive(&cancel(9), &calls, &queue).is_none());
        assert!(!stop.exists(), "cancelling another call changes nothing");
        assert!(receive(&cancel(1), &calls, &queue).is_none());
        assert!(stop.exists());
        std::fs::remove_file(&stop).unwrap();
        assert!(!calls.finish("1"));
    }

    #[test]
    fn progress_is_a_percentage_for_both_long_commands() {
        let labels = json!({ "stage": "x", "completed_images": 30, "total_images": 40 });
        assert_eq!(progress_of(&labels).unwrap().0, 75.0);
        let frames = json!({
            "source_index": 1, "source_total": 2, "frame_index": 50, "frame_start": 0,
            "frame_end": 100, "source_name": "a.mp4", "exported_images": 3,
        });
        let seen = progress_of(&frames).unwrap();
        assert_eq!(seen, (25.0, "a.mp4: 3 ảnh".to_owned()));
    }
}
