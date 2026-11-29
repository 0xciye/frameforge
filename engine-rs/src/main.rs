use std::io::{self, BufRead, Write};

use frameforge_engine::handle_request;
use serde_json::{Value, json};

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(err) => {
                eprintln!("Engine stdin read failed: {err}");
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<Value>(&line) {
            Ok(request) => {
                let request_id = request
                    .as_object()
                    .and_then(|o| o.get("id"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let mut emit_progress = |event: Value| {
                    let msg = json!({ "id": request_id, "ok": true, "event": event });
                    if let Ok(s) = serde_json::to_string(&msg) {
                        let _ = writeln!(out, "{s}");
                        let _ = out.flush();
                    }
                };
                handle_request(request, Some(&mut emit_progress))
            }
            Err(err) => {
                eprintln!("Invalid JSON request: {err}");
                json!({
                    "id": Value::Null,
                    "ok": false,
                    "error": { "code": "invalid_json", "message": "Request is not valid JSON." }
                })
            }
        };

        if let Ok(s) = serde_json::to_string(&response) {
            let _ = writeln!(out, "{s}");
            let _ = out.flush();
        }
    }
}
