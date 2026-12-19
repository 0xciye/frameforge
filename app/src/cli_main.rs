//! Console front of `frameforge.exe` for scripts and AI agents. The app itself is a windowed program,
//! which shells neither wait for nor read from.

use std::process::{Command, ExitCode, Stdio};

fn main() -> ExitCode {
    let app = std::env::current_exe().map(|exe| exe.with_file_name("frameforge.exe"));
    let status = app.and_then(|app| {
        let mut child = Command::new(app)
            .arg("--cli")
            .args(std::env::args_os().skip(1))
            .stdin(Stdio::piped())
            .spawn()?;
        // Kept open while waiting: the app stops when this end closes, e.g. after Ctrl+C.
        let stdin = child.stdin.take();
        let status = child.wait();
        drop(stdin);
        status
    });
    match status {
        Ok(status) => ExitCode::from(status.code().unwrap_or(1).clamp(0, 255) as u8),
        Err(err) => {
            eprintln!("Không chạy được frameforge.exe cạnh tệp này: {err}");
            ExitCode::FAILURE
        }
    }
}
