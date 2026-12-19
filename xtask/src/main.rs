use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or(manifest_dir)
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let status = cmd
        .status()
        .map_err(|e| format!("Failed to run command: {e}"))?;
    if !status.success() {
        return Err(format!("Command exited with status {status}"));
    }
    Ok(())
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                total += dir_size_bytes(&path);
            } else if let Ok(meta) = entry.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

/// Empties the portable folder. Windows cannot delete a program that is running, such as an MCP
/// server an agent keeps open, but can move it: it goes to `in_use` until a later build.
fn clear_portable(portable: &Path, in_use: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(in_use);
    let Ok(entries) = fs::read_dir(portable) else {
        return Ok(());
    };
    for file in entries.flatten().map(|entry| entry.path()) {
        if fs::remove_file(&file).is_ok() {
            continue;
        }
        let failed = |e| format!("Failed to replace {}: {e}", file.display());
        fs::create_dir_all(in_use).map_err(failed)?;
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        let free = (0..).map(|n| in_use.join(format!("{n}-{name}")));
        let moved = free.into_iter().find(|path| !path.exists());
        fs::rename(&file, moved.unwrap_or_default()).map_err(failed)?;
    }
    Ok(())
}

fn stage_portable(root: &Path) -> Result<PathBuf, String> {
    let release = root.join("target").join("release");
    let app_exe = release.join("frameforge.exe");
    if !app_exe.is_file() {
        return Err(format!("Missing release binary: {}", app_exe.display()));
    }

    let portable_dir = release.join("FrameForge");
    clear_portable(&portable_dir, &release.join("in-use"))?;
    fs::create_dir_all(&portable_dir)
        .map_err(|e| format!("Failed to create {}: {e}", portable_dir.display()))?;

    for exe in ["frameforge.exe", "frameforge-cli.exe"] {
        fs::copy(release.join(exe), portable_dir.join(exe))
            .map_err(|e| format!("Failed to copy {exe}: {e}"))?;
    }

    for dll in [
        "DirectML.dll",
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
    ] {
        let src = release.join(dll);
        if src.is_file() {
            fs::copy(&src, portable_dir.join(dll))
                .map_err(|e| format!("Failed to copy {dll}: {e}"))?;
        }
    }

    let total_mb = (dir_size_bytes(&portable_dir) as f64) / (1024.0 * 1024.0);
    println!(
        "Staged portable Windows folder: {} ({total_mb:.2} MiB)",
        portable_dir.display()
    );
    Ok(portable_dir)
}

fn send_json_line(
    stdin: &mut impl Write,
    stdout: &mut BufReader<std::process::ChildStdout>,
    line: &str,
) -> Result<String, String> {
    writeln!(stdin, "{line}").map_err(|e| format!("Write stdin failed: {e}"))?;
    stdin
        .flush()
        .map_err(|e| format!("Flush stdin failed: {e}"))?;
    loop {
        let mut resp = String::new();
        let n = stdout
            .read_line(&mut resp)
            .map_err(|e| format!("Read stdout failed: {e}"))?;
        if n == 0 {
            return Err("Worker closed stdout unexpectedly".to_owned());
        }
        let trimmed = resp.trim();
        if trimmed.is_empty() || trimmed.contains("\"event\":") {
            continue;
        }
        return Ok(trimmed.to_owned());
    }
}

/// The command line answers, and an MCP client gets its list of tools.
fn check_commands(cli: &Path, app_data: &Path) -> Result<(), String> {
    let run = |args: &[&str], input: &str| -> Result<String, String> {
        let failed = |e: std::io::Error| format!("Failed to run frameforge-cli.exe: {e}");
        let mut child = Command::new(cli)
            .args(args)
            .env("FRAMEFORGE_APP_DATA", app_data)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(failed)?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(input.as_bytes()).map_err(failed)?;
        }
        let output = child.wait_with_output().map_err(failed)?;
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    };
    let health = run(&["call", "health"], "")?;
    if !health.contains("\"ok\":true") {
        return Err(format!("Unexpected frameforge-cli answer: {health}"));
    }
    let request = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
    let tools = run(&["mcp"], &format!("{request}\n"))?;
    if !tools.contains("\"name\":\"extract\"") {
        return Err(format!("Unexpected MCP answer: {tools}"));
    }
    Ok(())
}

fn run_smoke_check(root: &Path) -> Result<(), String> {
    let exe = root
        .join("target")
        .join("release")
        .join("FrameForge")
        .join("frameforge.exe");
    if !exe.is_file() {
        return Err(format!(
            "Portable frameforge.exe not found at {}. Run `cargo xtask build` first.",
            exe.display()
        ));
    }

    let tmp = env::temp_dir().join(format!("ff-xtask-smoke-{}", std::process::id()));
    let app_data = tmp.join("appdata");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&app_data).map_err(|e| format!("Failed to create temp dir: {e}"))?;

    let mut child = Command::new(&exe)
        .arg("--engine-worker")
        .env("FRAMEFORGE_APP_DATA", &app_data)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("Failed to spawn {}: {e}", exe.display()))?;

    let mut stdin = child.stdin.take().ok_or("Missing worker stdin")?;
    let mut stdout = BufReader::new(child.stdout.take().ok_or("Missing worker stdout")?);

    let health = send_json_line(
        &mut stdin,
        &mut stdout,
        r#"{"id":"1","command":"health","arguments":{}}"#,
    )?;
    if !health.contains("\"ok\":true") || !health.contains("\"runtime\":\"rust\"") {
        let _ = child.kill();
        let _ = fs::remove_dir_all(&tmp);
        return Err(format!("Unexpected health response: {health}"));
    }

    let caps = send_json_line(
        &mut stdin,
        &mut stdout,
        r#"{"id":"2","command":"inference_capabilities","arguments":{}}"#,
    )?;
    let allow_no_gpu = env::var("FRAMEFORGE_ALLOW_NO_GPU").ok().as_deref() == Some("1");
    if !caps.contains("\"ok\":true") {
        let _ = child.kill();
        let _ = fs::remove_dir_all(&tmp);
        return Err(format!(
            "Unexpected inference_capabilities response: {caps}"
        ));
    }
    if !allow_no_gpu && !caps.contains("\"preferred_device\":\"directml\"") {
        let _ = child.kill();
        let _ = fs::remove_dir_all(&tmp);
        return Err(format!(
            "DirectML GPU required for smoke check (set FRAMEFORGE_ALLOW_NO_GPU=1 on headless CI): {caps}"
        ));
    }

    drop(stdin);
    let _ = child.wait();

    let commands = check_commands(&exe.with_file_name("frameforge-cli.exe"), &app_data);
    let _ = fs::remove_dir_all(&tmp);
    commands?;
    println!(
        "Smoke check passed on portable {} (health=ok, caps verified)",
        exe.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    let root = workspace_root();
    let task = env::args().nth(1).unwrap_or_else(|| "help".to_string());
    let res = match task.as_str() {
        "build" => {
            let mut cmd = Command::new("cargo");
            cmd.current_dir(&root)
                .args(["build", "--release", "-p", "frameforge", "--bins"]);
            run(&mut cmd).and_then(|()| stage_portable(&root).map(|_| ()))
        }
        "smoke" => run_smoke_check(&root),
        "check" => run(Command::new("cargo")
            .current_dir(&root)
            .args(["fmt", "--all", "--", "--check"]))
        .and_then(|()| {
            run(Command::new("cargo").current_dir(&root).args([
                "clippy",
                "-p",
                "frameforge",
                "-p",
                "xtask",
                "--no-deps",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ]))
        })
        .and_then(|()| {
            run(Command::new("cargo")
                .current_dir(&root)
                .args(["test", "--workspace"]))
        }),
        _ => {
            println!("Usage: cargo xtask <build|smoke|check>");
            Ok(())
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask error: {err}");
            ExitCode::FAILURE
        }
    }
}
