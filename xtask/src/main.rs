use std::env;
use std::process::{Command, ExitCode};

fn run(cmd: &mut Command) -> Result<(), String> {
    let status = cmd
        .status()
        .map_err(|e| format!("Failed to run command: {e}"))?;
    if !status.success() {
        return Err(format!("Command exited with status {status}"));
    }
    Ok(())
}

fn main() -> ExitCode {
    let task = env::args().nth(1).unwrap_or_else(|| "help".to_string());
    let res = match task.as_str() {
        "build" => {
            let mut cmd = Command::new("cargo");
            cmd.args([
                "build",
                "--release",
                "-p",
                "frameforge-engine",
                "-p",
                "frameforge",
            ]);
            run(&mut cmd)
        }
        "check" => {
            let mut cmd = Command::new("cargo");
            cmd.args(["test", "--workspace"]);
            run(&mut cmd)
        }
        _ => {
            println!("Usage: cargo xtask <build|check>");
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
