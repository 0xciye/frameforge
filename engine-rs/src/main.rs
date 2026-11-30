use std::io;

fn main() {
    let stdout = io::stdout();
    let served =
        frameforge_engine::serve_json_lines(io::stdin().lock(), io::BufWriter::new(stdout.lock()));
    if let Err(err) = served {
        eprintln!("Engine pipe failed: {err}");
    }
}
