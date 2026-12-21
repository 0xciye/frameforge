//! Commands for scripts and AI agents: every step of the app without its window. Each run prints one
//! JSON object, and labels go through the same rules as edits made in the app.

mod mcp;
mod spec;

use std::io::Read;
use std::path::{Path, PathBuf};

use frameforge_engine::media::{decode_preview_frame_rgb, is_image_ext, read_rgb_image};
use frameforge_engine::util::sha256_bytes;
use image::{Rgb, RgbImage, imageops};
use serde_json::{Value, json};

use self::spec::{Args, Spec, commands};
use crate::backend::{handle_delete_project_class, parse_engine_response};
use crate::state::project::{
    Annotation, MediaSource, ProjectImage, ProjectState, default_frames_dir, is_inside,
};
use crate::ui::dataset::DatasetConfig;
use crate::ui::extract::options::ExtractionOptions;
use crate::ui::label::filters::{
    ImageFilter, ImageQuery, SortOrder, filter_image_indices, matches_filter,
};
use crate::ui::label::geometry::class_color;
use crate::ui::label::model_panel::RegisteredModel;
use crate::ui::label::{LabelCommand, LabelWorkspaceState};
use crate::watcher::announce_database_change;

/// First argument that makes `frameforge.exe` run one command instead of opening its window.
pub const CLI_FLAG: &str = "--cli";

enum CliError {
    /// The command itself is wrong.
    Usage(String),
    Failed(String),
}

impl From<String> for CliError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

type CliResult<T> = Result<T, CliError>;

fn usage<T>(message: impl Into<String>) -> CliResult<T> {
    Err(CliError::Usage(message.into()))
}

fn failed<T>(message: impl Into<String>) -> CliResult<T> {
    Err(CliError::Failed(message.into()))
}

/// What a command found, and the picture it drew if it draws one.
struct Output {
    data: Value,
    picture: Option<RgbImage>,
}

impl From<Value> for Output {
    fn from(data: Value) -> Self {
        Self {
            data,
            picture: None,
        }
    }
}

pub fn run(args: Vec<String>) -> i32 {
    if args.first().is_some_and(|word| word == "mcp") {
        mcp::run();
        return 0;
    }
    // The console launcher holds the other end; it closing means the caller is gone.
    std::thread::spawn(|| {
        let _ = std::io::stdin().read_to_end(&mut Vec::new());
        std::process::exit(130);
    });
    let mut words = args.into_iter();
    let name = words.next().unwrap_or_default();
    if matches!(name.as_str(), "" | "help" | "--help" | "-h") {
        let topic = words.next();
        let command = commands()
            .into_iter()
            .find(|c| Some(c.name) == topic.as_deref());
        println!("{}", command.map_or_else(spec::help, |c| c.help()));
        return 0;
    }
    let (output, code) = match run_words(&name, words) {
        Ok(done) => (with_ok(done.data), 0),
        Err(CliError::Failed(error)) => (json!({ "ok": false, "error": error }), 1),
        Err(CliError::Usage(error)) => {
            let help = format!("frameforge-cli help {name}");
            (json!({ "ok": false, "error": error, "help": help }), 2)
        }
    };
    println!("{output}");
    code
}

fn with_ok(data: Value) -> Value {
    let mut output = match data {
        Value::Object(map) => map,
        other => [("data".to_owned(), other)].into_iter().collect(),
    };
    output.insert("ok".to_owned(), json!(true));
    Value::Object(output)
}

fn run_words(name: &str, words: impl IntoIterator<Item = String>) -> CliResult<Output> {
    let Some(command) = commands().into_iter().find(|c| c.name == name) else {
        return usage(format!("Không có lệnh {name}."));
    };
    execute(command.name, Spec::parse(&command, words)?)
}

fn execute(name: &str, args: Args) -> CliResult<Output> {
    let args = &args;
    let done = match name {
        "frame" => return frame(args),
        "view" => return view(&Folder::open(args)?, args),
        "status" => status(&Folder::open(args)?),
        "images" => images(&Folder::open(args)?, args),
        "extract" => extract(Folder::open(args)?, args),
        "settings" => settings(&Folder::open(args)?, args),
        "label" => label(Folder::open(args)?, args),
        "boxes" => boxes(Folder::open(args)?, args),
        "review" => review(&Folder::open(args)?, args),
        "delete" => delete(&Folder::open(args)?, args),
        "classes" => classes(&Folder::open(args)?, args),
        "delete-class" => delete_class(&Folder::open(args)?, args),
        "check" => {
            let folder = Folder::open(args)?;
            engine("validate_dataset", dataset_args(&folder, args)?, args)
        }
        "export" => export(&Folder::open(args)?, args),
        "models" => models(args),
        "import-model" => {
            let request = json!({ "path": absolute(&args.words[0])?, "trust_source": true });
            engine("import_yolo_checkpoint", request, args)
        }
        "delete-model" => {
            let models = list_models(args)?;
            let all: Vec<&RegisteredModel> = models.iter().collect();
            let model = find_model(&all, &args.words[0])?;
            engine("delete_model", json!({ "run_id": model.run_id }), args)
        }
        _ => call(args),
    };
    done.map(Output::from)
}

/// Any engine command, for what the others do not cover.
fn call(args: &Args) -> CliResult<Value> {
    let arguments = match args.words.get(1) {
        Some(text) => parse_json(text)?,
        None => json!({}),
    };
    let database = arguments["path"].as_str().map(PathBuf::from);
    let result = engine(&args.words[0], arguments, args);
    if let Some(database) = database.filter(|p| p.ends_with(".frameforge/project.ffproj")) {
        announce_database_change(&database);
    }
    result
}

fn parse_size(text: &str) -> CliResult<(u32, u32)> {
    let size = text
        .split_once(['x', '×'])
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    match size {
        Some(size) => Ok(size),
        None => usage(format!("Kích thước {text} phải có dạng 640x640.")),
    }
}

fn parse_json(text: &str) -> CliResult<Value> {
    let text = match text.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file)
            .map_err(|err| CliError::Failed(format!("Không đọc được {file}: {err}")))?,
        None => text.to_owned(),
    };
    serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .or_else(|err| usage(format!("JSON không hợp lệ: {err}")))
}

fn absolute(path: &str) -> CliResult<String> {
    match std::path::absolute(path) {
        Ok(path) => Ok(path.to_string_lossy().into_owned()),
        Err(err) => usage(format!("Đường dẫn {path} không hợp lệ: {err}")),
    }
}

/// Passes engine progress on to whoever ran the command.
fn reporter(args: &Args) -> impl FnMut(Value) {
    |event| {
        if let Some(progress) = &args.hooks.progress {
            progress(event);
        }
    }
}

fn engine(command: &str, mut arguments: Value, args: &Args) -> CliResult<Value> {
    let stoppable = matches!(
        command,
        "extract_frames" | "predict_crops" | "auto_label_project"
    );
    if let Some(stop) = args.hooks.cancel_file.as_ref().filter(|_| stoppable) {
        arguments["cancel_file"] = json!(stop);
    }
    let request = json!({ "id": "cli", "command": command, "arguments": arguments });
    let mut report = reporter(args);
    let response = frameforge_engine::handle_request(request, Some(&mut report));
    Ok(parse_engine_response(response)?)
}

fn list_models(args: &Args) -> CliResult<Vec<RegisteredModel>> {
    let mut data = engine("list_models", json!({}), args)?;
    serde_json::from_value(data["runs"].take()).map_err(|err| CliError::Failed(err.to_string()))
}

fn model_json(model: &RegisteredModel) -> Value {
    json!({
        "id": model.run_id,
        "name": model.short_label(),
        "classes": model.class_names,
        "usable": model.is_usable(),
    })
}

fn models(args: &Args) -> CliResult<Value> {
    let models = list_models(args)?;
    let gpu = engine("inference_capabilities", json!({}), args)?;
    Ok(json!({
        "models": models.iter().map(model_json).collect::<Vec<_>>(),
        "gpu_ready": gpu["available"],
        "gpu_error": gpu["gpu_error"],
    }))
}

/// The model asked for by ID or part of its name.
fn find_model<'a>(models: &[&'a RegisteredModel], wanted: &str) -> CliResult<&'a RegisteredModel> {
    let needle = wanted.to_lowercase();
    let found: Vec<&RegisteredModel> = models
        .iter()
        .copied()
        .filter(|m| m.run_id == wanted || m.short_label().to_lowercase().contains(&needle))
        .collect();
    match found.as_slice() {
        &[model] => Ok(model),
        [] => Err(CliError::Failed(format!(
            "Không có model dùng được tên {wanted}."
        ))),
        _ => Err(CliError::Failed(format!(
            "Nhiều model khớp {wanted}; hãy dùng id trong lệnh models."
        ))),
    }
}

fn usable(models: &[RegisteredModel]) -> Vec<&RegisteredModel> {
    models.iter().filter(|m| m.is_usable()).collect()
}

/// An image folder, opened the way the app opens it.
struct Folder {
    path: String,
    /// Database inside the folder, the `path` of every engine command.
    database: String,
    project: ProjectState,
}

impl Folder {
    fn open(args: &Args) -> CliResult<Self> {
        let path = absolute(&args.words[0])?;
        let opened = engine("open_workspace", json!({ "path": path }), args)?;
        let text = |key: &str| opened[key].as_str().unwrap_or_default().to_owned();
        let mut folder = Self {
            path: text("folder"),
            database: text("project_path"),
            project: ProjectState::default(),
        };
        folder.sync(args)?;
        Ok(folder)
    }

    fn sync(&mut self, args: &Args) -> CliResult<()> {
        engine("sync_workspace", json!({ "path": self.database }), args)?;
        let data = engine("load_project", json!({ "path": self.database }), args)?;
        self.project =
            serde_json::from_value(data).map_err(|err| CliError::Failed(err.to_string()))?;
        Ok(())
    }

    /// Runs an engine command that changes the folder, then tells an app that has it open.
    fn change(&self, command: &str, request: Value, args: &Args) -> CliResult<Value> {
        let result = engine(command, request, args);
        announce_database_change(Path::new(&self.database));
        result
    }

    fn filter(&self, name: &str) -> CliResult<ImageFilter> {
        match ImageFilter::parse(name, &self.project.class_names) {
            Some(filter) => Ok(filter),
            None => usage(format!("Không có bộ lọc hay lớp {name}.")),
        }
    }

    /// An image by full path, path inside the folder, or file name when only one image has it.
    fn image(&self, name: &str) -> CliResult<&ProjectImage> {
        let same = |path: &str, other: &str| {
            path.replace('/', "\\").to_lowercase() == other.replace('/', "\\").to_lowercase()
        };
        let inside = Path::new(&self.path).join(name);
        let images = &self.project.images;
        if let Some(image) = images
            .iter()
            .find(|img| same(&img.path, &inside.to_string_lossy()))
        {
            return Ok(image);
        }
        let mut named = images.iter().filter(|img| same(img.file_name(), name));
        match (named.next(), named.next()) {
            (Some(image), None) => Ok(image),
            (Some(_), Some(_)) => Err(CliError::Failed(format!(
                "Nhiều ảnh cùng tên {name}; hãy dùng đường dẫn."
            ))),
            _ => Err(CliError::Failed(format!("Không có ảnh {name}."))),
        }
    }

    /// Images named on the command line, or those `--filter` selects.
    fn selection(&self, args: &Args) -> CliResult<Vec<&ProjectImage>> {
        let names = &args.words[1..];
        match args.get("filter") {
            Some(_) if !names.is_empty() => usage("Chọn ảnh hoặc --filter, không dùng cả hai."),
            Some(filter) => self.filtered(filter, args),
            None if names.is_empty() => usage("Thiếu ảnh hoặc --filter."),
            None => names.iter().map(|name| self.image(name)).collect(),
        }
    }

    /// Images of a filter, narrowed and ordered by the other options.
    fn filtered(&self, filter: &str, args: &Args) -> CliResult<Vec<&ProjectImage>> {
        let mut query = ImageQuery::status(self.filter(filter)?);
        query.confidence_below = args.number("below")?;
        query.sort = match args.get("sort") {
            Some("uncertain") => SortOrder::LeastCertain,
            Some("blurry") => SortOrder::LeastSharp,
            _ => SortOrder::Folder,
        };
        if let Some(name) = args.get("of") {
            query.source = Some(self.video_of_images(name)?);
        }
        Ok(filter_image_indices(&self.project.images, &query)
            .into_iter()
            .map(|i| &self.project.images[i])
            .collect())
    }

    /// Full path of the video named by path or file name, among those images were cut from.
    fn video_of_images(&self, name: &str) -> CliResult<String> {
        let wanted = name.replace('/', "\\").to_lowercase();
        let mut found: Vec<&str> = self
            .project
            .images
            .iter()
            .filter_map(|img| img.source_path.as_deref())
            .filter(|path| {
                let path = path.to_lowercase();
                path == wanted || path.ends_with(&format!("\\{wanted}"))
            })
            .collect();
        found.sort_unstable();
        found.dedup();
        match found.as_slice() {
            [path] => Ok((*path).to_owned()),
            [] => failed(format!("Không có ảnh nào lấy từ {name}.")),
            _ => failed(format!("Nhiều video cùng tên {name}; hãy dùng đường dẫn.")),
        }
    }

    fn relative<'a>(&self, path: &'a str) -> &'a str {
        if is_inside(&self.path, path) {
            path[self.path.len()..].trim_start_matches(['\\', '/'])
        } else {
            path
        }
    }

    fn class_name(&self, class_id: usize) -> &str {
        self.project
            .class_names
            .get(class_id)
            .map_or("?", String::as_str)
    }

    fn class_id(&self, name: &str) -> CliResult<usize> {
        match self.project.class_names.iter().position(|c| c == name) {
            Some(id) => Ok(id),
            None => Err(CliError::Failed(format!("Thư mục không có lớp {name}."))),
        }
    }

    fn image_json(&self, image: &ProjectImage) -> Value {
        let boxes: Vec<Value> = image
            .annotations
            .iter()
            .filter(|a| a.review_status != "rejected")
            .map(|a| {
                json!({
                    "id": a.id,
                    "class": self.class_name(a.class_id),
                    "box": [a.x_min, a.y_min, a.x_max, a.y_max],
                    "confidence": a.confidence,
                    "pending": a.review_status == "needs_review",
                })
            })
            .collect();
        json!({
            "image": self.relative(&image.path),
            "width": image.width,
            "height": image.height,
            "reviewed": image.is_reviewed_clean(),
            "empty_pending": image.has_pending_negative(),
            "boxes": boxes,
        })
    }
}

fn page<'a, T>(items: &'a [T], args: &Args, limit: usize) -> CliResult<&'a [T]> {
    let offset = args.number::<usize>("offset")?.unwrap_or(0);
    let limit = args.number::<usize>("limit")?.unwrap_or(limit);
    let rest = items.get(offset..).unwrap_or_default();
    Ok(&rest[..limit.min(rest.len())])
}

fn status(folder: &Folder) -> CliResult<Value> {
    let project = &folder.project;
    let count = |filter| {
        project
            .images
            .iter()
            .filter(|img| matches_filter(img, filter))
            .count()
    };
    let mut boxes = vec![0usize; project.class_names.len()];
    for annotation in project.images.iter().flat_map(|img| &img.annotations) {
        if annotation.review_status != "rejected"
            && let Some(count) = boxes.get_mut(annotation.class_id)
        {
            *count += 1;
        }
    }
    let videos: Vec<Value> = project
        .sources
        .iter()
        .filter(|s| s.kind == "video")
        .map(|s| {
            json!({
                "video": folder.relative(&s.path), "width": s.width, "height": s.height,
                "fps": s.fps, "seconds": s.duration_seconds,
            })
        })
        .collect();
    Ok(json!({
        "folder": folder.path,
        "images": project.images.len(),
        "todo": count(ImageFilter::Todo),
        "reviewed": count(ImageFilter::Reviewed),
        "pending": count(ImageFilter::PendingAi),
        "empty": count(ImageFilter::EmptyPending),
        "classes": project.class_names,
        "boxes": project.class_names.iter().cloned().zip(boxes.into_iter().map(Value::from))
            .collect::<serde_json::Map<_, _>>(),
        "videos": videos,
        "extraction_settings": project.settings,
    }))
}

fn images(folder: &Folder, args: &Args) -> CliResult<Value> {
    let found = folder.filtered(args.get("filter").unwrap_or("all"), args)?;
    let shown = page(&found, args, 50)?;
    Ok(json!({
        "total": found.len(),
        "images": shown.iter().map(|img| folder.image_json(img)).collect::<Vec<_>>(),
    }))
}

/// Command-line settings on top of those saved for the folder.
fn extraction_options(saved: &Value, args: &Args) -> CliResult<ExtractionOptions> {
    let mut options = ExtractionOptions::from_project_settings(saved);
    if let Some(every) = args.get("every") {
        let unit = match every.chars().last() {
            Some('f') => "frames",
            Some('s') => "seconds",
            _ => return usage("--every có dạng 10f hoặc 0.5s."),
        };
        match every[..every.len() - 1].parse::<f64>() {
            Ok(interval) if interval > 0.0 => options.interval = interval,
            _ => return usage("--every có dạng 10f hoặc 0.5s."),
        }
        options.interval_unit = unit.to_owned();
    }
    if let Some(start) = args.number("from")? {
        options.start_seconds = start;
    }
    if let Some(end) = args.number::<f64>("to")? {
        options.end_seconds = (end > 0.0).then_some(end);
    }
    if let Some(max) = args.number("max")? {
        options.max_frames = max;
    }
    if let Some(size) = args.get("size") {
        (options.output_width, options.output_height) = parse_size(size)?;
    }
    if let Some(mode) = args.get("crop") {
        options.crop_mode = mode.to_owned();
    }
    if let Some(format) = args.get("format") {
        options.image_format = format.to_owned();
    }
    if let Some(existing) = args.get("existing") {
        options.existing_file_behavior = existing.to_owned();
    }
    if let Some(on) = args.on_off("duplicates") {
        options.filter_duplicates = on;
    }
    if let Some(on) = args.on_off("blurry") {
        options.filter_blurry = on;
    }
    if let Some(on) = args.on_off("ai") {
        options.ai_filter = on;
    }
    if let Some(confidence) = args.confidence()? {
        options.ai_confidence = confidence;
    }
    if let Some(size) = args.number("min-size")? {
        options.ai_min_size = size;
    }
    match args.get("classes") {
        Some("all") => options.ai_class_names.clear(),
        Some(_) => options.ai_class_names = args.list("classes"),
        None => {}
    }
    Ok(options)
}

/// Saved settings with those given now on top, and a model when the AI filter is on.
fn wanted_options(folder: &Folder, args: &Args) -> CliResult<ExtractionOptions> {
    let mut options = extraction_options(&folder.project.settings, args)?;
    if !options.ai_filter {
        return Ok(options);
    }
    let models = list_models(args)?;
    let model = match args.get("model") {
        Some(wanted) => Some(find_model(&usable(&models), wanted)?),
        None => options.ai_model(&models),
    };
    let Some(model) = model else {
        return failed("Chưa có model để lọc AI; dùng import-model trước.");
    };
    // Classes given now must exist; only leftovers of another model are dropped.
    if args.get("classes").is_some()
        && let Some(name) = options
            .ai_class_names
            .iter()
            .find(|name| !model.class_names.contains(name))
    {
        return failed(format!("Model không có lớp {name}."));
    }
    options.use_ai_model(model);
    Ok(options)
}

fn settings(folder: &Folder, args: &Args) -> CliResult<Value> {
    let options = wanted_options(folder, args)?.to_json_value();
    if args.has_values() {
        // Saving replaces the list of media from outside the folder, so it is passed along.
        let outside: Vec<&MediaSource> = folder
            .project
            .sources
            .iter()
            .filter(|s| !is_inside(&folder.path, &s.path))
            .collect();
        let request = json!({ "path": folder.database, "settings": options, "sources": outside });
        folder.change("save_workspace", request, args)?;
    }
    Ok(json!({ "extraction_settings": options }))
}

fn extract(mut folder: Folder, args: &Args) -> CliResult<Value> {
    let options = wanted_options(&folder, args)?;
    let videos: Vec<String> = match args.all("video") {
        names @ [_, ..] => names
            .iter()
            .map(|name| {
                let inside = Path::new(&folder.path).join(name);
                if inside.is_file() {
                    Ok(inside.to_string_lossy().into_owned())
                } else {
                    absolute(name)
                }
            })
            .collect::<CliResult<_>>()?,
        [] => folder
            .project
            .sources
            .iter()
            .filter(|s| s.kind == "video")
            .map(|s| s.path.clone())
            .collect(),
    };
    if videos.is_empty() {
        return failed("Thư mục không có video.");
    }
    let out = match args.get("out") {
        Some(out) => absolute(out)?,
        None => default_frames_dir(&folder.path),
    };
    let mut report = engine(
        "extract_frames",
        json!({
            "paths": videos,
            "other_sources": folder.project.video_paths(),
            "output_dir": out,
            "options": options.to_json_value(),
        }),
        args,
    )?;
    // The app may have noticed the new files in the meantime.
    folder.sync(args)?;
    let merged = folder.project.merge_extracted(&report);
    let request = json!({ "path": folder.database, "project": folder.project });
    engine("save_project", request, args)?;
    folder.change("sync_workspace", json!({ "path": folder.database }), args)?;
    if let Some(report) = report.as_object_mut() {
        report.remove("images");
        report.insert("output_dir".to_owned(), json!(out));
        report.insert("videos".to_owned(), json!(videos));
        report.insert(
            "overwritten_labeled".to_owned(),
            json!(merged.overwritten_labeled),
        );
    }
    let nothing = report["exported_images"] == 0 && report["skipped_files"] == 0;
    match report["errors"][0]["message"].as_str() {
        Some(error) if nothing => Err(CliError::Failed(error.to_owned())),
        _ => Ok(report),
    }
}

fn label(mut folder: Folder, args: &Args) -> CliResult<Value> {
    let models = list_models(args)?;
    let usable = usable(&models);
    let classes = &folder.project.class_names;
    let model = match args.get("model") {
        Some(wanted) => Some(find_model(&usable, wanted)?),
        None => {
            let matching = usable.iter().find(|m| m.matches_classes(classes));
            matching.or(usable.first()).copied()
        }
    };
    let Some(model) = model else {
        return failed("Chưa có model; dùng import-model trước.");
    };
    if !model.matches_classes(classes) {
        if !classes.is_empty() && !args.has("use-model-classes") {
            return failed(format!(
                "Lớp của thư mục ({}) khác lớp của model ({}); dùng use-model-classes để đổi.",
                classes.join(", "),
                model.class_names.join(", "),
            ));
        }
        set_classes(&folder, &model.class_names, args)?;
    }
    if args.words.len() > 1 {
        return label_images(&mut folder, model, args);
    }
    let mut request = json!({
        "path": folder.database,
        "checkpoint": model.checkpoint_path,
        "replace": args.has("replace"),
    });
    if let Some(confidence) = args.confidence()? {
        request["confidence_threshold"] = json!(confidence);
    }
    folder.change("auto_label_project", request, args)
}

/// Suggests boxes for the named images only. Like in the app, that replaces the boxes they have.
fn label_images(folder: &mut Folder, model: &RegisteredModel, args: &Args) -> CliResult<Value> {
    let mut paths = Vec::new();
    for image in folder.selection(args)? {
        if image.human_box_count() > 0 && !args.has("replace") {
            return failed(format!(
                "{} có box người dùng vẽ hoặc duyệt; dùng replace để ghi đè.",
                folder.relative(&image.path)
            ));
        }
        paths.push(image.path.clone());
    }
    for path in &paths {
        let fingerprint = fingerprint(path)?;
        let mut request = json!({ "checkpoint": model.checkpoint_path, "images": [path] });
        if let Some(confidence) = args.confidence()? {
            request["confidence_threshold"] = json!(confidence);
        }
        let found = engine("predict_crops", request, args)?;
        let Some(result) = found["results"].get(0) else {
            break;
        };
        let request = json!({
            "path": folder.database,
            "image_path": path,
            "predictions": result["predictions"],
            "image_fingerprint": fingerprint,
            "checkpoint": model.checkpoint_path,
            "skipped_large_objects": result["skipped_large_objects"],
            "replace": true,
        });
        folder.change("save_ai_suggestions", request, args)?;
    }
    folder.sync(args)?;
    let images: Vec<Value> = paths
        .iter()
        .map(|path| Ok(folder.image_json(folder.image(path)?)))
        .collect::<CliResult<_>>()?;
    Ok(json!({ "images": images }))
}

fn fingerprint(path: &str) -> CliResult<String> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(sha256_bytes(&bytes)),
        Err(err) => failed(format!("Không đọc được {path}: {err}")),
    }
}

fn set_classes(folder: &Folder, names: &[String], args: &Args) -> CliResult<Value> {
    let request = json!({ "path": folder.database, "class_names": names });
    folder.change("set_project_classes", request, args)
}

fn classes(folder: &Folder, args: &Args) -> CliResult<Value> {
    let names = &args.words[1..];
    if names.is_empty() {
        return Ok(json!({ "classes": folder.project.class_names }));
    }
    set_classes(folder, names, args)?;
    Ok(json!({ "classes": names }))
}

fn delete_class(folder: &Folder, args: &Args) -> CliResult<Value> {
    let class_id = folder.class_id(&args.words[1])?;
    let request = json!({ "path": folder.database, "class_id": class_id });
    let mut report = reporter(args);
    let result = parse_engine_response(handle_delete_project_class(&request, Some(&mut report)));
    announce_database_change(Path::new(&folder.database));
    Ok(result?)
}

/// Applies approve, reject, delete, update and add to the boxes of an image.
fn edited_boxes(
    folder: &Folder,
    image: &ProjectImage,
    args: &Args,
) -> CliResult<Option<Vec<Annotation>>> {
    let mut next = image.annotations.clone();
    let mut edited = false;
    for (flag, status) in [
        ("approve", Some("reviewed")),
        ("reject", Some("rejected")),
        ("delete", None),
    ] {
        let mut wanted = args.list(flag);
        if wanted.iter().any(|id| id == "all") && status.is_some() {
            wanted = next
                .iter()
                .filter(|a| a.review_status == "needs_review")
                .map(|a| a.id.clone())
                .collect();
        }
        for id in wanted {
            let Some(at) = next.iter().position(|a| a.id == id) else {
                return Err(CliError::Failed(format!("Ảnh không có box {id}.")));
            };
            edited = true;
            match status {
                // A removed AI box stays as rejected, so the model does not suggest it again.
                _ if next[at].source == "ai" => {
                    next[at].review_status = status.unwrap_or("rejected").to_owned();
                }
                None => {
                    next.remove(at);
                }
                Some(_) => {
                    return Err(CliError::Failed(format!(
                        "Box {id} không phải gợi ý AI; dùng --delete để xóa."
                    )));
                }
            }
        }
    }
    for (item, known) in [("update", true), ("add", false)]
        .into_iter()
        .filter_map(|(flag, known)| Some((args.get(flag)?, known)))
    {
        let Value::Array(items) = parse_json(item)? else {
            return usage("Danh sách box phải là một mảng JSON.");
        };
        for item in items {
            edited = true;
            let class_id = item["class"].as_str().map(|c| folder.class_id(c));
            let corners: Option<Vec<f64>> = item["box"]
                .as_array()
                .map(|c| c.iter().filter_map(Value::as_f64).collect());
            let corners = match corners.as_deref() {
                None => None,
                Some(&[x1, y1, x2, y2]) => Some([x1, y1, x2, y2]),
                Some(_) => return usage("Tọa độ box có dạng [x1,y1,x2,y2]."),
            };
            if known {
                let id = item["id"].as_str().unwrap_or_default();
                let Some(target) = next.iter_mut().find(|a| a.id == id) else {
                    return failed(format!("Ảnh không có box {id}."));
                };
                if let Some(class_id) = class_id {
                    target.class_id = class_id?;
                }
                if let Some(corners) = corners {
                    [target.x_min, target.y_min, target.x_max, target.y_max] = corners;
                }
                continue;
            }
            let (Some(class_id), Some([x_min, y_min, x_max, y_max])) = (class_id, corners) else {
                return usage("Box mới có dạng {\"class\":\"body\",\"box\":[x1,y1,x2,y2]}.");
            };
            next.push(Annotation {
                id: uuid::Uuid::new_v4().to_string(),
                class_id: class_id?,
                x_min,
                y_min,
                x_max,
                y_max,
                confidence: None,
                source: "manual".to_owned(),
                review_status: "reviewed".to_owned(),
                source_model_id: None,
                checkpoint_sha256: None,
            });
        }
    }
    Ok(edited.then_some(next))
}

fn boxes(mut folder: Folder, args: &Args) -> CliResult<Value> {
    let path = folder.image(&args.words[1])?.path.clone();
    let names_all = |flag: &str| args.list(flag).iter().any(|id| id == "all");
    for (flag, action) in [("approve", "confirmed_negative"), ("reject", "rejected")] {
        let image = folder.image(&path)?;
        if !names_all(flag) || !image.has_pending_negative() {
            continue;
        }
        for candidate in &image.negative_candidates {
            if candidate.review_status != "needs_review" {
                continue;
            }
            let request = json!({
                "path": folder.database,
                "candidate_id": candidate.id,
                "action": action,
                "image_fingerprint": fingerprint(&path)?,
            });
            folder.change("review_ai_negative_candidate", request, args)?;
        }
        folder.sync(args)?;
    }
    let image = folder.image(&path)?;
    if let Some(next) = edited_boxes(&folder, image, args)? {
        let mut commands = Vec::new();
        LabelWorkspaceState::default().commit_annotations(
            image,
            &folder.project.class_names,
            next,
            None,
            &fingerprint(&path)?,
            &mut commands,
        );
        for command in commands {
            let LabelCommand::SaveAnnotations {
                image_path,
                annotations,
                status,
                fingerprint,
            } = command
            else {
                continue;
            };
            let request = json!({
                "path": folder.database,
                "image_path": image_path,
                "annotations": annotations,
                "status": status,
                "image_fingerprint": fingerprint,
            });
            folder.change("save_annotations", request, args)?;
        }
        folder.sync(args)?;
    }
    Ok(folder.image_json(folder.image(&path)?))
}

fn review(folder: &Folder, args: &Args) -> CliResult<Value> {
    let paths: Vec<&str> = folder
        .selection(args)?
        .iter()
        .map(|img| img.path.as_str())
        .collect();
    if paths.is_empty() {
        return Ok(json!({ "requested_count": 0, "reviewed_image_count": 0 }));
    }
    let request = json!({ "path": folder.database, "image_paths": paths });
    folder.change("review_images", request, args)
}

fn delete(folder: &Folder, args: &Args) -> CliResult<Value> {
    if args.get("filter") == Some("all") {
        return usage("Không xóa mọi ảnh cùng lúc; hãy nêu tên ảnh hoặc bộ lọc khác.");
    }
    let paths: Vec<&str> = folder
        .selection(args)?
        .iter()
        .map(|img| img.path.as_str())
        .collect();
    if paths.is_empty() {
        return Ok(json!({ "deleted": [] }));
    }
    let request = json!({ "path": folder.database, "image_paths": paths });
    folder.change("delete_images", request, args)?;
    let deleted: Vec<&str> = paths.iter().map(|path| folder.relative(path)).collect();
    Ok(json!({ "deleted": deleted }))
}

fn dataset_args(folder: &Folder, args: &Args) -> CliResult<Value> {
    let mut config = DatasetConfig::default();
    if let Some(split) = args.get("split") {
        let parts: Vec<u32> = split.split('/').filter_map(|p| p.parse().ok()).collect();
        let &[train, val, test] = parts.as_slice() else {
            return usage("--split có dạng 80/10/10.");
        };
        (config.train, config.val, config.test) = (train, val, test);
    }
    if let Some(mode) = args.get("by") {
        config.split_mode = mode.to_owned();
    }
    if let Some(seconds) = args.number("segment")? {
        config.segment_seconds = seconds;
    }
    if let Some(percent) = args.number("empty")? {
        config.negative_ratio = percent;
    }
    if let Some(on) = args.on_off("keep") {
        config.keep_splits = on;
    }
    for name in args.list("classes") {
        config.required_class_ids.push(folder.class_id(&name)?);
    }
    if !config.is_valid() {
        return usage("--split phải cộng đủ 100 và --empty từ 0 tới 100.");
    }
    Ok(config.to_validate_args(&folder.database, folder.project.class_names.len()))
}

fn export(folder: &Folder, args: &Args) -> CliResult<Value> {
    let mut request = dataset_args(folder, args)?;
    let out = absolute(args.get("out").unwrap_or_default())?;
    std::fs::create_dir_all(&out)
        .map_err(|err| CliError::Failed(format!("Không tạo được {out}: {err}")))?;
    request["output_dir"] = json!(out);
    engine("export_yolo_dataset", request, args)
}

fn draw_rect(image: &mut RgbImage, [x1, y1, x2, y2]: [f64; 4], color: [u8; 3], thickness: u32) {
    let (width, height) = image.dimensions();
    let clamp = |value: f64, max: u32| (value.round().max(0.0) as u32).min(max);
    let (left, right) = (clamp(x1, width), clamp(x2, width));
    let (top, bottom) = (clamp(y1, height), clamp(y2, height));
    for y in top..bottom {
        for x in left..right {
            let inner = x >= left + thickness
                && x + thickness < right
                && y >= top + thickness
                && y + thickness < bottom;
            if !inner {
                image.put_pixel(x, y, Rgb(color));
            }
        }
    }
}

/// Saves the picture when asked to and hands it on to a caller that shows pictures.
fn with_picture(mut data: Value, picture: RgbImage, args: &Args) -> CliResult<Output> {
    if let Some(out) = args.get("out") {
        let out = absolute(out)?;
        picture
            .save_with_format(PathBuf::from(&out), image::ImageFormat::Png)
            .map_err(|err| CliError::Failed(format!("Không ghi được {out}: {err}")))?;
        data["out"] = json!(out);
    }
    Ok(Output {
        data,
        picture: args.hooks.shows_pictures.then_some(picture),
    })
}

fn require_picture_target(args: &Args) -> CliResult<()> {
    if args.get("out").is_none() && !args.hooks.shows_pictures {
        return usage("Thiếu --out.");
    }
    Ok(())
}

/// One image at full size, or several as a sheet, with their boxes drawn in the app's class colours.
fn view(folder: &Folder, args: &Args) -> CliResult<Output> {
    const CELL: u32 = 384;
    require_picture_target(args)?;
    let found = folder.selection(args)?;
    let shown = page(&found, args, 20)?;
    let color = |class_id: usize| {
        let color = class_color(class_id);
        [color.r(), color.g(), color.b()]
    };
    let draw = |image: &ProjectImage, max_edge: Option<u32>| -> CliResult<RgbImage> {
        let picture = read_rgb_image(Path::new(&image.path))
            .ok_or_else(|| CliError::Failed(format!("Không đọc được {}.", image.path)))?;
        let (width, height) = picture.dimensions();
        let scale = max_edge.map_or(1.0, |edge| edge as f64 / width.max(height) as f64);
        let mut picture = if max_edge.is_some() {
            let side = |length: u32| ((length as f64 * scale).round() as u32).max(1);
            imageops::resize(
                &picture,
                side(width),
                side(height),
                imageops::FilterType::Triangle,
            )
        } else {
            picture
        };
        for a in image
            .annotations
            .iter()
            .filter(|a| a.review_status != "rejected")
        {
            let corners = [a.x_min, a.y_min, a.x_max, a.y_max].map(|v| v * scale);
            draw_rect(&mut picture, corners, color(a.class_id), 2);
        }
        Ok(picture)
    };
    let columns = args.number::<u32>("columns")?.unwrap_or(5).max(1);
    let sheet = match shown {
        [] => return Err(CliError::Failed("Không có ảnh nào để vẽ.".to_owned())),
        [image] => draw(image, None)?,
        many => {
            let columns = columns.min(many.len() as u32);
            let rows = (many.len() as u32).div_ceil(columns);
            let mut sheet = RgbImage::new(columns * CELL, rows * CELL);
            for (i, image) in (0u32..).zip(many) {
                let cell = draw(image, Some(CELL - 4))?;
                let (x, y) = (i % columns * CELL, i / columns * CELL);
                imageops::replace(&mut sheet, &cell, x as i64, y as i64);
            }
            sheet
        }
    };
    let colors: serde_json::Map<String, Value> = folder
        .project
        .class_names
        .iter()
        .enumerate()
        .map(|(id, name)| {
            let [r, g, b] = color(id);
            (name.clone(), json!(format!("#{r:02x}{g:02x}{b:02x}")))
        })
        .collect();
    let data = json!({
        "total": found.len(),
        // Row by row, left to right.
        "images": shown.iter().map(|img| folder.relative(&img.path)).collect::<Vec<_>>(),
        "colors": colors,
    });
    with_picture(data, sheet, args)
}

fn frame(args: &Args) -> CliResult<Output> {
    require_picture_target(args)?;
    let path = PathBuf::from(absolute(&args.words[0])?);
    let index = args.number::<u64>("at")?.unwrap_or(0);
    if is_image_ext(&path) && index > 0 {
        return usage("Ảnh chỉ có frame 0.");
    }
    let (width, height, _, _, rgb) =
        decode_preview_frame_rgb(&path, index, 0).map_err(|err| err.to_string())?;
    let mut picture = RgbImage::from_raw(width, height, rgb)
        .ok_or_else(|| CliError::Failed("Không đọc được frame.".to_owned()))?;
    if let Some(crop) = args.get("crop") {
        let (w, h) = parse_size(crop)?;
        if w > width || h > height {
            return Err(CliError::Failed(format!(
                "Khung cắt {crop} lớn hơn video {width}x{height}."
            )));
        }
        let (x, y) = (((width - w) / 2) as f64, ((height - h) / 2) as f64);
        let corners = [x, y, x + w as f64, y + h as f64];
        draw_rect(&mut picture, corners, [0xf1, 0xa3, 0x42], 3);
    }
    let data = json!({ "frame": index, "width": width, "height": height });
    with_picture(data, picture, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_cli(args: &[&str]) -> Result<Value, String> {
        let words = args[1..].iter().map(|a| a.to_string());
        match run_words(args[0], words) {
            Ok(done) => Ok(done.data),
            Err(CliError::Usage(message) | CliError::Failed(message)) => Err(message),
        }
    }

    #[test]
    fn extraction_flags_override_the_saved_settings() {
        let words = "thu-muc --every 0.5s --size 640x512 --ai on --confidence 20 --classes head";
        let commands = commands();
        let command = commands.iter().find(|c| c.name == "extract").unwrap();
        let parse = |words: &str| command.parse(words.split(' ').map(str::to_owned)).ok();
        let args = parse(words).unwrap();
        let saved = json!({ "crop_mode": "grid", "interval": 30.0, "ai_class_names": ["body"] });
        let options = extraction_options(&saved, &args).ok().unwrap();
        assert_eq!((options.output_width, options.output_height), (640, 512));
        assert_eq!(
            (options.interval, options.interval_unit.as_str()),
            (0.5, "seconds")
        );
        assert_eq!(options.crop_mode, "grid");
        assert!(options.ai_filter);
        assert_eq!(options.ai_confidence, 0.2);
        assert_eq!(options.ai_class_names, ["head"]);
        for wrong in [
            "a --khong-co",
            "a b",
            "a --crop tron",
            "a --ai co",
            "a --size",
        ] {
            assert!(parse(wrong).is_none(), "{wrong}");
        }
    }

    /// The whole manual path: frames in, boxes drawn, dataset out.
    #[test]
    fn an_agent_can_extract_label_and_export_a_folder() {
        let dir = tempfile::TempDir::new().unwrap();
        let folder = dir.path().join("ảnh");
        std::fs::create_dir(&folder).unwrap();
        let picture =
            |seed: u32| RgbImage::from_fn(64, 64, |x, y| Rgb([((x * y * seed) % 251) as u8; 3]));
        picture(3).save(folder.join("a.png")).unwrap();
        picture(5).save(folder.join("b.png")).unwrap();
        let root = folder.to_str().unwrap();

        let source = dir.path().join("nguồn.png");
        picture(7).save(&source).unwrap();
        let extracted = run_cli(&[
            "extract",
            root,
            "--video",
            source.to_str().unwrap(),
            "--size",
            "32x32",
            "--ai",
            "off",
        ])
        .unwrap();
        assert_eq!(extracted["exported_images"], 1);
        assert_eq!(run_cli(&["status", root]).unwrap()["images"], 3);

        run_cli(&["classes", root, "body", "head"]).unwrap();
        let added = r#"[{"class":"head","box":[4,4,20,24]}]"#;
        let labeled = run_cli(&["boxes", root, "a.png", "--add", added]).unwrap();
        assert_eq!(labeled["reviewed"], true);
        assert_eq!(labeled["boxes"][0]["class"], "head");
        assert!(folder.join("a.json").is_file());
        assert!(run_cli(&["boxes", root, "a.png", "--add", r#"[{"class":"x"}]"#]).is_err());

        let sheet = dir.path().join("bảng.png");
        let sheet = sheet.to_str().unwrap();
        let viewed = run_cli(&["view", root, "--filter", "all", "--out", sheet]).unwrap();
        assert_eq!(viewed["images"].as_array().unwrap().len(), 3);
        run_cli(&["view", root, "a.png", "--out", sheet]).unwrap();
        let drawn = image::open(sheet).unwrap().to_rgb8();
        let color = class_color(1);
        assert_eq!(drawn.get_pixel(4, 4).0, [color.r(), color.g(), color.b()]);

        let id = labeled["boxes"][0]["id"].as_str().unwrap();
        let out = dir.path().join("dataset");
        let out = out.to_str().unwrap();
        let exported = run_cli(&["export", root, "--out", out]).unwrap();
        assert_eq!(exported["image_count"], 1);
        let moved = format!(r#"[{{"id":"{id}","class":"body","box":[5,5,30,30]}}]"#);
        let moved = run_cli(&["boxes", root, "a.png", "--update", &moved]).unwrap();
        assert_eq!(moved["boxes"][0]["class"], "body");
        assert_eq!(moved["boxes"][0]["box"], json!([5.0, 5.0, 30.0, 30.0]));
        let removed = run_cli(&["boxes", root, "a.png", "--delete", id]).unwrap();
        assert_eq!(removed["boxes"], json!([]));

        run_cli(&["delete-class", root, "head"]).unwrap();
        assert_eq!(
            run_cli(&["classes", root]).unwrap()["classes"],
            json!(["body"])
        );
        run_cli(&["settings", root, "--size", "512x512", "--max", "9"]).unwrap();
        let saved = &run_cli(&["settings", root]).unwrap()["extraction_settings"];
        assert_eq!(
            (&saved["output_width"], &saved["max_frames"]),
            (&json!(512), &json!(9))
        );
        assert!(run_cli(&["delete", root, "--filter", "all"]).is_err());
    }
}
