//! Every command with its parameters, in one table: the command line, its help and the MCP tools are
//! all made from it.

use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::{Map, Value, json};

use super::{CliResult, usage};

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    /// Given by position.
    Word,
    /// All remaining positions.
    Words,
    Text,
    /// May be repeated.
    Texts,
    Integer,
    Number,
    Choice(&'static [&'static str]),
    OnOff,
    /// Present or not.
    Switch,
    /// Comma-separated on the command line.
    Names,
    /// JSON array of `{class, box}`, with the `id` of an existing box when true.
    Boxes(bool),
}

#[derive(Clone, Copy)]
pub struct Param {
    pub name: &'static str,
    pub kind: Kind,
    pub required: bool,
    /// Example or shape of the value, for the help.
    hint: &'static str,
    help: &'static str,
}

const fn param(name: &'static str, kind: Kind, hint: &'static str, help: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        hint,
        help,
    }
}

const fn required(name: &'static str, kind: Kind, hint: &'static str, help: &'static str) -> Param {
    Param {
        required: true,
        ..param(name, kind, hint, help)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Effect {
    Reads,
    Writes,
    /// Takes away work or files.
    Removes,
}

pub struct Spec {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: Vec<Param>,
    pub effect: Effect,
    /// Not offered to MCP clients.
    pub command_line_only: bool,
}

const FOLDER: Param = required("folder", Kind::Word, "thư mục", "Đường dẫn thư mục ảnh");
const IMAGES: Param = param(
    "images",
    Kind::Words,
    "ảnh",
    "Đường dẫn đầy đủ, đường dẫn trong thư mục hoặc tên tệp",
);
const FILTER: Param = param(
    "filter",
    Kind::Text,
    "pending",
    "Chọn ảnh: all, todo (chưa xong), reviewed, pending (có gợi ý AI chờ duyệt), empty (ảnh trống chờ duyệt), hoặc tên lớp",
);
const OF_VIDEO: Param = param(
    "of",
    Kind::Text,
    "clip.mp4",
    "Với filter: chỉ ảnh lấy từ video này",
);
const BELOW: Param = param(
    "below",
    Kind::Integer,
    "50",
    "Với filter: chỉ ảnh có box AI dưới số phần trăm này",
);
const SORT: Param = param(
    "sort",
    Kind::Choice(&["folder", "uncertain", "blurry"]),
    "",
    "Với filter: thứ tự; uncertain là AI chưa chắc trước, blurry là ảnh mờ trước",
);
const OFFSET: Param = param("offset", Kind::Integer, "0", "Bỏ qua bao nhiêu ảnh đầu");
const MODEL: Param = param(
    "model",
    Kind::Text,
    "tên|id",
    "Model đã thêm; mặc định là model hợp với thư mục",
);
const CONFIDENCE: Param = param(
    "confidence",
    Kind::Integer,
    "35",
    "Độ tin cậy tối thiểu, phần trăm từ 1 tới 99",
);

fn extraction_params() -> Vec<Param> {
    vec![
        param(
            "every",
            Kind::Text,
            "10f|0.5s",
            "Lấy một ảnh mỗi N frame (10f) hoặc N giây (0.5s)",
        ),
        param("from", Kind::Number, "giây", "Bắt đầu từ giây này"),
        param(
            "to",
            Kind::Number,
            "giây",
            "Dừng ở giây này; 0 là tới hết video",
        ),
        param(
            "max",
            Kind::Integer,
            "số ảnh",
            "Số ảnh tối đa; 0 là không giới hạn",
        ),
        param(
            "crop",
            Kind::Choice(&["center", "letterbox", "grid"]),
            "",
            "Cách cắt khung",
        ),
        param("size", Kind::Text, "640x640", "Kích thước ảnh ra"),
        param("format", Kind::Choice(&["png", "jpg"]), "", "Định dạng ảnh"),
        param("ai", Kind::OnOff, "", "Chỉ giữ ảnh mà model thấy đối tượng"),
        MODEL,
        CONFIDENCE,
        param(
            "classes",
            Kind::Names,
            "body,head",
            "Đối tượng cần tìm khi lọc AI; all là mọi lớp",
        ),
        param(
            "min-size",
            Kind::Integer,
            "20",
            "Khi lọc AI, bỏ qua đối tượng có cạnh ngắn dưới số pixel này",
        ),
        param("duplicates", Kind::OnOff, "", "Gộp ảnh gần giống"),
        param("blurry", Kind::OnOff, "", "Bỏ ảnh mờ"),
        param(
            "existing",
            Kind::Choice(&["skip", "overwrite", "rename"]),
            "",
            "Khi tệp đã có; overwrite xóa nhãn cũ của ảnh đó",
        ),
    ]
}

fn dataset_params() -> Vec<Param> {
    vec![
        param("split", Kind::Text, "80/10/10", "Tỷ lệ train/val/test"),
        param(
            "by",
            Kind::Choice(&["auto", "source", "segment"]),
            "",
            "Chia theo video, hoặc theo đoạn thời gian; auto chọn theo đoạn khi có ít video; ảnh không lấy từ video luôn chia theo cụm ảnh liền tên",
        ),
        param("segment", Kind::Integer, "30", "Số giây mỗi đoạn"),
        param(
            "empty",
            Kind::Integer,
            "10",
            "Ảnh trống tối đa, phần trăm số ảnh có box",
        ),
        param(
            "classes",
            Kind::Names,
            "body,head",
            "Chỉ lấy ảnh có đủ các lớp này",
        ),
        param(
            "keep",
            Kind::OnOff,
            "",
            "Ảnh đã xuất lần trước giữ nguyên tập train/val/test, chỉ chia ảnh mới (mặc định on); off chia lại tất cả",
        ),
    ]
}

fn with(first: &[Param], rest: Vec<Param>) -> Vec<Param> {
    first.iter().copied().chain(rest).collect()
}

pub fn commands() -> Vec<Spec> {
    use Effect::{Reads, Removes, Writes};
    let spec = |name, summary, effect, params| Spec {
        name,
        summary,
        params,
        effect,
        command_line_only: false,
    };
    let video = param(
        "video",
        Kind::Texts,
        "tệp",
        "Video cần trích; mặc định mọi video trong thư mục",
    );
    let frames_dir = param(
        "out",
        Kind::Text,
        "thư mục",
        "Nơi ghi ảnh; mặc định <thư mục>\\<tên>_frames",
    );
    let picture = param("out", Kind::Text, "tệp.png", "Ghi hình ra tệp");
    vec![
        spec(
            "status",
            "Số ảnh, số box, lớp, video và cài đặt trích ảnh của một thư mục",
            Reads,
            vec![FOLDER],
        ),
        spec(
            "images",
            "Liệt kê ảnh kèm box (tọa độ pixel)",
            Reads,
            vec![
                FOLDER,
                FILTER,
                OF_VIDEO,
                BELOW,
                SORT,
                param("limit", Kind::Integer, "50", "Số ảnh mỗi lần"),
                OFFSET,
            ],
        ),
        spec(
            "extract",
            "Trích ảnh từ video; tùy chọn không ghi lấy theo cài đặt đã lưu của thư mục",
            Writes,
            with(&[FOLDER, video, frames_dir], extraction_params()),
        ),
        spec(
            "settings",
            "Xem, hoặc lưu cài đặt trích ảnh của thư mục (app dùng chung)",
            Writes,
            with(&[FOLDER], extraction_params()),
        ),
        spec(
            "label",
            "Gợi ý box bằng AI cho mọi ảnh chưa có box, hoặc chỉ các ảnh nêu tên; gợi ý cần được duyệt",
            Writes,
            vec![
                FOLDER,
                IMAGES,
                MODEL,
                CONFIDENCE,
                param(
                    "replace",
                    Kind::Switch,
                    "",
                    "Ghi đè cả ảnh đã có box, kể cả box người dùng vẽ",
                ),
                param(
                    "use-model-classes",
                    Kind::Switch,
                    "",
                    "Đổi lớp của thư mục theo model khi thư mục chưa có nhãn",
                ),
            ],
        ),
        spec(
            "view",
            "Xem ảnh với box vẽ lên; nhiều ảnh ghép thành một bảng, từ trái sang phải",
            Reads,
            vec![
                FOLDER,
                IMAGES,
                FILTER,
                OF_VIDEO,
                BELOW,
                SORT,
                param("limit", Kind::Integer, "20", "Số ảnh trong bảng"),
                OFFSET,
                param("columns", Kind::Integer, "5", "Số cột của bảng"),
                picture,
            ],
        ),
        spec(
            "frame",
            "Xem một frame của video",
            Reads,
            vec![
                required("video", Kind::Word, "video", "Đường dẫn video"),
                param("at", Kind::Integer, "0", "Số thứ tự frame, từ 0"),
                param("crop", Kind::Text, "640x640", "Vẽ khung cắt tâm cỡ này"),
                picture,
            ],
        ),
        spec(
            "boxes",
            "Xem hoặc sửa box của một ảnh",
            Writes,
            vec![
                FOLDER,
                required("image", Kind::Word, "ảnh", "Đường dẫn hoặc tên tệp của ảnh"),
                param(
                    "approve",
                    Kind::Names,
                    "all|id,...",
                    "Duyệt gợi ý AI; all gồm cả ảnh trống",
                ),
                param(
                    "reject",
                    Kind::Names,
                    "all|id,...",
                    "Bỏ gợi ý AI; all gồm cả gợi ý ảnh trống",
                ),
                param("delete", Kind::Names, "id,...", "Xóa box"),
                param(
                    "update",
                    Kind::Boxes(true),
                    "[{\"id\":\"..\",\"class\":\"head\",\"box\":[x1,y1,x2,y2]}]",
                    "Đổi lớp hoặc vị trí của box có sẵn",
                ),
                param(
                    "add",
                    Kind::Boxes(false),
                    "[{\"class\":\"body\",\"box\":[x1,y1,x2,y2]}]",
                    "Thêm box",
                ),
            ],
        ),
        spec(
            "review",
            "Duyệt cả ảnh: chấp nhận mọi gợi ý AI và ảnh trống",
            Writes,
            vec![FOLDER, IMAGES, FILTER, OF_VIDEO, BELOW, SORT],
        ),
        spec(
            "delete",
            "Chuyển ảnh và nhãn của nó vào Thùng rác",
            Removes,
            vec![FOLDER, IMAGES, FILTER, OF_VIDEO, BELOW, SORT],
        ),
        spec(
            "classes",
            "Xem, hoặc đặt danh sách lớp; khi đã có nhãn chỉ thêm được lớp vào cuối",
            Writes,
            vec![
                FOLDER,
                param(
                    "names",
                    Kind::Words,
                    "lớp",
                    "Danh sách lớp đầy đủ theo thứ tự ID",
                ),
            ],
        ),
        spec(
            "delete-class",
            "Xóa một lớp cùng mọi box của nó",
            Removes,
            vec![FOLDER, required("class", Kind::Word, "lớp", "Tên lớp")],
        ),
        spec(
            "check",
            "Thử chia dataset mà không ghi: số ảnh, số box, cảnh báo",
            Reads,
            with(&[FOLDER], dataset_params()),
        ),
        spec(
            "export",
            "Xuất dataset YOLO từ các ảnh đã duyệt",
            Writes,
            with(
                &[
                    FOLDER,
                    required("out", Kind::Text, "thư mục", "Nơi tạo thư mục dataset mới"),
                ],
                dataset_params(),
            ),
        ),
        spec("models", "Model đã thêm và tình trạng GPU", Reads, vec![]),
        spec(
            "import-model",
            "Thêm model YOLO .onnx xuất từ Ultralytics",
            Writes,
            vec![required("file", Kind::Word, "tệp.onnx", "Đường dẫn model")],
        ),
        spec(
            "delete-model",
            "Xóa model khỏi FrameForge; tệp gốc vẫn còn",
            Removes,
            vec![required("model", Kind::Word, "tên|id", "Model cần xóa")],
        ),
        Spec {
            command_line_only: true,
            ..spec(
                "call",
                "Gọi thẳng một lệnh của engine",
                Writes,
                vec![
                    required("command", Kind::Word, "lệnh engine", "Tên lệnh"),
                    param("arguments", Kind::Word, "JSON", "Tham số, hoặc @tệp.json"),
                ],
            )
        },
    ]
}

/// What surrounds one run of a command.
#[derive(Default)]
pub struct Hooks {
    pub progress: Option<Box<dyn Fn(Value)>>,
    /// Creating this file stops a long command, keeping what it finished.
    pub cancel_file: Option<PathBuf>,
    /// The caller shows pictures itself, so they need no output file.
    pub shows_pictures: bool,
}

#[derive(Default)]
pub struct Args {
    pub words: Vec<String>,
    values: HashMap<&'static str, Vec<String>>,
    switches: Vec<&'static str>,
    pub hooks: Hooks,
}

impl Spec {
    pub fn parse(&self, words: impl IntoIterator<Item = String>) -> CliResult<Args> {
        let mut args = Args::default();
        let mut words = words.into_iter();
        while let Some(word) = words.next() {
            let Some(name) = word.strip_prefix("--") else {
                args.words.push(word);
                continue;
            };
            if name == "progress" {
                args.hooks.progress = Some(Box::new(|event| eprintln!("{event}")));
                continue;
            }
            let flag = self
                .params
                .iter()
                .find(|p| p.name == name && !matches!(p.kind, Kind::Word | Kind::Words));
            let Some(flag) = flag else {
                return usage(format!("Lệnh {} không có --{name}.", self.name));
            };
            if flag.kind == Kind::Switch {
                args.switches.push(flag.name);
                continue;
            }
            let Some(value) = words.next() else {
                return usage(format!("--{name} thiếu giá trị."));
            };
            args.values.entry(flag.name).or_default().push(value);
        }
        self.require(args)
    }

    /// Arguments of an MCP tool call. Names use `_` where the command line has `-`.
    pub fn read_json(&self, values: &Map<String, Value>) -> CliResult<Args> {
        let known = |name: &str| self.params.iter().any(|p| p.name.replace('-', "_") == name);
        if let Some(name) = values.keys().find(|name| !known(name)) {
            return usage(format!("{} không có tham số {name}.", self.tool_name()));
        }
        let mut args = Args::default();
        for param in &self.params {
            let value = match values.get(&param.name.replace('-', "_")) {
                None | Some(Value::Null) => continue,
                Some(value) => value,
            };
            let texts = || -> Option<Vec<String>> {
                let items = value.as_array()?.iter();
                items.map(|v| v.as_str().map(str::to_owned)).collect()
            };
            let found = match param.kind {
                Kind::Word | Kind::Text | Kind::Choice(_) => {
                    value.as_str().map(|text| vec![text.to_owned()])
                }
                Kind::Words | Kind::Texts => texts(),
                Kind::Names => texts().map(|names| vec![names.join(",")]),
                Kind::Integer | Kind::Number => {
                    value.as_f64().map(|number| vec![number.to_string()])
                }
                Kind::OnOff | Kind::Switch => value
                    .as_bool()
                    .map(|on| vec![if on { "on" } else { "off" }.to_owned()]),
                Kind::Boxes(_) => value.is_array().then(|| vec![value.to_string()]),
            };
            let Some(found) = found else {
                return usage(format!("Tham số {} sai kiểu.", param.name));
            };
            match param.kind {
                Kind::Word | Kind::Words => args.words.extend(found),
                Kind::Switch if found[0] == "on" => args.switches.push(param.name),
                Kind::Switch => {}
                _ => {
                    args.values.insert(param.name, found);
                }
            }
        }
        self.require(args)
    }

    fn require(&self, args: Args) -> CliResult<Args> {
        let positions: Vec<&Param> = self
            .params
            .iter()
            .filter(|p| p.kind == Kind::Word)
            .collect();
        if let Some(missing) = positions.get(args.words.len()).filter(|p| p.required) {
            return usage(format!("Thiếu {}.", missing.hint));
        }
        let takes_more = self.params.iter().any(|p| p.kind == Kind::Words);
        if args.words.len() > positions.len() && !takes_more {
            let extra = &args.words[positions.len()];
            return usage(format!("Không hiểu {extra}."));
        }
        for param in &self.params {
            let value = args.get(param.name);
            if param.required && param.kind != Kind::Word && value.is_none() {
                return usage(format!("Thiếu --{}.", param.name));
            }
            let Some(value) = value else { continue };
            match param.kind {
                Kind::Choice(allowed) if !allowed.contains(&value) => {
                    return usage(format!("--{} nhận {}.", param.name, allowed.join("|")));
                }
                Kind::OnOff if !matches!(value, "on" | "off") => {
                    return usage(format!("--{} nhận on hoặc off.", param.name));
                }
                _ => {}
            }
        }
        Ok(args)
    }

    fn synopsis(&self) -> String {
        let mut text = self.name.to_owned();
        for param in &self.params {
            match param.kind {
                Kind::Word if param.required => text += &format!(" <{}>", param.hint),
                Kind::Word => text += &format!(" [{}]", param.hint),
                Kind::Words => text += &format!(" [{}...]", param.hint),
                _ => {}
            }
        }
        text
    }

    pub fn help(&self) -> String {
        let mut text = format!("frameforge-cli {}\n\n{}.\n", self.synopsis(), self.summary);
        for param in &self.params {
            let usage = match param.kind {
                Kind::Word | Kind::Words => format!("<{}>", param.hint),
                Kind::Switch => format!("--{}", param.name),
                Kind::OnOff => format!("--{} on|off", param.name),
                Kind::Choice(allowed) => format!("--{} {}", param.name, allowed.join("|")),
                _ => format!("--{} {}", param.name, param.hint),
            };
            let more = match param.kind {
                Kind::Texts => " (lặp lại được)",
                Kind::Word => "",
                _ if param.required => " (bắt buộc)",
                _ => "",
            };
            text += &format!("\n  {usage}\n      {}{more}", param.help);
        }
        text
    }

    /// Name of the MCP tool.
    pub fn tool_name(&self) -> String {
        self.name.replace('-', "_")
    }

    pub fn tool(&self) -> Value {
        let mut properties = Map::new();
        let mut needed = Vec::new();
        for param in &self.params {
            let name = param.name.replace('-', "_");
            let mut schema = match param.kind {
                Kind::Word | Kind::Text => json!({ "type": "string" }),
                Kind::Words | Kind::Texts | Kind::Names => {
                    json!({ "type": "array", "items": { "type": "string" } })
                }
                Kind::Integer => json!({ "type": "integer", "minimum": 0 }),
                Kind::Number => json!({ "type": "number", "minimum": 0 }),
                Kind::Choice(allowed) => json!({ "type": "string", "enum": allowed }),
                Kind::OnOff | Kind::Switch => json!({ "type": "boolean" }),
                Kind::Boxes(existing) => box_list_schema(existing),
            };
            let example = match param.kind {
                Kind::Text => format!(" (ví dụ {})", param.hint),
                _ => String::new(),
            };
            schema["description"] = json!(format!("{}{example}", param.help));
            if param.required {
                needed.push(name.clone());
            }
            properties.insert(name, schema);
        }
        json!({
            "name": self.tool_name(),
            "description": self.summary,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": needed,
                "additionalProperties": false,
            },
            "annotations": {
                "readOnlyHint": self.effect == Effect::Reads,
                "destructiveHint": self.effect == Effect::Removes,
                "openWorldHint": false,
            },
        })
    }
}

fn box_list_schema(existing: bool) -> Value {
    let mut item = json!({
        "type": "object",
        "properties": {
            "class": { "type": "string" },
            "box": {
                "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4,
                "description": "[x1, y1, x2, y2] theo pixel của ảnh",
            },
        },
        "required": ["class", "box"],
    });
    if existing {
        item["properties"]["id"] = json!({ "type": "string" });
        item["required"] = json!(["id"]);
    }
    json!({ "type": "array", "items": item })
}

pub fn help() -> String {
    let commands = commands();
    let width = commands.iter().map(|c| c.synopsis().chars().count()).max();
    let mut text = "frameforge-cli <lệnh> [tham số]\n".to_owned();
    for command in &commands {
        let synopsis = command.synopsis();
        let gap = width.unwrap_or(0) - synopsis.chars().count() + 3;
        text += &format!("\n  {synopsis}{}{}", " ".repeat(gap), command.summary);
    }
    text += "

  help <lệnh>    Tham số của một lệnh
  mcp            Chạy MCP server qua stdin/stdout

Mỗi lệnh in một dòng JSON: {\"ok\":true,...} hoặc {\"ok\":false,\"error\":\"...\"}.
Mã thoát: 0 xong, 1 lỗi, 2 sai cú pháp. --progress in tiến độ ra stderr.
Tham số JSON có thể đặt trong tệp: @duong_dan.json.";
    text
}

impl Args {
    pub fn has(&self, switch: &str) -> bool {
        self.switches.contains(&switch)
    }

    /// Whether anything besides positions was given.
    pub fn has_values(&self) -> bool {
        !self.values.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name)?.last().map(String::as_str)
    }

    pub fn all(&self, name: &str) -> &[String] {
        self.values.get(name).map_or(&[], Vec::as_slice)
    }

    pub fn number<T: std::str::FromStr>(&self, name: &str) -> CliResult<Option<T>> {
        match self.get(name).map(str::parse) {
            None => Ok(None),
            Some(Ok(number)) => Ok(Some(number)),
            Some(Err(_)) => usage(format!("--{name} phải là số hợp lệ.")),
        }
    }

    pub fn on_off(&self, name: &str) -> Option<bool> {
        self.get(name).map(|value| value == "on")
    }

    pub fn list(&self, name: &str) -> Vec<String> {
        self.get(name)
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(str::to_owned)
            .collect()
    }

    /// Confidence as a fraction; commands take whole percents like the app.
    pub fn confidence(&self) -> CliResult<Option<f64>> {
        match self.number::<u32>("confidence")? {
            Some(percent) if !(1..=99).contains(&percent) => usage("--confidence nhận 1 tới 99."),
            percent => Ok(percent.map(|p| p as f64 / 100.0)),
        }
    }
}
