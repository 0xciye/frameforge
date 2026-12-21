# FrameForge

<div align="center">
  <p><strong>Tạo dataset object detection từ video và ảnh — chạy cục bộ trên máy.</strong></p>
  <p>Rust · egui + wgpu (DX12/Vulkan) · ONNX Runtime DirectML · YOLO</p>
</div>

FrameForge là ứng dụng desktop Rust thuần, giao diện tối kiểu Studio (thanh bên trái, các thẻ bo góc; dùng được cả cửa sổ hẹp, hàng lọc tự xuống dòng), tạo dataset object detection bằng một pipeline duy nhất: **nhập model → nhập ảnh/video → model gắn nhãn → người dùng duyệt/gán lại → lưu dataset**. FrameForge không huấn luyện hay đánh giá model. Bản portable mở trực tiếp cửa sổ FrameForge vẽ bằng GPU.

## Quy trình chính

| Bước | Khả năng |
|---|---|
| 1. Nhập model | Trong tab Gán nhãn (kể cả khi chưa có ảnh), “Thêm model .onnx” nhập model object detection xuất từ Ultralytics (YOLOv8, YOLO11, YOLO26 hoặc kiến trúc tùy biến); FrameForge đọc class, cỡ ảnh và dạng đầu ra từ metadata, kiểm tra checksum. Dự án chưa có nhãn có thể dùng class của model. |
| 2. Nhập ảnh/video | Tab Trích ảnh: preview frame thật, Exact Center Crop theo pixel, bỏ frame nhòe do kéo chuột, gộp frame gần giống (giữ ảnh nét nhất) và tùy chọn chỉ giữ ảnh AI thấy đối tượng. |
| 3. Model gắn nhãn | Nút **Gợi ý AI** mở tab Gán nhãn; chọn ngưỡng confidence (mặc định 35%) rồi chạy gợi ý cho ảnh hiện tại hoặc cả project. Box AI ở trạng thái chờ duyệt. |
| 4. Duyệt/gán lại | Duyệt hoặc loại từng gợi ý hoặc tất cả gợi ý của ảnh, vẽ/sửa box thủ công, xác nhận ảnh trống; **Duyệt N ảnh** duyệt mọi ảnh đang lọc, kể cả ảnh không có nhãn. **Mở thư mục** (`Ctrl+O`) là mở thư mục ảnh làm việc, quét cả thư mục con, ảnh dùng tại chỗ cùng JSON của nó; ảnh dán thêm, chuyển hoặc xóa trong thư mục tự cập nhật. Nhãn lưu trong file JSON LabelMe/X-AnyLabeling cạnh từng ảnh (`anh.png` → `anh.json`, user request 2026-10-25; nếu `anh.bmp` nằm cạnh `anh.png` thì ảnh thứ hai dùng `anh.bmp.frameforge.json`); thư mục ẩn `.frameforge` giữ danh sách ảnh, danh sách lớp, cài đặt và bản sao nhãn để truy vấn nhanh. FrameForge ghi JSON sau mỗi thay đổi nhãn và đọc lại khi mở dự án, kiểm tra hoặc xuất dataset, chạy auto label; file bị sửa bên ngoài (so SHA-256 với lần ghi/đọc cuối) thắng. `shapes` chỉ chứa nhãn thật (box thủ công, box AI đã duyệt); gợi ý AI chờ duyệt/bị loại, trạng thái review và candidate âm tính nằm trong khóa `frameforge`, `checked` = ảnh đã review. Shape khác loại hoặc nhãn ngoài class dự án được giữ nguyên trong file; xóa một lớp thì box của lớp đó cũng bị xóa khỏi file. Phím tắt class: `1`–`9` theo thứ tự class ID và chữ cái đầu tên class khi không trùng; đang chọn box thì đổi class box đó, không thì chọn class để vẽ box tiếp theo. Danh sách ảnh lọc được theo Tất cả / Chưa xong / Đã duyệt / Gợi ý AI chờ duyệt / Ảnh trống chờ duyệt / Có box của từng class; phím `A`/`D` (hoặc PageUp/PageDown) ảnh trước/sau trong danh sách đang lọc, `N` ảnh chưa xong kế tiếp, `Enter` đánh dấu đã review (hoặc xác nhận ảnh trống) rồi sang ảnh chưa xong kế tiếp, `V` chọn, `W` vẽ lớp gần nhất, `H` ẩn/hiện nhãn box, kéo box đang chọn để di chuyển, `Delete`/`Backspace` xóa box đang chọn, `Delete` khi không chọn box xóa ảnh vào Thùng rác, `?` mở bảng phím tắt; toàn app dùng `Ctrl+O`; chữ `A`, `D`, `N`, `V`, `W`, `H` không dùng làm phím class. Trích xuất video mặc định ghi vào `<tên thư mục>_frames` trong thư mục đang mở, vẫn đổi được bằng nút chọn thư mục. |
| 5. Lưu dataset | Tab Dataset kiểm tra dữ liệu, chia theo video/đoạn (ảnh không có video: theo cụm ảnh liền tên), giữ nguyên tập của ảnh đã xuất lần trước và xuất YOLO có provenance cùng negative sampling. |

## Giới hạn và hành vi

- **Video và kích thước ảnh đầu ra tối đa 4K UHD 3840×2160.** Chọn **Dùng kích thước nguồn** để giữ nguyên kích thước frame. Exact Center Crop và Crop lưới giữ pixel gốc; PNG mặc định lưu không mất dữ liệu. Bộ lọc độ nét đo trực tiếp trên vùng crop.
- **Gộp frame gần trùng khi trích xuất:** crop liên tiếp thay đổi ít hơn ngưỡng (mặc định 5% trên thumbnail xám 32×32) được gom nhóm, chỉ ghi crop nét nhất. Xóa ảnh thừa bằng nút thùng rác trong tab Gán nhãn.
- **Negative sampling** mặc định giữ số ảnh trống tối đa bằng 10% số ảnh có box; ít hơn mức đó thì giữ hết, nhiều hơn thì chọn theo seed và bỏ ảnh gần trùng (dHash ≤1).
- Model `.onnx` được kiểm tra metadata detection, class schema và checksum trước khi dùng; chỉ chạy trên GPU qua DirectML (RX 6600 khoảng 13 ms/ảnh 640 px); không có GPU thì báo lỗi, không chạy CPU. YOLO26 cần xuất ONNX với `end2end=False`. Gợi ý AI cần review trước khi vào dataset.

## Lớp của dự án

Trong **Gán nhãn → Thêm lớp**, nhập mỗi tên lớp trên một dòng theo thứ tự class ID, hoặc lấy danh sách từ model. Dự án đã có box hoặc candidate AI có thể dùng **Thêm lớp** để nối vào cuối danh sách. Dự án cũ giữ danh sách lớp đã lưu. Model inference cần khớp tên và thứ tự lớp của dự án.

## Model dùng để gợi ý box

FrameForge chỉ gán box: thủ công, hoặc bằng model YOLO nhập qua “Thêm model .onnx”. Việc train, tối ưu và xuất model nằm ở công cụ riêng `C:\Users\CiyE\Desktop\yolo-train` (README riêng, không thuộc repo này). Công cụ đó train YOLO26n (`train.bat`) và YOLO26s (`train_s.bat`) chỉ bằng GPU, với môi trường riêng `C:\Users\CiyE\Desktop\yolo-train\.venv-train`; kéo thư mục lần train vào `export.bat` để có tệp `.onnx` rồi nhập vào FrameForge.

## Bắt đầu

Cần Rust stable (MSVC trên Windows). Từ thư mục repository:

Windows (PowerShell):

```powershell
cargo run -p frameforge --release
```

Engine Rust dùng onnxruntime DirectML qua crate `ort` (tự tải khi build) và giải mã video bằng Media Foundation trên GPU. DirectML đã chạy thật trên RX 6600 của máy này; GPU khác chưa kiểm chứng.

## Dùng bằng lệnh

`frameforge-cli.exe` nằm cạnh `frameforge.exe`, dành cho script và agent AI. Mỗi lệnh in một dòng JSON.

```powershell
frameforge-cli status D:\anh\valorant
frameforge-cli extract D:\anh\valorant --size 640x640 --ai on --confidence 50 --classes body,head
frameforge-cli label D:\anh\valorant
frameforge-cli view D:\anh\valorant --filter pending --limit 20 --out xem.png
frameforge-cli boxes D:\anh\valorant anh.png --reject all
frameforge-cli review D:\anh\valorant --filter pending
frameforge-cli export D:\anh\valorant --out D:\dataset --by segment
```

`images`, `view`, `review` và `delete` lọc thêm được bằng `--of <video>`, `--below <%>` và `--sort uncertain|blurry`. `frameforge-cli help` liệt kê mọi lệnh, `frameforge-cli help extract` liệt kê tùy chọn của một lệnh. Ngoài ra còn sửa và thêm box, xóa ảnh/lớp/model, lưu cài đặt trích xuất và nhập model. App đang mở cùng thư mục tự cập nhật theo.

### MCP server

`frameforge-cli mcp` cho agent dùng các lệnh trên như công cụ MCP (stdio). Cấu hình:

```json
{
  "mcpServers": {
    "frameforge": {
      "command": "C:\\duong-dan\\FrameForge\\frameforge-cli.exe",
      "args": ["mcp"]
    }
  }
}
```

## Phát triển

```powershell
cargo xtask check
cargo xtask build
cargo xtask smoke
```

Workspace gồm 3 crate Rust: `app` (giao diện `eframe/egui 0.37` + `wgpu` DX12/Vulkan), `engine-rs` (engine xử lý media, SQLite trong `.frameforge`, sidecar JSON, dataset và inference ONNX DirectML) và `xtask` (kiểm tra, đóng gói portable, smoke-check). Lệnh ngắn gọi trực tiếp in-process; tác vụ dài có hủy chạy trên tiến trình con `frameforge.exe --engine-worker`. Bản Windows portable nằm tại `target/release/FrameForge/` (3 tệp: `frameforge.exe`, `frameforge-cli.exe` và `DirectML.dll`); chép cả thư mục đi nơi khác là chạy được. Xem trạng thái và số đo chi tiết trong [DEVELOPMENT.md](DEVELOPMENT.md).

## Trạng thái

Pipeline nhập model, trích xuất media, gợi ý AI, duyệt nhãn và xuất dataset đã hoàn thiện đầy đủ trong ứng dụng desktop Rust thuần. Xem [DEVELOPMENT.md](DEVELOPMENT.md) để biết số đo thực tế trước/sau, phạm vi kiểm chứng và giới hạn.

## Tình trạng phát hành

FrameForge phiên bản `3.0.0` (2026-11-30), chỉ hỗ trợ Windows. Toàn bộ giao diện và engine viết bằng Rust thuần: thư mục portable 3 tệp khoảng **61 MiB**, RAM khi mở 4.215 ảnh ở tab Trích ảnh khoảng **229 MB**, 1 tiến trình, CPU rảnh 0,00 s. Kiểm tra máy sạch và soak video thực nhiều codec vẫn là giới hạn chưa kiểm chứng. Xem [DEVELOPMENT.md](DEVELOPMENT.md).

## Giấy phép

Mã nguồn FrameForge được cấp phép theo GNU AGPL phiên bản 3 trở lên; xem [LICENSE](LICENSE). Ứng dụng chạy model ONNX do Ultralytics xuất (không gói thư viện Ultralytics). Trước khi phân phối bản thương mại/đóng nguồn hoặc model YOLO, hãy kiểm tra [điều khoản cấp phép hiện hành của Ultralytics](https://www.ultralytics.com/license); hướng dẫn của họ nêu AGPL-3.0 hoặc giấy phép Enterprise cho các trường hợp sử dụng tương ứng. Dependency bên thứ ba vẫn giữ giấy phép riêng.

## Tài liệu

[Trạng thái phát triển](DEVELOPMENT.md) · [Hướng dẫn agent](AGENTS.md)


## Model VALORANT đã chuyển tương thích — 2026-11-30

Đã tạo riêng `VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx` cạnh model gốc trong `sysx_revamp/src/models/onnx`, không đưa model vào Git. Bỏ hậu xử lý end2end không tương thích DirectML, đổi box sang xywh và xuất thô `[1,9,33600]`; giữ nguyên 184 tensor trọng số/bias và 5 class. Engine Rust release và engine portable đều nhập và chạy 20 ảnh thật qua DirectML ở confidence 35%, trả 30 box. Chưa click-through UI hoặc so sánh chất lượng với đầu ra end2end gốc.
