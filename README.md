# FrameForge

<div align="center">
  <p><strong>Tạo dataset object detection từ video và ảnh — chạy cục bộ trên máy.</strong></p>
  <p>Rust · egui + wgpu (DX12/Vulkan) · ONNX Runtime DirectML · YOLO</p>
</div>

FrameForge là ứng dụng desktop Rust thuần tạo dataset object detection bằng một pipeline duy nhất: **nhập model → nhập ảnh/video → model gắn nhãn → người dùng duyệt/gán lại → lưu dataset**. FrameForge không huấn luyện hay đánh giá model. Bản portable mở trực tiếp cửa sổ FrameForge vẽ bằng GPU; không dùng WebView2, trình duyệt, Node hay Python.

## Quy trình chính

| Bước | Khả năng |
|---|---|
| 1. Nhập model | Trong tab Gán nhãn (kể cả khi chưa có ảnh), “Nhập model .onnx” nhập model object detection xuất từ Ultralytics (YOLOv8, YOLO11, YOLO26 hoặc kiến trúc tùy biến); FrameForge đọc class, cỡ ảnh và dạng đầu ra từ metadata, kiểm tra checksum. Dự án chưa có nhãn có thể dùng class của model. |
| 2. Nhập ảnh/video | Tab Trích xuất: preview frame thật, Exact Center Crop theo pixel, lọc ảnh mờ và gộp frame gần giống (giữ ảnh nét nhất). |
| 3. Model gắn nhãn | Nút **Auto label** mở tab Gán nhãn; chọn ngưỡng confidence (mặc định 35%) rồi chạy gợi ý cho ảnh hiện tại hoặc cả project. Box AI ở trạng thái chờ duyệt. |
| 4. Duyệt/gán lại | Duyệt hoặc loại từng gợi ý hoặc tất cả gợi ý của ảnh, vẽ/sửa box thủ công, xác nhận ảnh trống. Nút **Nhập ảnh** trên toolbar thêm một hoặc nhiều thư mục ảnh có sẵn (quét cả thư mục con) vào dự án đã lưu, ảnh dùng tại chỗ; ảnh đã có JSON vào dự án cùng nhãn của nó. Chỉ khi có JSON của công cụ khác app mới hỏi đánh dấu ảnh có box là đã review. Nhãn lưu trong file JSON LabelMe/X-AnyLabeling cạnh từng ảnh (`anh.png` → `anh.json`, user request 2026-10-25); `.ffproj` chỉ giữ danh sách ảnh, cài đặt và bản sao nhãn để truy vấn nhanh. FrameForge ghi JSON sau mỗi thay đổi nhãn và đọc lại khi mở dự án, kiểm tra hoặc xuất dataset, chạy auto label; file bị sửa bên ngoài (so SHA-256 với lần ghi/đọc cuối) thắng. `shapes` chỉ chứa nhãn thật (box thủ công, box AI đã duyệt); gợi ý AI chờ duyệt/bị loại, trạng thái review và candidate âm tính nằm trong khóa `frameforge`, `checked` = ảnh đã review. Shape khác loại hoặc nhãn ngoài class dự án được giữ nguyên trong file. Phím tắt class: `1`–`9` theo thứ tự class ID và chữ cái đầu tên class khi không trùng; đang chọn box thì đổi class box đó, không thì chọn class để vẽ box tiếp theo. Danh sách ảnh lọc được theo Tất cả / Chưa xong / Đã review / Có gợi ý AI chờ duyệt / Ảnh trống chờ xác nhận / Có box của từng class; phím `A`/`D` (hoặc PageUp/PageDown) ảnh trước/sau trong danh sách đang lọc, `N` ảnh chưa xong kế tiếp, `Enter` đánh dấu đã review rồi sang ảnh chưa xong kế tiếp, `E` xác nhận ảnh trống, `V` chọn, `W` vẽ lớp gần nhất, `H` ẩn/hiện nhãn box, `Delete`/`Backspace` xóa box, `?` mở bảng phím tắt; toàn app dùng `Ctrl+S`/`Ctrl+O`/`Ctrl+N`; chữ `A`, `D`, `N`, `V`, `W`, `H`, `E` không dùng làm phím class. Trích xuất video không cần chọn thư mục khi dự án đã lưu: mặc định ghi vào `<tên dự án>_frames` cạnh file `.ffproj` (engine tạo thư mục; allowlist Rust nhận thư mục chưa tồn tại nếu thư mục cha có sẵn), vẫn đổi được bằng nút chọn thư mục. |
| 5. Lưu dataset | Tab Dataset kiểm tra dữ liệu, chia theo video/đoạn và xuất YOLO có provenance cùng negative sampling. |

## Giới hạn và hành vi

- **Video và kích thước ảnh đầu ra tối đa 4K UHD 3840×2160.** Chọn **Dùng kích thước nguồn** để giữ nguyên kích thước frame. Exact Center Crop và Crop lưới giữ pixel gốc; PNG mặc định lưu không mất dữ liệu. Bộ lọc độ nét đo trực tiếp trên vùng crop.
- **Gộp frame gần trùng khi trích xuất:** crop liên tiếp thay đổi ít hơn ngưỡng (mặc định 5% trên thumbnail xám 32×32) được gom nhóm, chỉ ghi crop nét nhất. Không còn tab Lọc ảnh cho ảnh đã có trong dự án (gỡ 2026-11-30); xóa ảnh thừa bằng nút thùng rác trong tab Gán nhãn.
- **Negative sampling** mặc định nhắm tỷ lệ tối đa 10% trên dataset cuối và cũng bỏ ảnh gần trùng (dHash ≤1).
- Model `.onnx` được kiểm tra metadata detection, class schema và checksum trước khi dùng; chỉ chạy trên GPU qua DirectML (RX 6600 khoảng 13 ms/ảnh 640 px); không có GPU thì báo lỗi, không chạy CPU. YOLO26 cần xuất ONNX với `end2end=False`. Gợi ý AI cần review trước khi vào dataset.
- Checkpoint không ghi `imgsz` sẽ đọc `args.yaml` cùng run; nếu cả hai thiếu metadata, dùng mặc định 640 và báo rõ.

## Lớp của dự án

Trong **Gán nhãn → Khai báo lớp**, nhập mỗi tên lớp trên một dòng theo thứ tự class ID, hoặc lấy danh sách từ model. Dự án đã có box hoặc candidate AI có thể dùng **Thêm lớp** để nối vào cuối danh sách. Dự án cũ giữ danh sách lớp đã lưu. Model inference cần khớp tên và thứ tự lớp của dự án.

## Model dùng để gợi ý box

FrameForge chỉ gán box: thủ công, hoặc bằng model YOLO nhập qua “Nhập model .onnx”. Việc train, tối ưu và xuất model nằm ở công cụ riêng `C:\Users\CiyE\Desktop\yolo-train` (README riêng, không thuộc repo này). Công cụ đó train YOLO26n (`train.bat`) và YOLO26s (`train_s.bat`) chỉ bằng GPU, với môi trường riêng `C:\Users\CiyE\Desktop\yolo-train\.venv-train`; kéo thư mục lần train vào `export.bat` để có tệp `.onnx` rồi nhập vào FrameForge.

## Bắt đầu

Chỉ cần Rust stable (MSVC trên Windows); không cần Python hay Node.js. Từ thư mục repository:

Windows (PowerShell):

```powershell
cargo run -p frameforge --release
```

Engine Rust dùng onnxruntime DirectML qua crate `ort` (tự tải khi build) và giải mã video bằng Media Foundation trên GPU. DirectML đã chạy thật trên RX 6600 của máy này; GPU khác chưa kiểm chứng.

## Phát triển

```powershell
cargo xtask check
cargo xtask build
cargo xtask smoke
```

Workspace gồm 3 crate Rust: `app` (giao diện `eframe/egui 0.37` + `wgpu` DX12/Vulkan), `engine-rs` (engine xử lý media, SQLite `.ffproj`, sidecar JSON, dataset và inference ONNX DirectML) và `xtask` (kiểm tra, đóng gói portable, smoke-check). Lệnh ngắn gọi trực tiếp in-process; tác vụ dài có hủy chạy trên tiến trình con `frameforge.exe --engine-worker`. Bản Windows portable nằm tại `target/release/FrameForge/` (2 tệp: `frameforge.exe` và `DirectML.dll`). Xem trạng thái và số đo chi tiết trong [DEVELOPMENT.md](DEVELOPMENT.md).

## Trạng thái

Pipeline nhập model, trích xuất media, gợi ý AI, duyệt nhãn và xuất dataset đã hoàn thiện đầy đủ trong ứng dụng desktop Rust thuần; các phần huấn luyện, đánh giá model, Champion/Challenger, lineage dataset, tab Lọc ảnh và Smart Folder Discovery đã được gỡ. Xem [DEVELOPMENT.md](DEVELOPMENT.md) để biết số đo thực tế trước/sau, phạm vi kiểm chứng và giới hạn.

## Tình trạng phát hành

FrameForge phiên bản `3.0.0` (2026-11-30), chỉ hỗ trợ Windows. Toàn bộ giao diện và engine viết bằng Rust thuần, không cần WebView2, Node hay Python: thư mục portable 2 tệp **61,11 MiB** (`frameforge.exe` + `DirectML.dll`), RAM khi mở 4.215 ảnh ở tab Trích xuất khoảng **229 MB** (giảm ~75% so với bản Tauri cũ 907–934 MB), 1 tiến trình, CPU rảnh 0,00 s. Kiểm tra máy sạch và soak video thực nhiều codec vẫn là giới hạn chưa kiểm chứng. Xem [DEVELOPMENT.md](DEVELOPMENT.md).

## Giấy phép

Mã nguồn FrameForge được cấp phép theo GNU AGPL phiên bản 3 trở lên; xem [LICENSE](LICENSE). Ứng dụng chạy model ONNX do Ultralytics xuất (không gói thư viện Ultralytics). Trước khi phân phối bản thương mại/đóng nguồn hoặc model YOLO, hãy kiểm tra [điều khoản cấp phép hiện hành của Ultralytics](https://www.ultralytics.com/license); hướng dẫn của họ nêu AGPL-3.0 hoặc giấy phép Enterprise cho các trường hợp sử dụng tương ứng. Dependency bên thứ ba vẫn giữ giấy phép riêng.

## Tài liệu

[Phạm vi sản phẩm](PRODUCT.md) · [Thiết kế](DESIGN.md) · [Trạng thái phát triển](DEVELOPMENT.md) · [Hướng dẫn agent](AGENTS.md)


## Model VALORANT đã chuyển tương thích — 2026-11-30

Đã tạo riêng `VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx` cạnh model gốc trong `sysx_revamp/src/models/onnx`, không đưa model vào Git. Bỏ hậu xử lý end2end không tương thích DirectML, đổi box sang xywh và xuất thô `[1,9,33600]`; giữ nguyên 184 tensor trọng số/bias và 5 class. Engine Rust release và engine portable hiện có đều nhập và chạy 20 ảnh thật qua DirectML ở confidence 35%, trả 30 box. Chưa click-through UI hoặc so sánh chất lượng với đầu ra end2end gốc.
