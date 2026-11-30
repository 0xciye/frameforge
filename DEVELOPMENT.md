# Phát triển FrameForge

## Trạng thái hiện tại

| Khả năng | Trạng thái | Ghi chú |
|---|---|---|
| Ứng dụng desktop Rust thuần (`eframe/egui 0.37 + wgpu`) | TESTED_WINDOWS_LOCAL | Giao diện tiếng Việt vẽ trực tiếp bằng GPU (DX12 ưu tiên, fallback Vulkan, không OpenGL), nhúng Inter v4.1 + Lucide; 3 tab (1 Trích xuất · 2 Gán nhãn · 3 Dataset); gỡ hoàn toàn Tauri/React/WebView2/Node (2026-11-30). |
| Phạm vi pipeline | IMPLEMENTED | Chỉ còn nhập model → nhập ảnh/video → model gắn nhãn → người dùng duyệt/gán lại → lưu dataset. Training, fine-tune, evaluation, Champion/Challenger, lineage/replay dataset, tab Lọc ảnh và Smart Folder Discovery đã gỡ. |
| Windows portable Rust thuần (`cargo xtask build`) | TESTED_WINDOWS_LOCAL | Thư mục `target/release/FrameForge/` gồm đúng 2 tệp (`frameforge.exe` + `DirectML.dll`, ~61,1 MiB); không cần WebView2, Node hay Python; `cargo xtask smoke` xác nhận `health=ok` + GPU DirectML trên RX 6600. Chưa kiểm chứng máy sạch. |
| Backend in-process & worker tách tiến trình | TESTED_WINDOWS_LOCAL | Lệnh ngắn gọi trực tiếp thư viện `frameforge-engine` trên thread pool 3 luồng + hàng đợi ghi tuần tự FIFO; 3 lệnh dài có hủy chạy trên tiến trình con `frameforge.exe --engine-worker` (`CREATE_NO_WINDOW`, `cancel_file`, giới hạn stderr 256 KiB). |
| Nhập media, metadata, preview, timeline | TESTED_WINDOWS_LOCAL | Dialog native (`rfd`), kéo thả, Windows Media Foundation D3D11 + `image`/`zune-png` giải mã trực tiếp sang texture GPU (không base64); video tối đa 3840×2160; seek chạy luồng nền bỏ request cũ. |
| Exact Center Crop, preview overlay | TESTED_WINDOWS_LOCAL | Preview hiển thị frame nguồn thật trên texture GPU và vẽ khung cam liền nét (hoặc lưới mảnh) đúng pixel nguồn; đã kiểm chứng trên ảnh chụp bản portable và unit test `grid.rs`. |
| Trích frame, lọc crop, letterbox/grid, JPG/PNG | TESTED_ENGINE | Blur và độ khác biệt (`gray_pixel` khớp OpenCV) tính trên crop nguồn; crop liên tiếp gần giống gộp nhóm, chỉ ghi crop nét nhất; worker `extract_frames` có tiến độ, hủy và xác nhận ghi đè. |
| Dự án SQLite `.ffproj` & sidecar JSON | TESTED_ENGINE | Create/save/load; schema v1/v2/v3 migrate lên v4 khi ghi; đồng bộ 2 chiều với JSON LabelMe cạnh ảnh (`sidecar.rs`); annotation và negative candidate AI lưu provenance/fingerprint. |
| Inference ONNX GPU-only (`onnx_detector.rs`) | TESTED_WINDOWS_LOCAL | `ort` DirectML: chỉ chạy GPU (`disable_cpu_ep_fallback=1`), delay-load `DirectML.dll`, letterbox như Ultralytics, đầu ra thô NMS IoU 0,7; mặc định confidence 35%. Đã chạy thật trên RX 6600 với YOLO26n/s và `VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx`. |
| Auto-label, Gán nhãn thủ công & lớp dự án | TESTED_WINDOWS_LOCAL | Texture GPU mượt (`TextureFilter::Linear` theo X-AnyLabeling), zoom lăn chuột `1,15×`, vẽ box liên tiếp, 8 tay nắm, undo/redo giữ tombstone `rejected`, thêm & xóa lớp (`delete_project_class`), xóa ảnh vào Thùng rác (`Shift+Delete`), duyệt/loại AI và xác nhận ảnh trống (`Enter`/`E`). Người dùng đã chạy thử trực tiếp trên dự án `valorant` (4.215 ảnh). |
| Dataset validation, negative sampling & YOLO export | TESTED_WINDOWS_LOCAL | Tự chạy `validate_dataset` debounce 250 ms, đối chiếu khớp 100% `data.yaml` + YOLO `.txt` + sidecar `.json` giữa `frameforge.exe --engine-worker` và `frameforge-engine.exe`; negative sampling theo seed + dHash ≤1; mục `Không xuất` nhảy thẳng sang bộ lọc tab Gán nhãn. |
| Khôi phục phiên & tùy chọn cục bộ | TESTED_WINDOWS_LOCAL | Snapshot phiên tự lưu/khôi phục qua hàng đợi FIFO (`light` khi dự án đã lưu không đổi); tùy chọn UI (`ui-prefs.json` ghi nguyên tử trong App Data thay cho `localStorage`). |
| CI GitHub Actions (`windows-latest`) | IMPLEMENTED | Chuyển sang Rust thuần: `cargo xtask check`, `cargo xtask build`, `FRAMEFORGE_ALLOW_NO_GPU=1 cargo xtask smoke`; cấu hình mới chưa có run trên GitHub Actions. |
| Ký executable Windows | NOT_REQUIRED | Chưa ký; chỉ nhắm chạy trên máy Windows phát triển này. |

Thứ tự tiếp theo: tiếp tục sử dụng thực tế bản portable `3.0.0`, bổ sung soak test video 4K nhiều codec nếu cần và kiểm chứng trên máy sạch khi muốn phân phối rộng.

## Trạng thái phát hành 3.0.0

**Phiên bản `3.0.0` (2026-11-30): ứng dụng desktop Rust thuần (`egui + wgpu`), chỉ hỗ trợ Windows.** Đã gỡ hoàn toàn Tauri, React, TypeScript, WebView2, Node/pnpm và Python. Các giới hạn chưa kiểm chứng còn lại: máy Windows sạch, GPU ngoài RX 6600, và soak test nhiều giờ video thực đa codec.

## Đo hiệu năng media

Batch tổng hợp 4 giờ nguồn FHD: bốn bản sao của cùng một fixture H.264 dài một giờ, mỗi nguồn 1920×1080 ở 30 fps. Engine giải mã xấp xỉ 432.000 frame, lấy mẫu mỗi giây và ghi 14.400 crop tâm 320×320 JPG. Một tiến trình hoàn tất trong 519,16 giây (27,74× tổng thời lượng nguồn), không có lỗi; output 48.064.436 byte và peak RSS 892,3 MiB. Fixture tạo mất thêm 158,6 giây, không tính vào thời gian extraction. RSS mẫu tăng nhẹ từ khoảng 855 MiB lên peak 892,3 MiB trong suốt batch.

Đây là một lượt chạy khoảng 8,7 phút với nội dung tổng hợp lặp lại và một codec. Kết quả xác nhận batch dài theo thời lượng nguồn; chưa xác nhận soak nhiều giờ theo thời gian thực, video người dùng, nội dung đa dạng hoặc codec khác. Đây là media extraction benchmark, không phải model deployment benchmark.

## Nhật ký chuyển sang app desktop Rust thuần (egui + wgpu, 2026-11-30)

### N0 — Số gốc app Tauri cũ và công cụ tạo dự án 100.000 ảnh tổng hợp

- **Môi trường đo:** Windows 11, CPU i3-12100F (4 nhân, 8 luồng), RAM 15,9 GB, GPU RX 6600 8 GB.
- **Đo app Tauri cũ** (`src-tauri\target\release\FrameForge\frameforge.exe`, `measure_app.ps1`, 3 lượt liên tiếp, mở sẵn dự án `valorant` 4.215 ảnh):
  - Lượt 1: `window=126 ms`, Working Set **934 MB**, Private **769 MB**, CPU rảnh 5 s: `0,00 s`
  - Lượt 2: `window=38 ms`, Working Set **907 MB**, Private **748 MB**, CPU rảnh 5 s: `0,02 s`
  - Lượt 3: `window=35 ms`, Working Set **907 MB**, Private **748 MB**, CPU rảnh 5 s: `0,02 s`
  - Cây tiến trình: `frameforge×1`, `frameforge-engine×1`, `msedgewebview2×6`, `conhost×1`.
  - Frame time trong WebView (zoom/pan 4K + 300 box, chuyển ảnh A/D, cuộn 100.000 dòng): chưa đo.
- **Công cụ tổng hợp 100.000 ảnh (`engine-rs/examples/make_big_project.rs`):** tạo 100 ảnh mẫu 640×640 PNG trong thư mục tạm rồi `std::fs::hard_link` thành 100.000 ảnh (chia nhóm 1.000 link/mẫu để đúng giới hạn 1.023 hard link của NTFS), tạo `.ffproj` qua `create_project` + `import_images`, đặt `FRAMEFORGE_APP_DATA` trong thư mục tạm.
  - Chạy thật `--count 100000 --cleanup`: **100.000 ảnh** trong **18,90 s** (`hard_link`: 16,63 s, `import_images`: **2,21 s**), kích thước `.ffproj`: **45,62 MB**.

### N1 — Workspace Cargo, khung app Rust thuần (`egui + eframe + wgpu`) và trang mẫu giao diện

- **Workspace & crate:** Tạo Cargo workspace ở gốc (`Cargo.toml`: `engine-rs`, `app`, `xtask`; `exclude = ["src-tauri"]`), `.cargo/config.toml` (`cargo xtask`), cập nhật `scripts/build_engine.mjs` để nhận cả `target/release` của workspace (app Tauri cũ vẫn build/test bình thường).
- **Phiên bản crate đã chọn (`Cargo.lock`):** `eframe 0.37.0` (bật `wgpu`, `accesskit`, `clipboard`, `persistence`; tắt `glow`), `egui 0.37.0`, `egui-wgpu 0.37.0`, `wgpu 30.0.2`, `rfd 0.18.0`, `image 0.25.10`, `winresource 0.1.34`.
- **Renderer GPU:** `wgpu` ưu tiên DirectX 12 trên GPU rời (`native_adapter_selector`), tự fallback sang Vulkan nếu không có DX12 (không dùng OpenGL); báo lỗi tiếng Việt qua `rfd::MessageDialog` nếu không khởi tạo được adapter. Chạy thật trên máy phát triển xác nhận `wgpu Dx12 · AMD Radeon RX 6600`.
- **Font, icon & theme:** Nhúng Inter v4.1 (OFL: Regular, Medium, SemiBold) và `lucide.ttf` (ISC, 51 icon trong `app/assets/icons/lucide.rs`); bảng màu khớp token `src/App.css`, tỷ lệ giao diện mặc định `1.12` (`Ctrl+=`/`Ctrl+-`/`Ctrl+0`), thanh cuộn/focus ring/nút/slider/công tắc tùy biến trong `app/src/ui/widgets.rs`. 3 unit test trong `app/src/theme.rs` xác minh tỷ lệ tương phản WCAG AA `>= 4,5:1`, đủ glyph tiếng Việt `ạ ả ấ ầ ẩ ẫ ậ ư ơ đ Ư Ơ Đ` trong cả 3 độ đậm Inter và đủ icon cốt lõi trong `lucide.ttf`.
- **Bố cục & trang mẫu F12:** Toolbar 52 px (hiện `CARGO_PKG_VERSION`, 3 thanh logo xanh, trạng thái `Chờ nối engine`), thanh bước 42 px (`1 Trích xuất · 2 Gán nhãn · 3 Dataset`), thanh trạng thái 28 px, 3 tab rỗng đúng kích thước cùng các thanh kéo chia cột/hàng hoạt động, và trang mẫu giao diện (bản debug, phím `F12`).
- **Đo sơ bộ khung rỗng N1** (`target\release\frameforge.exe`, 14,0 MiB, `measure_app.ps1`, 2 lượt, chưa nạp dự án):
  - Lượt 1: `window=226 ms`, Working Set **216 MB**, Private **356 MB**, CPU rảnh 5 s: **0,00 s**, 1 tiến trình `frameforge×1`.
  - Lượt 2: `window=25 ms`, Working Set **199 MB**, Private **348 MB**, CPU rảnh 5 s: **0,00 s**, 1 tiến trình `frameforge×1`.
- **Chưa kiểm chứng trực tiếp:** gõ tiếng Việt Telex bằng Unikey/EVKey và dán chuỗi có dấu trực tiếp trong cửa sổ (chờ người dùng duyệt N1 và thử gõ trong trang mẫu `F12`).

### N2 — Lớp backend in-process, hàng đợi ghi tuần tự và worker subprocess (`app/src/backend/`)

- **Thay đổi:**
  - `app/src/backend/mod.rs`: kết nối trực tiếp `frameforge-engine` dạng thư viện cho lệnh ngắn trên thread pool 3 luồng (`run_short`) và 1 luồng ghi tuần tự FIFO (`run_write`) cho mọi lệnh sửa `.ffproj`/snapshot phiên; trả sự kiện qua `crossbeam_channel` kèm `ctx.request_repaint()`.
  - `app/src/backend/worker.rs`: quản lý tiến trình `frameforge-engine.exe` riêng cho 3 lệnh dài có thể hủy (`extract_frames`, `predict_crops`, `auto_label_project`), cờ `CREATE_NO_WINDOW`, hủy bằng `cancel_file` / kill, đọc `stderr` giới hạn 256 KiB.
  - `app/src/backend/security.rs`: giữ các luật bảo mật thật (`canonical_allowed_directory` dùng `dunce::canonicalize`, kiểm tra đuôi `.onnx`/`.ffproj`, giới hạn 10.000 đường dẫn).
  - `app/build.rs`: delay-load `DirectML.dll` cho `frameforge.exe`.
  - `app/src/main.rs` & `toolbar.rs`: chạy nền `health` và `inference_capabilities` lúc khởi động, hiển thị trạng thái engine và GPU DirectML thật trên toolbar.
- **Kiểm thử:** Thêm 6 unit test mới (FIFO hàng đợi ghi, lỗi engine tiếng Việt, `health` + `inference_capabilities` in-process, giới hạn `stderr` 256 KiB, `open_directory` ngoài thư mục cho phép, kiểm tra đuôi/giới hạn đường dẫn). Tổng test `frameforge`: **9 passed**.

### N3 — Quản lý dự án, phiên khôi phục, tùy chọn người dùng và kéo thả (`app/src/state/`, `main.rs`)

- **Thay đổi:**
  - `app/src/state/project.rs`: cấu trúc kiểu hóa `ProjectState`, `ProjectImage`, `Annotation`, `NegativeCandidate`, `InferenceAttempt`, `MediaSource`; định dạng số tiếng Việt (`4.215`), rút gọn đường dẫn giữa và quy tắc tự tạo `<thư mục>\<tên thư mục>.ffproj`.
  - `app/src/state/prefs.rs`: lưu/đọc nguyên tử `<AppData>/ui-prefs.json` thay cho `localStorage` (tối đa 8 dự án gần nhất, ảnh cuối mỗi dự án, thư mục xuất mỗi dự án, kích thước splitter, trạng thái bảng AI, `ui_scale`).
  - `app/src/state/session.rs`: `SessionSnapshot` và debounce `save_session` thích ứng theo số ảnh (`900 / 2.500 / 5.000 ms`, hạn chờ tối đa `15 s`), dùng chế độ `light` khi dự án đã lưu không đổi.
  - `app/src/ui/toolbar.rs` & `steps.rs`: nút Mới/Mở/Lưu/Nhập ảnh thật, menu popup 8 dự án gần nhất, dấu chưa lưu (`•`), badge số ảnh thật trên thanh bước (`còn N` / tổng số đã review).
  - `app/src/main.rs`: phím tắt `Ctrl+N`/`Ctrl+O`/`Ctrl+S`, đối số `--project <đường dẫn>`, `relocate_images` khi mở dự án thiếu ảnh, luồng Nhập ảnh cho workspace trống tự tạo/mở `<thư mục>\<tên>.ffproj` và hỏi đánh dấu `Đã review` khi có JSON cạnh ảnh rồi nạp lại bằng `load_project`, lớp phủ kéo thả `.ffproj`/thư mục ảnh, khóa đóng cửa sổ `CancelClose` khi chưa lưu hoặc còn worker đang chạy, khôi phục phiên lúc khởi động.
- **Kiểm thử:** Thêm 3 unit test mới (`project_folder_auto_path_and_formatting`, `prefs_remember_caps_at_8_and_persists_atomically`, `session_debounce_scales_and_caps_at_15s`). Tổng test `frameforge`: **12 passed**, `engine-rs`: **17 passed**, `clippy --no-deps -D warnings` sạch, `pnpm test:ui` (28), `pnpm build`, `pnpm test:rust` đều pass.

### N4 — Tab Gán nhãn đầy đủ và cache texture GPU (`app/src/textures.rs`, `app/src/ui/label/`)

- **Thay đổi:**
  - `engine-rs/src/media.rs`: thêm hàm thư viện `decode_rgb_with_fingerprint` đọc tệp 1 lần (vừa tính SHA-256 vừa giải mã PNG bằng `zune-png` SIMD, fallback `image`), bỏ hoàn toàn base64 và nén lại PNG khi nạp ảnh tab Gán nhãn.
  - `app/src/textures.rs`: cache texture GPU LRU tối đa 3 ảnh đầy đủ, 2 luồng giải mã nền với hàng đợi ưu tiên ảnh đang xem trước prefetch ảnh trước/sau trong danh sách lọc, bộ lọc phần cứng `Linear` ở cả phóng to và thu nhỏ (tương đương `QPainter.RenderHint.SmoothPixmapTransform` của X-AnyLabeling theo yêu cầu người dùng 2026-11-30).
  - `app/src/ui/label/`:
    - `geometry.rs` & `filters.rs`: port đầy đủ thuật toán hình học box (`boxes_at`, `move_box`, `resize_box`, 8 tay nắm, bảng màu HSL theo class ID) và lọc O(n) theo chỉ số (`Tất cả`, `Chưa xong`, `Đã review`, `Có gợi ý AI chờ duyệt`, `Ảnh trống chờ xác nhận`, theo từng class, tìm tên hoặc `#N`, phím tắt `1–9` + chữ cái đầu duy nhất trừ `A/D/N/V/W/H/E`).
    - `history.rs`: stack undo/redo theo ảnh giữ tombstone `rejected` cho gợi ý AI.
    - `image_list.rs`: danh sách ảo hóa `ScrollArea::show_rows` (49 px cố định), bộ đệm O(1) chỉ tính lại khi thay revision/lọc/tìm, nút `Duyệt N ảnh`.
    - `canvas.rs`: vẽ texture GPU, zoom 25%–3200% quanh con trỏ, pan chuột phải/giữa/Space, khóa zoom, ẩn/hiện nhãn (`H`), đường gióng chữ thập khi vẽ, hộp thoại phím tắt `?`, nút Duyệt/Loại tất cả AI, `Đã review`, xóa vào Thùng rác (`Shift+Delete`).
    - `model_panel.rs` & `mod.rs`: bảng `Gợi ý AI` gập gọn (nhớ trong `ui-prefs.json`), `Nhập model .onnx`, chọn/xóa model, đổi lớp dự án theo model khi dự án chưa có nhãn, ngưỡng tin cậy 1–99% (mặc định 35%), gợi ý ảnh hiện tại (`predict_crops`) và hàng loạt (`auto_label_project`) chạy worker subprocess có thanh tiến độ/hủy, xác nhận ảnh trống (`E`), khai báo/thêm lớp (append-only sau khi có box), đầy đủ phím tắt không tranh khi đang nhập liệu.
- **Số đo thực tế N4** (Windows 11, i3-12100F, RAM 15,9 GB, RX 6600 8 GB, bản release `target\release\frameforge.exe` 43,96 MiB, chạy trên bản sao tạm `.ffproj` và `FRAMEFORGE_APP_DATA` tạm):
  - **RAM khi mở bản sao `valorant.ffproj` (4.215 ảnh, tab Gán nhãn, 3 lượt `measure_app.ps1`, đợi 10 s):** Working Set **212 MB** (app Tauri cũ: **907–934 MB**, giảm **~77%**, đạt mục tiêu `≤ 250 MB`), Private **358 MB**, `window=35–77 ms`, CPU rảnh 5 s: **0,00 s**, **1 tiến trình** `frameforge×1`.
  - **Chuyển ảnh A/D (PNG 640×640, bản sao `valorant`, 20 mẫu):** p50 **4,85 ms**, p95 **9,43 ms**, max **9,58 ms** (mục tiêu `≤ 20 ms`).
  - **Chuyển ảnh A/D (PNG 3840×2160 tổng hợp, 4 mẫu):** p50 **27,47 ms**, p95 **29,64 ms**, max **29,64 ms** (mục tiêu `≤ 120 ms`).
  - **Zoom/pan ảnh 4K có 300 box (61 khung hình wgpu sống):** CPU `ui()` p50 **1,40 ms** / p95 **1,65 ms**; khoảng thời gian khung hình GPU p50 **4,14 ms** / p95 **4,62 ms** (mục tiêu `p95 ≤ 8 ms`).
  - **Cuộn danh sách 100.000 ảnh (`make_big_project`, 61 khung hình nhảy dọc toàn danh sách):** CPU `ui()` p50 **2,47 ms** / p95 **3,58 ms** / max **4,07 ms**; khoảng thời gian khung hình GPU p50 **4,14 ms** / p95 **4,98 ms** (mục tiêu `p95 ≤ 8 ms`).
- **Kiểm thử:** Thêm 9 unit test (5 test hình học từ `geometry.test.ts` + 4 test lọc/phím tắt/100k ảnh từ `filters.test.ts`). Tổng test `frameforge`: **21 passed**, `engine-rs`: **17 passed**, `clippy --no-deps -D warnings` sạch, `pnpm test:ui` (28), `pnpm build`, `pnpm test:rust` đều pass.
- **Chưa kiểm chứng tương tác chuột trực tiếp trong cửa sổ:** thao tác kéo vẽ/resize box, nhập model `.onnx` thật và chạy Auto label/Thùng rác trong giao diện mới (chờ người dùng duyệt điểm dừng N4).

### N5 — Tab Trích xuất đầy đủ, preview video GPU và gallery thumbnail ảo hóa (`app/src/ui/extract/`)

- **Thay đổi:**
  - `engine-rs/src/media.rs`: thêm `decode_preview_frame_rgb` và `decode_thumbnail_rgb` (dùng chung `<AppData>/thumb-cache`) trả thẳng byte RGB không mã hóa JPEG/base64 cho giao diện Rust thuần.
  - `app/src/textures.rs`: thêm `PreviewTextureLoader` (1 luồng nền, tự bỏ qua các lệnh tua cũ khi kéo timeline nhanh) và `ThumbnailTextureCache` (2 luồng giải mã nền, LRU tối đa 600 texture GPU, tối đa 64 yêu cầu đồng thời).
  - `app/src/ui/extract/`:
    - `grid.rs`: port `axis_starts`, `grid_crop_rects` (khớp pixel-for-pixel `extractGrid.ts`), `shorten_middle_path`, `shorten_middle_text`, `format_time`, `format_bytes` cùng 5 bộ unit test.
    - `options.rs`: `ExtractionOptions` đầy đủ mặc định (PNG, 320×320 cắt tâm, gộp trùng 5%, lọc mờ 60, giới hạn 4K UHD) và `ExtractionProgress`.
    - `mod.rs`: danh sách nguồn media (thêm tệp/thư mục, chọn tất cả, gỡ nguồn, hỏi tách luồng nhập ảnh gán nhãn vs nguồn cắt frame), xem trước frame thật với overlay Cắt tâm cam liền nét và lưới mảnh chế độ Lưới, thanh tua timeline + phím `Space`/`←`/`→` + `Từ đây`/`Đến đây`, bảng thiết lập đầy đủ, worker `extract_frames` có tiến độ/hủy/xác nhận ghi đè và xóa nhãn cũ khi ảnh bị ghi đè, gallery ảo hóa mở trực tiếp ảnh ở tab Gán nhãn và nút mở thư mục đầu ra trong Explorer (`dunce::canonicalize`).
- **Kiểm thử:** Thêm 5 unit test mới (`axis_starts`, `grid_crop_rects`, `shorten_middle_path`, `shorten_middle_text`). Tổng test `frameforge`: **28 passed**, `engine-rs`: **17 passed**, `clippy --no-deps -D warnings` sạch, `pnpm test:ui` (28), `pnpm build`, `pnpm test:rust` đều pass.

### N6 — Tab Dataset đầy đủ (`app/src/ui/dataset.rs`)

- **Thay đổi:**
  - `app/src/ui/dataset.rs`: tự động gọi `validate_dataset` in-process khi mở tab và sau mỗi thay đổi cài đặt (debounce 250 ms, không có bước Kiểm tra riêng), nút `Tính lại`, preset chia tập (`80/10/10`, `70/20/10`, `70/15/15`, `90/10/0`, `Tùy chỉnh`), preset ảnh trống tối đa (`0/5/10/25%/Tất cả/Tùy chỉnh`), chip `Chỉ ảnh có đủ class`, mục `Nâng cao` gập gọn (Chia theo Video nguồn / Đoạn video, số giây mỗi đoạn, Seed), thanh phân bố Train/Val/Test và số box từng lớp, mục `Không xuất` bấm nhảy thẳng sang bộ lọc tương ứng của tab Gán nhãn (`PendingAi`, `EmptyPending`, `Todo`, `All`), cảnh báo gập gọn, nhớ thư mục xuất theo từng dự án trong `ui-prefs.json`, gọi `export_yolo_dataset`, nút `Mở thư mục` (`open_directory_in_explorer`) và `Sao chép đường dẫn` vào clipboard.
- **Kiểm thử:** `cargo fmt --check`, `clippy --no-deps -D warnings`, `cargo test --workspace` (28 + 17 test), `pnpm test:ui` (28), `pnpm build`, `pnpm test:rust` (9 + 17) đều pass.

### N7 (chuẩn bị chuyển giao) — `xtask`, đóng gói portable 2 tệp và kiểm chứng trước khi xóa app cũ

- **Thay đổi:**
  - `app/src/main.rs` & `app/src/backend/worker.rs`: thêm chế độ tự làm worker (`frameforge.exe --engine-worker`) cho 3 lệnh dài có hủy (`extract_frames`, `predict_crops`, `auto_label_project`), vẫn chạy trên tiến trình hệ điều hành tách biệt (`CREATE_NO_WINDOW`, `cancel_file`, giới hạn stderr 256 KiB) nhưng bỏ được tệp `frameforge-engine.exe` trùng lặp (~30,5 MB) khỏi thư mục portable.
  - `xtask/src/main.rs`: hoàn thiện `cargo xtask check` (`fmt --check` + `clippy -D warnings` + `cargo test --workspace`), `cargo xtask build` (đóng gói thư mục `target/release/FrameForge/` gồm `frameforge.exe` + `DirectML.dll`) và `cargo xtask smoke` (kiểm tra `health` JSON-lines và `inference_capabilities` DirectML trên `frameforge.exe --engine-worker`, tôn trọng `FRAMEFORGE_ALLOW_NO_GPU=1` cho CI).
  - `Cargo.toml`: đặt `opt-level = "s"` riêng cho gói `frameforge`, giữ `opt-level = 3` cho `frameforge-engine`.
  - `app/src/ui/extract/mod.rs`: đổi hai nút thêm tệp/thư mục trên thanh `Nguồn media` thành nút biểu tượng gọn để không chồng chữ `Tất cả` ở bề rộng hẹp.
- **Số đo thực tế bản portable `target\release\FrameForge\`** (Windows 11, i3-12100F, RAM 15,9 GB, RX 6600 8 GB, bản sao `valorant.ffproj` 4.215 ảnh):
  - **Kích thước thư mục portable:** **61,11 MiB** (2 tệp: `frameforge.exe` 43,44 MiB + `DirectML.dll` 17,67 MiB; mục tiêu `≤ 60 MB`, vượt 1,11 MiB do gộp `wgpu`/font/ONNX trong cùng nhị phân).
  - **RAM tab Trích xuất (3 lượt, mở `valorant_copy.ffproj`, đợi 10 s + CPU rảnh 5 s):**
    - Lượt 1: `window=107 ms`, Working Set **230,6 MB**, Private **378,3 MB**, CPU rảnh 5 s: **0,00 s**, 1 tiến trình `frameforge×1`.
    - Lượt 2: `window=39 ms`, Working Set **228,9 MB**, Private **375,9 MB**, CPU rảnh 5 s: **0,00 s**, 1 tiến trình `frameforge×1`.
    - Lượt 3: `window=41 ms`, Working Set **229,0 MB**, Private **376,1 MB**, CPU rảnh 5 s: **0,00 s**, 1 tiến trình `frameforge×1`.
    - So với app Tauri cũ trên cùng dữ liệu/tab (**907–934 MB** WS, **748–769 MB** Private, 9 tiến trình): giảm **~75%** Working Set (đạt mục tiêu `≤ 250 MB`).
  - **Đối chiếu hành vi (thư mục tạm 3 ảnh thật):** `validate_dataset` khớp từng byte, `export_yolo_dataset` (`data.yaml` sau chuẩn hóa đường dẫn gốc, 3 tệp nhãn `.txt` và 3 sidecar `.json`) khớp 100% giữa `frameforge.exe --engine-worker` và `frameforge-engine.exe`.
  - **Smoke-check portable (`cargo xtask smoke`):** `health=ok`, DirectML GPU xác nhận trên AMD Radeon RX 6600.
- **Trạng thái cổng dừng N7:** Đã được người dùng duyệt toàn bộ.

### N7–N8 — Xóa app Tauri/React/Node cũ, nâng phiên bản `3.0.0` và hoàn tất chuyển đổi Rust thuần

- **Thay đổi:**
  - Xóa toàn bộ mã và cấu hình app cũ: `src/`, `src-tauri/`, `scripts/`, `public/`, `engine/`, `dist/`, `node_modules/`, `index.html`, `package.json`, `pnpm-lock.yaml`, `tsconfig*.json`, `vite.config.ts`.
  - Chuyển biểu tượng ứng dụng `icon.ico` và `icon.png` sang `app/assets/icons/`; cập nhật `app/build.rs` và `app/src/backend/worker.rs` không còn tham chiếu `src-tauri/` hay `engine/dist/`.
  - Cập nhật `Cargo.toml` (bỏ `exclude = ["src-tauri"]`), `.gitignore` (bỏ dòng Node/dist/Tauri), `.github/workflows/ci.yml` (Rust thuần: `cargo xtask check`, `cargo xtask build`, `FRAMEFORGE_ALLOW_NO_GPU=1 cargo xtask smoke`).
  - Nâng phiên bản `app/Cargo.toml` và `engine-rs/Cargo.toml` từ `2.0.0` lên `3.0.0`; cập nhật `AGENTS.md`, `DESIGN.md`, `PRODUCT.md`, `README.md`, `DEVELOPMENT.md` và `CHANGELOG.md`.
- **Kiểm chứng cuối trên repo Rust thuần (`3.0.0`):** `cargo xtask check`, `cargo xtask build`, `cargo xtask smoke` (xác nhận `version=3.0.0`, `health=ok`, DirectML GPU RX 6600).

### 2026-11-30 — Một object một box mỗi lớp, gợi ý AI ghi đè

- **Dữ liệu chọn ngưỡng** (4.190 JSON valorant, 8.035 box, chỉ đọc): 4 cặp cùng lớp đè nhau, trong đó 2 cặp `head` là một người (IoU 0,50 / 0,06, chứa nhau 0,70 / 0,57) và 2 cặp `body` là hai người (chứa nhau 0,12 / 0,04). 3 `body` chứa hai `head`, cả 3 là một người (vai, búi tóc, và cặp đè nhau ở trên). Tâm `head` luôn ở ≤ 39% chiều cao `body`. Khác lớp: IoU lớn nhất 0,52.
- **Kiểm chứng trên bản sao:** duyệt tất cả 4.215 ảnh loại đúng 4 box (8.035 → 8.031), sau đó 0 cặp trùng. Chạy lại model `VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx`: 8.031 box ở 35%, 8.435 box ở 10%, đều 0 cặp trùng. Ảnh có box tay và gợi ý cũ, sau khi gợi ý lại chỉ còn 2 box model trả về.
- **Bấm thật:** vẽ hai `head` đè nhau còn một; vẽ lên `head` AI thì `head` AI bị loại; “Gợi ý ảnh này” hỏi ghi đè 2 box đã vẽ rồi thay toàn bộ.
- **Giới hạn:** hai người cùng lớp che nhau quá nửa được coi là một object. Luật hai `head` trong một `body` chỉ xét khi lớp tên đúng `head` và `body`, và không xóa `head` người dùng tự vẽ.
- **Test:** app 37, engine 22.

### 2026-11-30 — Audit latency và sửa lỗi bản 3.0.0

- **Tác vụ nền luôn thất bại:** worker của `frameforge.exe` gửi `{"type":"progress"}` còn app chờ `event`, nên dòng tiến độ đầu bị đọc thành kết quả. Tái hiện bằng chính `worker.rs` + vòng lặp worker cũ: `Err("Tác vụ engine thất bại.")`. Nay hai phía dùng chung `serve_json_lines` và có test.
- **Nhập ảnh:** app đọc `imported_images` trong phản hồi `dry_run` (chỉ có `new_images`). Nay dùng `ImportDryRun` với trường bắt buộc.
- **Mất box:** phản hồi lưu cũ ghi đè nhãn mới (tìm thấy khi đọc mã, chưa tái hiện lỗi cũ); thêm kiểm tra lượt lưu mới hơn và `merge_local_labels` khi nạp lại.
- **Lỗi nhỏ cùng loại:** `reviewed_image_count`, thông báo dừng trích xuất, cờ hủy còn sót từ lần chạy trước, danh sách ảnh giữ vị trí cuộn của dự án khác.
- **Số đo trước → sau** (bản sao `valorant` có nhãn, 4.215 ảnh, 8.035 box; i3-12100F, RX 6600, bản release):

| Thao tác | Trước | Sau |
|---|---:|---:|
| Mở ảnh xa 640 px (p50) | 14,4 ms | 7,0 ms |
| Ảnh 4K: việc trên luồng giao diện khi ảnh về (chưa gồm tải lên GPU) | 11,7 ms | 0,02 ms |
| Chuyển ảnh kế tiếp p95 (3 lượt) | 9,7–10,2 ms | 4,3–8,2 ms |
| Gợi ý một ảnh, từ lần thứ hai | khoảng 360 ms | 27–34 ms |
| Lưu nhãn một ảnh (p50) | 24,5 ms | 12,4 ms |
| Duyệt 500 ảnh | 812 ms | 381 ms |
| Lưu cả dự án | 1.038 ms | 295–342 ms |
| Nhập 4.215 ảnh kèm JSON | 1.585 ms | 906 ms |
| 100.000 ảnh: phần chỉ mục mỗi lần lưu nhãn | 23–27 ms × 2 | 0,5 ms (lọc Tất cả) / 1,5 ms (lọc Chưa xong) |

- Không đổi: khởi động tới khi ảnh hiện khoảng 0,65 s; kiểm tra dataset lần đầu 1,4 s; giải mã ảnh 4K nội dung thật khoảng 116 ms ở luồng nền (số 27 ms ở mục N4 đo bằng ảnh tổng hợp dễ nén). Đã so `zune-png`, `png`, `image`: 4,6–5,2 ms/ảnh 640, nên giữ nguyên. Độ trễ chuột với `LOW_LATENCY` chưa đo.
- 8 ảnh gợi ý bằng model giữ sẵn cho kết quả giống hệt khi nạp lại model (`VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx`).
- **Kiểm chứng:** `cargo xtask check` (app 35 test, engine 17), `build`, `smoke` pass. Bấm thật trên bản release với dữ liệu tạm: nhập 40 ảnh, gợi ý một ảnh, auto label 39 ảnh (30 có box), vẽ 4 box liên tiếp, trích video 150–153 s (1 ảnh vào dự án), lưu; đọc lại `.ffproj` và JSON khớp. Chưa bấm thử: nút dừng trích xuất/auto label, xóa ảnh, xuất dataset.

## Nhật ký cải thiện hiệu năng (2026-11-29)

### 2026-11-30 — Gỡ tab Lọc ảnh

- User đánh giá tab không hữu ích nên gỡ: `src/ImageCleanup.tsx`/`.css`, tab `clean` trong `App.tsx`/`WorkspaceTab`, `removeImagesFromState`, lệnh `find_similar_images` (`engine-rs/src/cleanup.rs`, `SUPPORTED_COMMANDS`, `READS_SIDECARS`, health capabilities, Tauri allowlist + danh sách lệnh hủy được, test tích hợp, bench). Allowlist test giờ khẳng định lệnh này bị từ chối. Bước đánh số lại 1 Trích xuất → 2 Gán nhãn → 3 Dataset. `similarity.rs` giữ nguyên vì trích xuất vẫn dùng. Phiên khôi phục luôn mở tab Trích xuất nên snapshot cũ có `active_tab: "clean"` không gây lỗi.

### 2026-11-30 — Nhập thư mục ảnh vào dự án trống

- **Ảnh không hiện:** tab Gán nhãn trả màn trống khi chưa có ảnh nên `stageRef` chưa mount; effect `ResizeObserver` có deps `[]` không gắn lại, khung vẽ giữ 0×0 sau khi nhập ảnh (dự án đã có ảnh lúc mở app thì không bị). Effect nay phụ thuộc `stageMounted = Boolean(image)`.
- **Không tạo dự án:** workspace trống bấm Nhập ảnh trước đây mở hộp thoại Lưu dự án trước. Nay chọn thư mục trước, `projectForImageFolder` tạo `<thư mục>\<tên>.ffproj` (`create_project` báo đã tồn tại thì `openProjectPath`). Kéo thả tệp vào workspace trống vẫn hỏi lưu dự án.
- **Kiểm tra trên bản portable** (click thật): dự án rỗng → Nhập thư mục 40 ảnh → ảnh hiện; khai báo lớp, vẽ box (JSON cạnh ảnh đúng), xuất dataset 1 ảnh (`data.yaml`, nhãn YOLO khớp tọa độ); khởi động không có dự án → Nhập ảnh → tự tạo `ffuitest_moi.ffproj`, 20/20 ảnh, ảnh hiện. Auto label chưa chạy lại trong UI lượt này (registry chưa có model); engine trích từ cùng mã nguồn. Dọn repo: xóa `runs/` rỗng (di sản Python), `docs/design/extract-screen.md` (brief cũ, `DESIGN.md` thay thế), `cargo clean` hai crate (~15,5 GB) rồi build lại từ đầu.

### 2026-11-30 — Sửa lỗi sau audit T0–T11

- **Ảnh xám:** `rgb_to_gray` của T2 dùng hệ số 77/150/29 >> 8 (lệch ±1 mức xám so với OpenCV) cho cả độ nét khi trích xuất lẫn tab Lọc ảnh. Thay bằng `gray_pixel` đúng hệ số `cv2.COLOR_RGB2GRAY` (4899/9617/1868 >> 14) ở mọi chỗ đổi xám; thêm test `gray_pixel_matches_opencv_rgb2gray`. Trên 4.215 ảnh `valorant`: groups=179, blurry=2 (không đổi).
- **Kéo vẽ box:** cập nhật chuột chờ `requestAnimationFrame` có thể khôi phục thao tác kéo sau Esc/`V`/`W`/phím class. `setCurrentGesture` giờ hủy cập nhật đang chờ.
- **Snapshot phiên:** debounce 2,5–5 s đặt lại sau mỗi thay đổi nên có thể bị hoãn mãi; thêm hạn chờ tối đa 15 s (`sessionSaveDelayMs`).
- **DirectML.dll delay-load:** thiếu DLL làm engine chết ở lần gọi DirectML đầu tiên. Engine thử `LoadLibraryW` một lần; không nạp được thì `inference_capabilities` báo `gpu_error` và auto label báo lỗi tiếng Việt. Thử exe không có DLL cạnh bên: Windows nạp `DirectML.dll` hệ thống nên vẫn báo `directml`.
- **Cache thumbnail:** lần trúng cache cập nhật mtime để việc dọn là LRU thật (trước là xóa file tạo sớm nhất).
- **Test T7:** bỏ assert thời gian (debug build trên CI dao động), vẫn in số đo.
- **Kiểm chứng:** `cargo test` engine 17 test, `pnpm test:ui` 28, `pnpm test:rust`, `pnpm build`, `cargo fmt --check` đều pass. Bench trên bản sao `valorant`: `predict_crops` ×200 1.167 ms, `results_sha256=a89777897740` (giống trước), thumbnail ×64 lần 2 4,6 ms, `find_similar_images` 5,1 s. Chưa click-through UI bản portable.

### T0 — Công cụ đo hiệu năng bằng Rust (`engine-rs/examples/bench.rs`)

- **Thay đổi:** Thêm `engine-rs/examples/bench.rs` chạy `frameforge-engine.exe` bản release trên một tiến trình JSON-lines giống `EnginePool` của Tauri; tự chép `.ffproj` vào thư mục tạm và đặt `FRAMEFORGE_APP_DATA` tạm để không ghi vào thư mục ảnh người dùng.
- **Số đo gốc** (i3-12100F, RAM 15,9 GB, RX 6600, Windows 11; dự án 4.215 ảnh PNG 640×640, model YOLO26n `best_320.onnx`):
  - Khởi động tiến trình + `health`: 15,0 ms (riêng `health` 0,1 ms)
  - `load_project` (4.215 ảnh): 81,6 ms (2,84 MB JSON)
  - `preview_frame` `lossless: true`: 11,5 ms (614,0 KB)
  - `image_thumbnails` ×64: 136,9 ms (lần 1) / 131,7 ms (lần 2)
  - `save_session` (light): 43,1 ms
  - `validate_dataset`: 702,9 ms (lần 1) / 523,9 ms (lần 2)
  - `find_similar_images` (4.215 ảnh): 6.633,7 ms (86 events, event đầu tiên tại 6.624 ms; groups=229, blurry=2)
  - `import_yolo_checkpoint`: 422,7 ms
  - `predict_crops` ×20: 519,4 ms (26,0 ms/ảnh, DirectML)
  - `predict_crops` ×200: 2.931,0 ms (14,7 ms/ảnh, `results_sha256=a89777897740`)
  - `review_images` (10.000 đường dẫn giả trên dự án tạm): 24,2 ms

### T1 — Cache digest, kích thước và dHash cho `validate_dataset`

- **Thay đổi:** Thêm bảng `image_digest_cache(path, size, mtime_ns, sha256, width, height, dhash)` trong `.ffproj` (`project_schema.rs`, `dataset.rs`, dọn/cập nhật trong `deletion.rs` và `relocate.rs`). `validate_dataset` duyệt từng thư mục cha một lần (`fs::read_dir`) và bỏ qua đọc/băm/giải mã ảnh khi `(size, mtime_ns)` không đổi; negative sampling tái sử dụng `dhash` đã cache. `export_yolo_dataset` vẫn kiểm SHA-256 sau khi chép file như cũ.
- **Số đo trước → sau** (i3-12100F, 4.215 ảnh PNG 640×640, tổng 2,8 GB):
  - `validate_dataset` (lần 2): **523,9 ms** (gốc audit 745 ms) → **73,0 ms** (nhanh hơn **7,2×**; lần 1 ghi cache: 1.124,8 ms).
- **Kết quả nghiệp vụ:** Giống hệt; thêm test `validate_dataset_cache_refreshes_when_image_changes` xác nhận sửa ảnh trên đĩa làm mới cache.

### T2 — Tối ưu `find_similar_images` và cập nhật tiến độ theo lô

- **Thay đổi:**
  - `engine-rs/src/similarity.rs`: đổi thu nhỏ chữ ký 32×32 từ `FilterType::Triangle` sang trung bình khối theo diện tích (`INTER_AREA`, khớp bản Python cũ), tối ưu `gray_sharpness` tách vùng giữa không rẽ nhánh và cộng dồn `i64`, `rgb_to_gray` dùng phép tính nguyên cố định. Thêm unit test `sharpness_and_signature_are_deterministic_on_synthetic_image`.
  - `engine-rs/src/media.rs`: giải mã PNG 8-bit nhanh bằng `zune-png` (SIMD) và đọc ảnh xám trực tiếp không cấp phát bộ đệm RGB trung gian khi nguồn là Luma8/RGBA8.
  - `engine-rs/src/cleanup.rs`: chia ảnh thành lô 128 ảnh, đo song song từng lô và gửi sự kiện tiến độ ngay sau mỗi lô (~3%/lô).
- **Số đo trước → sau** (i3-12100F, 4.215 ảnh PNG 640×640, tổng 2,8 GB):
  - `find_similar_images`: **6.633,7 ms** (audit gốc 8.311 ms) → **5.402,7 ms** (giới hạn phần cứng là giải nén 2,8 GB PNG ~520 MB/s trên 4 nhân i3-12100F, chưa đạt `< 3 s` khi không cache).
  - Sự kiện tiến độ đầu tiên: **6.624 ms** (cuối cùng) → **15 ms** (35 sự kiện đều đặn mỗi ~3%).
- **Thay đổi nghiệp vụ có chủ đích:** chữ ký đổi từ `Triangle` về trung bình khối `INTER_AREA` khớp với ngưỡng 5% đã hiệu chỉnh ở bản Python; trên 4.215 ảnh mẫu, số nhóm gom đổi từ 229 (bản `26b3c91`) sang 179 (số ảnh mờ giữ nguyên 2).

### T3 — Loại bỏ phép O(n) trên mỗi lần di chuột trong `ManualLabeling.tsx`

- **Thay đổi:** Bọc `useMemo` cho `projectHasLabels`, `inferenceQueue` và `visiblePosition`; thay `images.find` và `visibleImages.findIndex` bằng tra cứu O(1) qua `imagePosition`/`visiblePosition`; gom các cập nhật `onPointerMove` (kéo vẽ/di chuyển/resize/pan) bằng `requestAnimationFrame` trong `src/ManualLabeling.tsx`. Thêm test đo hiệu năng `src/labeling/perf.test.ts`.
- **Số đo trước → sau** (Vitest + `performance.now()` trên dự án tổng hợp 100.000 ảnh):
  - Phép tính trong thân render mỗi lần di chuột: **11,57 ms** (O(n) trên 100.000 ảnh) → **0,0007 ms** (O(1) qua `Map`, mục tiêu < 2 ms).
- **Kết quả nghiệp vụ:** Giữ nguyên hoàn toàn phím tắt, undo/redo và autosave.

### T4 — Tiền xử lý song song trong inference ONNX (`onnx_detector.rs`)

- **Thay đổi:** Tách bước giải mã ảnh, `letterbox_rgb` và dựng tensor đầu vào CHW sang `prepare_rgb_input` chạy song song bằng `rayon::par_iter` cho từng lô trong `OnnxDetector::predict_paths` (áp dụng cho cả `predict_crops` và `auto_label_project`), sau đó chạy `session.run` tuần tự trên GPU DirectML theo đúng thứ tự gốc.
- **Số đo trước → sau** (i3-12100F + RX 6600 DirectML, model YOLO26n `best_320.onnx`, ảnh 640×640 PNG):
  - `predict_crops` ×20: **519,4 ms** (gốc audit 588 ms) → **388,4 ms** (19,4 ms/ảnh).
  - `predict_crops` ×200: **2.931,0 ms** (gốc audit 3.149 ms, 15,7 ms/ảnh) → **1.277,2 ms** (**6,4 ms/ảnh**, nhanh hơn **2,47×**, vượt mục tiêu < 2,0 s).
- **Kết quả nghiệp vụ:** Giống hệt từng bit — `results_sha256=a89777897740` khớp hoàn toàn với bản gốc T0 trên cùng 200 ảnh.

### T6 — Delay-load `DirectML.dll` để tối ưu khởi động engine (`engine-rs/build.rs`)

- **Thay đổi:** Thêm `engine-rs/build.rs` cấu hình MSVC `/DELAYLOAD:DirectML.dll` (`delayimp.lib`) để tiến trình engine không nạp `DirectML.dll` (18,5 MiB) lúc khởi động khi chạy các lệnh không cần inference (`health`, `load_project`, `extract_frames`, `find_similar_images`). Khởi tạo `ort` (`OnceLock` trong `onnx_detector.rs`) và Media Foundation (`OnceLock` trong `video.rs`) vốn đã lazy; `main.rs` không khởi tạo gì lúc start.
- **Số đo trước → sau** (i3-12100F, Windows 11):
  - Khởi động tiến trình + `health` (3 lần liên tiếp): **13,7 / 11,4 / 10,5 ms** → **9,1 / 8,6 / 8,8 ms** (lần đầu ngay sau khi biên dịch exe mới Windows Defender quét mất 311,5 ms thay vì 371–409 ms).
  - Inference DirectML sau delay-load vẫn chạy bình thường: `predict_crops` ×200 đạt 1.183,6 ms (5,9 ms/ảnh, `results_sha256=a89777897740`).

### T5 — `preview_frame` không giải mã/nén lại PNG/JPEG (`engine-rs/src/media.rs`)

- **Thay đổi:** Với ảnh tĩnh, `preview_frame` đọc tệp một lần duy nhất vào `raw_bytes`, tính `image_fingerprint` (SHA-256), đọc kích thước từ header (`into_dimensions`), và mã hóa thẳng base64 từ `raw_bytes` khi `lossless=true` + PNG hoặc `lossless=false` + JPEG `max(W, H) <= max_edge` thay vì đọc tệp 3 lần rồi giải mã/nén lại PNG. Thêm test `preview_frame_lossless_png_returns_exact_source_bytes`.
- **Số đo trước → sau** (i3-12100F, ảnh PNG 640×640 thật trong dự án `valorant`):
  - `preview_frame` `lossless: true`: **11,5 ms** (gốc audit 19 ms) → **2,8–3,2 ms** (nhanh hơn **~4×**, đạt mục tiêu < 5 ms).
- **Kết quả nghiệp vụ:** Trả chính xác byte PNG gốc (sắc nét 100%, cùng `image_fingerprint` và kích thước).

### T7 — Tối ưu kiểm tra mảng đường dẫn lớn trong `src-tauri/src/lib.rs`

- **Thay đổi:** Trong `require_existing_paths` (áp dụng cho `import_images` tối đa 10.000 tệp, `predict_crops`, `inspect_sources`, `extract_frames`), với lô > 16 đường dẫn, canonicalize và gọi `fs::read_dir` đúng 1 lần cho mỗi thư mục cha duy nhất thay vì gọi `canonicalize()` + `is_dir()` + `is_file()` cho từng tệp. Giữ nguyên đầy đủ kiểm tra đường dẫn tuyệt đối, phần mở rộng, tồn tại thực tế và fallback sang `validate_media_path` cho symlink hoặc đường dẫn chứa `..`. Thêm test `large_path_array_validation_is_fast_and_strict`.
- **Số đo trước → sau** (test Rust debug trên Windows 11):
  - `import_images` (2.000 tệp thật trong một thư mục): **99,55 ms** → **6,72 ms** (nhanh hơn **14,8×**).
  - `review_images` (100.000 đường dẫn): **15,69 ms** (đã đạt mục tiêu < 1 s).
- **Kết quả nghiệp vụ:** Từ chối đúng đường dẫn tương đối, đuôi không hợp lệ và tệp không tồn tại; 9/9 test Rust của `src-tauri` đều pass.

### T8 — Cache thumbnail trên đĩa trong App Data (`engine-rs/src/media.rs`)

- **Thay đổi:** Lưu cache JPEG 180 px của `image_thumbnails` tại `<AppData>/thumb-cache/<2-hex>/<sha256>.jpg` theo khóa `v1|<norm_case(path)>|<size>|<mtime_ns>`, ghi nguyên tử qua tệp tạm + `rename`, tự cắt dọn theo LRU (xóa tệp cũ nhất về 80% hạn mức) khi vượt giới hạn mặc định 256 MiB (`FRAMEFORGE_THUMB_CACHE_MAX_BYTES`). Thêm unit test `thumb_cache_hits_invalidates_and_prunes`.
- **Số đo trước → sau** (i3-12100F, 64 ảnh PNG 640×640 thật trong dự án `valorant`):
  - `image_thumbnails` ×64 (lần 1, ghi cache): **136,9 ms** → **112,0 ms** (466,7 KB).
  - `image_thumbnails` ×64 (lần 2, trúng cache): **131,7 ms** → **2,2 ms** (nhanh hơn **60×**, vượt mục tiêu < 20 ms).
- **Kết quả nghiệp vụ:** Trả cùng payload JPEG 466,7 KB; tự làm mới khi ảnh gốc đổi kích thước/mtime và không bao giờ ghi vào thư mục ảnh người dùng.

### T11 — Bộ test Rust cho các luật nghiệp vụ cốt lõi (`engine-rs/tests/business_rules.rs`)

- **Thay đổi:** Thêm `engine-rs/tests/business_rules.rs` (6 test tích hợp) kiểm chứng các bất biến trong `AGENTS.md`: chia tập dataset theo nguồn và khóa ảnh trùng byte cùng split; negative sampling có seed và loại ảnh trùng; loại gợi ý AI chờ duyệt và candidate âm tính chưa xác nhận khỏi dataset; đồng bộ JSON sidecar LabelMe (file sửa bên ngoài thắng và bảo toàn shape lạ); quy tắc đổi/nối lớp `set_project_classes`; từ chối checkpoint ONNX chưa tin cậy/không hợp lệ và `inference_capabilities` không bao giờ báo fallback CPU.
- **Kết quả kiểm thử:** Tổng số test của `engine-rs` tăng từ 5 (trước loạt tối ưu) lên **15 test** (5 unit + 4 tích hợp + 6 nghiệp vụ), chạy hết trong ~1,5 s.

### T9 — Nén payload không mất dữ liệu `compact-v1` cho `load_project` (`project_store.rs`, `src/projectHydrate.ts`)

- **Thay đổi:**
  - `engine-rs/src/project_store.rs` (`load_project_wire`) và `engine-rs/src/lib.rs`, `src-tauri/src/lib.rs`: thêm tùy chọn `compact: true` cho `load_project` (mặc định `false` để tương thích ngược với caller nội bộ). Định dạng `compact-v1` gom bảng chuỗi lặp (`path_prefixes`, `source_ids`, `source_paths`), bỏ các trường null/mặc định (`status="ready"`, mảng rỗng, `source_path == path`), và nén nguồn ảnh khớp `images[i]` thành cặp `[image_index, size_bytes]`.
  - `src/projectHydrate.ts` + `src/projectHydrate.test.ts`: hàm `hydrateLoadedProject` khôi phục 100% `ProjectState` nguyên vẹn tại 3 điểm gọi `load_project` trong `src/hooks/useProject.ts`. Thêm test tích hợp `load_project_compact_wire_reconstructs_losslessly`.
- **Số đo trước → sau** (i3-12100F, `valorant.ffproj`, 4.215 ảnh PNG 640×640):
  - Dung lượng JSON: **2,84 MB (2.910,9 KB)** → **392,9 KB** (**giảm 86,5%**, nhỏ hơn **7,4×**).
  - Latency (`bench.exe`): **81,6 ms** (mốc T0; bản full sau build mới 71,4 ms) → **35,5 ms**.
  - Trung vị 10 lượt liên tiếp (engine + IPC + JS):
    - Full: engine+IPC **67,2 ms** + `JSON.parse` **3,2 ms** = **70,4 ms**.
    - Compact: engine+IPC **32,3 ms** + `JSON.parse + hydrate` **2,5 ms** = **34,8 ms** (**giảm 50,6%**, nhanh hơn **2,02×**; ngoài ra trong Tauri thật còn tránh parse/re-serialize 2,5 MB dư thừa qua cầu IPC).
- **Kết quả nghiệp vụ:** Kiểm tra đối chiếu từng trường xác nhận **4.215/4.215 ảnh và 4.215/4.215 nguồn khớp 100%** sau khi giải nén.

### T10 — Giãn debounce snapshot phiên cho dự án lớn chưa lưu (`src/hooks/useSession.ts`)

- **Thay đổi:** Đo `JSON.stringify` trên 10.000 ảnh chưa lưu mất 9,6 ms (4,71 MB JSON mỗi lượt gửi IPC). Thêm `sessionSaveDebounceMs(imageCount, light)` trong `src/hooks/useSession.ts`: giữ 900 ms cho snapshot `light` hoặc `< 2.000` ảnh, tăng lên 2.500 ms (2.000–9.999 ảnh chưa lưu) và 5.000 ms (≥ 10.000 ảnh chưa lưu) để tránh đóng gói/ghi hàng chục MB mỗi 900 ms khi dự án lớn đang `dirty`. Thêm unit test `src/hooks/useSession.test.ts`.

## Công cụ và cài đặt

- Node.js, pnpm, Rust stable và toolchain MSVC của Windows. Không cần Python.
- Từ root: `pnpm install --frozen-lockfile`, rồi `pnpm build:engine` để build engine Rust (`engine-rs`).

## Lệnh thường dùng

```sh
pnpm tauri dev
pnpm test:ui
pnpm test:engine
pnpm build
cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check
pnpm check:rust
pnpm test:rust
pnpm build:portable
```

`pnpm test:engine` chạy `cargo test` của `engine-rs`. `pnpm check:rust` và `pnpm test:rust` chạy qua `scripts/rust-check.mjs` (tạo thư mục rỗng `engine/dist` để Tauri check/test được), rồi check/test cả `engine-rs`.

App chỉ chạy dạng cửa sổ desktop, không có web server phát triển: `pnpm tauri dev` build frontend vào `dist` (`pnpm build`) rồi nạp qua Tauri custom protocol; khi dev, `lib.rs` chạy `engine-rs/target/{release,debug}/frameforge-engine.exe`.

## Engine và IPC

Tauri chạy trực tiếp `frameforge-engine.exe` (engine Rust), gửi một request JSON trên mỗi dòng UTF-8 qua stdin và đọc response/progress từ stdout. Chẩn đoán ghi ra stderr. Tác vụ dài phát `engine-progress` và hủy được qua `cancel_engine_request`. Rust (`src-tauri/src/lib.rs`) kiểm tra command, phần mở rộng, kích thước và đường dẫn trước khi gọi engine.

Ví dụ:

```json
{"id":"health-1","command":"health","arguments":{}}
```

Response cuối có `id`, `ok` và `data` hoặc `error`; progress là các response JSON-lines riêng có `event`. Không ghi log vào stdout của engine.

## Dữ liệu và giới hạn

- Frame gốc không bị sửa. Ảnh đầu ra được ghi atomically qua tệp tạm; collisions có lựa chọn bỏ qua, đổi tên hoặc ghi đè.
- Video chỉ được nhận khi chiều rộng ≤3840 và chiều cao ≤2160. Import, preview và extraction đều kiểm tra frame giải mã; video vượt một trong hai giới hạn bị từ chối và không tự scale. Video nhỏ hơn giữ nguyên độ phân giải.
- Hạn mức frame áp dụng tổng trên các nguồn đã chọn. Danh sách file/thumbnail trả về cho gallery hiện giới hạn 500 ảnh mỗi request để tránh giữ lượng dữ liệu không giới hạn trong frontend.
- Gộp trùng khi trích: mỗi ô crop giữ một nhóm (chữ ký thumbnail 32×32 của crop đầu nhóm, crop nét nhất và metadata); crop mới khác dưới `similarity_threshold`% thì vào nhóm, ngược lại nhóm cũ được ghi. Nhóm của video được ghi khi hết video; ảnh tĩnh liên tiếp có thể chung nhóm. dHash/`_RecentHashes` chỉ còn phục vụ negative sampling trong dataset.
- Center crop dùng `floor((frame - crop) / 2)` và half-open slicing; crop vượt frame trả lỗi rõ ràng. Full-frame letterbox giữ tỷ lệ khi resize; grid giữ kích thước pixel và thêm viền khi cần. PNG mặc định cho trích xuất mới.
- Blur/Laplacian đo trên pixel gốc của crop với bộ đệm Laplacian 16 bit. dHash đo source crop trước output resize/padding. `candidate_crops`, `blurry_crops` và `duplicate_crops` là số liệu crop-level; `candidate_frames` giữ nghĩa frame-level.
- Mỗi ảnh lưu source identity (SHA-256 từ path/size/mtime), frame/timestamp, crop rectangle, sharpness score và extraction settings. Đây là identity fingerprint, không phải content hash.
- SQLite schema v4 thêm provenance model/checkpoint cho annotation AI và bảng candidate âm tính có fingerprint; schema v1/v2/v3 được đọc và migrate khi người dùng ghi. Metadata crop cũ vẫn được giữ.
- Annotation lưu tọa độ pixel ảnh gốc trong SQLite; fingerprint ngăn ghi nhãn lên file ảnh đã bị thay đổi kể từ lúc preview. Undo/redo, xóa và review đi qua cùng hàng đợi ghi dự án để giữ thứ tự autosave.
- Dự án mới bắt đầu với danh sách lớp trống. Dự án cũ giữ lớp và ID đã lưu. Tab Gán nhãn hỗ trợ inference trên ảnh hiện tại hoặc project; thao tác cần project đã lưu.
- Registry model nằm ở `<App Data>/training/registry.sqlite3` (giữ tên thư mục cũ để model đã nhập vẫn dùng được); checkpoint nhập được sao chép vào `<App Data>/training/imported/<id>/weights/best.pt`. Importer đọc `imgsz` từ checkpoint, rồi `args.yaml` cạnh checkpoint, sau cùng mới dùng 640 và ghi nguồn.
- `predict_crops` chỉ dùng checkpoint YOLO đã đăng ký, còn khớp SHA-256 và có class schema khớp với model. Nó trả box `xyxy` theo pixel trên ảnh gốc; NMS do Ultralytics thực hiện và confidence cuối được lọc theo `score >= threshold` (mặc định 35%). Box cách biên crop không quá 1 px bị bỏ qua vì có thể là object bị cắt hoặc lớn hơn khung.
- `save_ai_suggestions` xác minh lại checkpoint, class schema project và fingerprint ảnh; box được lưu `needs_review` với model ID/checkpoint SHA-256/confidence. Batch project nạp model một lần, predict theo batch 16 và lưu từng chunk 64 ảnh trong transaction; fingerprint được recheck trước commit, ảnh đổi bị bỏ qua, hủy giữ phần đã lưu. Kết quả chỉ gồm box bị bỏ qua sát biên không tạo candidate âm tính; ảnh thực sự không có detection tạo candidate chờ người review.
- Extraction trả `images` (metadata mọi ảnh đã ghi, không thumbnail) cùng `files` (tối đa `MAX_GALLERY_FILES` = 500 thumbnail). Ảnh có `overwritten=true` bị reset nhãn trong frontend.
- `ai_inference_attempts(image_path, checkpoint_sha256)` lưu lượt inference chỉ có box chạm biên; không có foreign key nên `save_project` không xóa, fingerprint khác thì ảnh lại đủ điều kiện. `set_project_classes` chỉ cho nối thêm lớp khi đã có annotation/candidate. Khi thay toàn bộ danh sách, lệnh xóa lượt inference và đưa ảnh reviewed về ready.
- Dataset export không còn lineage/parent manifest, replay hay đóng băng val/test; mỗi lần xuất chia lại toàn bộ ảnh đủ điều kiện theo seed.
- Dataset validator đọc lại ảnh thật, kiểm tra kích thước so với project, class ID và box hữu hạn/còn trong biên. Chỉ box thủ công, AI `reviewed` và negative candidate được người dùng xác nhận mới được export; pending/rejected bị loại, ảnh pending không trở thành negative dù có trạng thái reviewed. Manifest ghi provenance candidate.
- Split theo source gom toàn bộ frame/crop cùng video; split theo segment dùng timestamp hoặc frame/FPS. Ảnh có SHA-256 trùng nội dung luôn được gộp cùng nhóm split. Khi số nhóm độc lập ít hơn số split được bật, báo cảnh báo và chỉ gán các nhóm có sẵn.
- YOLO export tạo thư mục phiên bản mới nguyên tử dưới thư mục người dùng đã chọn, sao chép ảnh gốc và xác minh SHA-256 sau khi sao chép; nhãn dùng `class x_center y_center width height` chuẩn hóa 8 chữ số thập phân. `manifest.json` lưu mapping class, split, fingerprint, hình học crop và provenance nguồn. Export không sửa project/ảnh nguồn.
- App portable bundle Python runtime cùng OpenCV và onnxruntime-directml qua PyInstaller; PyTorch, Ultralytics, psutil và lap không còn là dependency.

## Nhật ký cũ

Các mục dưới đây được ghi khi app còn chạy trên macOS; macOS đã gỡ khỏi phạm vi (user request 2026-11-29), các mục chỉ còn giá trị lịch sử.

### 2026-10-14 — Dataset validation và YOLO export

- **Thay đổi:** Thêm tab Dataset để xác thực ảnh, nhãn, class, reviewed negative; chia train/val/test theo video hoặc đoạn thời gian; khóa ảnh trùng byte trong cùng split; xuất ảnh không resize, label YOLO, `data.yaml` và manifest vào thư mục phiên bản mới. Đưa `dataset.py` vào danh sách resource đóng gói của Tauri.
- **Tài liệu:** Cập nhật README, AGENTS.md, agent.md, DEVELOPMENT.md, PRODUCT.md, DESIGN.md và CHANGELOG.md.
- **Kiểm tra:** `pnpm test:engine` — 28 passed; `pnpm build` — thành công; `cargo fmt --check`, `cargo check` và `git diff --check` — thành công; `pnpm tauri build --bundles app` — app bundle macOS 4.17 MiB thành công. Đã chạy JSON-lines validate/export từ engine trong app bundle: 3 ảnh đủ điều kiện, 1 ảnh trống chưa review bị loại, split train 2 / val 1, xuất đủ ảnh, `data.yaml` và manifest. Giao diện FrameForge đang mở hiển thị frame video 1920×1080 cùng overlay crop vuông 320×320 ở tâm.
- **Git:** Milestone đã commit local trên nhánh `feature/manual-labeling`; push GitHub còn chờ xác thực như trạng thái đã ghi trước đó.
- **Giới hạn:** Dataset UI click-through chưa chạy trên bundle mới; kiểm chứng UI trong lượt này là build frontend, còn kiểm tra thực tế backend dùng module đã đóng gói. UI export cần dự án `.ffproj` đã lưu. Split theo nhóm có thể lệch tỷ lệ mục tiêu khi ít nhóm độc lập; exporter nêu cảnh báo. Windows chưa được kiểm thử.
- **Bước tiếp:** YOLO11n training và quản lý checkpoint.

### 2026-10-14 — Preview Exact Center Crop

- **Thay đổi:** Preview luôn hiển thị frame nguồn thật; khung màu cam biểu diễn vùng crop W×H ở tâm. Bỏ chuyển sang ảnh crop trong preview; khung đầu ra vẫn xuất hiện trong gallery sau khi trích xuất. Viền overlay dùng `border-box` để không nới vùng hiển thị vượt kích thước đã đặt.
- **Tệp:** `src/App.tsx`, `src/App.css`, `README.md`, `AGENTS.md`, `agent.md`, `DEVELOPMENT.md`, `PRODUCT.md`, `DESIGN.md`, `CHANGELOG.md`, `docs/design/extract-screen.md`.
- **Kiểm tra:** `pnpm build` — thành công; `git diff --check` — thành công; `pnpm tauri build --bundles app` — thành công. Smoke check giao diện với video mẫu 1920×1080: app đọc frame thật, hiển thị overlay tâm 320×320 và không còn nút đổi sang crop ảnh.
- **Git:** Đã commit trên nhánh `feature/manual-labeling`; push vẫn chờ GitHub authentication do lần thử trước thiếu credentials.
- **Giới hạn:** Engine suite không chạy lại trong lượt này; mẫu video smoke check được tạo tạm trong `/tmp`.

### 2026-10-14 — Làm rõ viền crop preview

- **Thay đổi:** Đổi viền overlay sang nét đứt màu cam để phân biệt rõ vùng W×H đang được chọn. Hình học vẫn bám tọa độ frame nguồn; preset 320×320 được thể hiện thành ô vuông trên frame thật, còn kích thước W×H khác nhau vẫn là hình chữ nhật.
- **Tài liệu:** Cập nhật README.md, AGENTS.md, agent.md, DESIGN.md, DEVELOPMENT.md, CHANGELOG.md và brief giao diện trích xuất.
- **Kiểm tra:** `pnpm build` — thành công với Node.js runtime đi kèm Codex; `pnpm tauri build --bundles app` — app bundle macOS 5.46 MiB thành công. Rust báo `rust-objcopy` thiếu `libLLVM.dylib` khi bỏ debug symbols nhưng bundle vẫn được tạo. Chưa chạy bộ test cho thay đổi CSS này.
- **Git:** Commit `2ba33e2` trên nhánh `feature/manual-labeling`; chưa push vì xác thực GitHub vẫn chưa sẵn sàng.
- **Giới hạn:** Cửa sổ app release hiện tại vẫn giữ asset đã nạp; khởi động lại app để xem viền mới.

### 2026-10-14 — Sửa bundle và kiểm tra lại Exact Center Crop preview

- **Sửa bundle:** Thêm `discovery.py`, `session.py` và `training.py` vào Tauri resources, khắc phục thiếu `frameforge.discovery` trong app bundle cũ. Build `.app` mới thành công; health JSON-lines từ engine trong bundle trả `status: ok`.
- **Preview:** Trên video fixture 1920×1080, frame nguồn vẫn hiển thị đầy đủ. Ô crop 320×320 ở tâm (x=800, y=380); đổi sang 512×512 làm ô lớn lên và vẫn giữ tâm. Đã khôi phục UI về 320×320.
- **Kiểm tra:** Xác nhận trực tiếp trên FrameForge qua accessibility tree và screenshot. Lượt này chỉ kiểm tra preview trên fixture FHD; không trích xuất ảnh đầu ra.
- **Tài liệu:** Cập nhật README.md, AGENTS.md, agent.md, DEVELOPMENT.md và CHANGELOG.md.

### 2026-10-14 — Manual labeling và startup

- **Thay đổi:** Nối tab Gán nhãn vào workspace; thêm canvas box pixel-coordinate, chọn class, di chuyển/resize/đổi class/xóa, undo/redo, zoom/pan, chuyển ảnh và đánh dấu review. Annotation tự lưu vào dự án SQLite sau khi người dùng lưu dự án; engine xác thực class, bounds, box có diện tích và fingerprint ảnh. Giữ màn chào kiểm tra engine đã gỡ; kiểm tra nền chỉ cập nhật badge trên toolbar.
- **Tài liệu:** Cập nhật README, AGENTS.md, agent.md, DEVELOPMENT.md và CHANGELOG.md. Ở thời điểm ghi nhận lượt đó, độ phân giải video chưa bị giới hạn; policy hiện tại tối đa FHD được cập nhật trong nhật ký bên dưới.
- **Kiểm tra:** `node_modules/typescript/bin/tsc` và `node_modules/vite/bin/vite.js build` chạy bằng Node runtime đóng gói — thành công. `pnpm build` không chạy được khi Node không nằm trên PATH. Bộ engine 25 test đã qua ở lượt trước khi nối UI. Build lại Tauri `.app` đang chạy; chưa chạy UI end-to-end.
- **Git:** `feature/manual-labeling`; thay đổi chưa commit. Push GitHub còn chờ xác thực.
- **Giới hạn:** Chưa có YOLO inference, dataset manager/export, training, fine-tuning, benchmark hoặc deployment export. Windows tiếp tục `PENDING_WINDOWS_VALIDATION`.
- **Bước tiếp:** Làm dataset validation/split và YOLO export.

## Nhật ký công việc

### 2026-11-29 — Sửa danh sách ảnh trống trong tab Gán nhãn

- **Lỗi (ảnh chụp người dùng):** cột danh sách ảnh trống, chỉ có một vạch dọc ở giữa. Từ U2.3 (danh sách kéo rộng được), thanh kéo `label-list-splitter` có `grid-row: 1` mà không có cột; CSS Grid xếp phần tử đã cố định hàng trước phần tử tự do nên thanh kéo chiếm cột danh sách, còn danh sách bị đẩy vào cột 6 px.
- **Sửa:** `src/ManualLabeling.css` gán cột rõ ràng cho danh sách (1), thanh kéo (2), vùng ảnh (3) và cột công cụ (4).
- **Kiểm chứng:** mở bản portable với dự án `valorant` (4.215 ảnh): danh sách hiện tiêu đề, ô tìm, bộ lọc và các dòng ảnh; thanh kéo nằm giữa danh sách và vùng ảnh. `pnpm build`, `pnpm test:ui` (21) pass. Đã thay bản trên Desktop.

### 2026-11-29 — Engine Rust: tua chính xác, giải mã GPU, xóa hết Python

- **Python:** xóa nốt `.gitignore` Python, chuỗi “Python engine” trong `lib.rs`/`App.tsx`, khóa `python_version` (thay bằng `engine_version`), `engine/.pytest_cache`. Repo không còn tệp hay script Python.
- **Lỗi tua:** trích một đoạn giữa video giải mã từ đầu (đoạn 3 s ở giây 150 mất 69 s); preview dùng `SetCurrentPosition` rồi lấy luôn frame đầu nên hiện keyframe thay vì frame chọn. Sửa bằng `seek_before` + giải mã tiếp tới timestamp; số frame theo timestamp.
- **Hiệu năng:** giải mã vào D3D11 và chỉ chép vùng crop về CPU (fallback bộ nhớ hệ thống); `probe_media` không đổi cả frame sang RGB; ghi PNG song song theo lô.
- **Chất lượng màu:** nội suy chroma song tuyến khi đổi NV12 sang RGB, bỏ khối màu 2×2 ở viền màu đậm.
- **UI:** header hiện phiên bản từ `package.json` thay cho chữ `1.0` viết cứng.
- **Kiểm chứng (video VP9 3840×2160 59,94 fps, 3,7 phút):** đoạn 3 s ở giây 150: 69 s → 1,9 s; cả video 1 crop/giây: đường GPU 88 s, đường bộ nhớ hệ thống 111 s; crop hai đường giống hệt 6/6; crop và preview (frame 4500, 9100) khớp nhất với frame FFmpeg cùng số thứ tự (lệch trung bình ~1,2/255 do làm tròn màu). Model YOLO26 thật qua engine đóng gói: YOLO26n 39/40, YOLO26s 35/40, bản end2end bị từ chối. Bản portable 51,2 MB mở được, đóng sạch. `cargo test` engine 5 test, `pnpm test:ui` 21, `pnpm test:rust`, `pnpm build`, `cargo fmt --check` (đã chạy `cargo fmt` cho `engine-rs`) đều pass.
- **Audit ảnh mờ:** video `blondes_have_more_fun.mp4` (YouTube) gắn nhãn 4K nhưng chỉ chứa chi tiết 1080p (round-trip 4K → 1080p → 4K lệch trung bình 0,67/255) và bitrate khoảng 21 Mbit/s; crop 320 trên frame 4K là 160 px gốc phóng 2 lần. Ảnh chụp màn hình bằng `autocrop` có độ nét trung vị 381, crop từ video này 13–176.
- **Chưa làm:** test Rust cho các luật nghiệp vụ; click-through đầy đủ UI với engine Rust.

### 2026-11-29 — Xóa engine Python, chỉ còn engine Rust

- **Bối cảnh:** người dùng đã chuyển toàn bộ engine sang Rust (`engine-rs/`, `scripts/build_engine.mjs`, `scripts/stage_windows_portable.mjs`, `lib.rs` chạy engine Rust) và yêu cầu xóa engine Python.
- **Đã xóa:** `engine/frameforge/`, `engine/frameforge_engine.py`, `engine/tests/` (120 test pytest), `engine/pyproject.toml`, `scripts/package_engine.py`, `scripts/python-runner.mjs`, `scripts/stage_windows_portable.py`, script `test:engine:py` và `.venv`. Mã cũ còn trong commit `863c409`.
- **CI:** bỏ cài Python, pytest và smoke-check Python; thêm `cargo test` của `engine-rs` và `pnpm test:rust`; `pnpm build:portable` build engine Rust qua `build_engine.mjs`.
- **Kiểm chứng:** `cargo test --manifest-path engine-rs/Cargo.toml`: 2 test tích hợp pass. `cargo fmt --check` của `engine-rs` chưa sạch. Chưa build portable và chưa click-through app với engine Rust.
- **Rủi ro:** engine Rust có 2 test so với 120 test Python trước đó; các luật đã được test bằng Python (sidecar JSON, export dataset, negative sampling, migrate schema, inference GPU-only…) chưa có test Rust tương ứng.

### 2026-11-29 — Phiên bản 2.0.0: auto label chỉ chạy GPU

- **Yêu cầu:** xóa các phần cũ dùng CPU để auto label, chỉ giữ bản mới nhất; hoàn thiện phiên bản mới.
- **Engine:** `onnx_detector.py` chỉ mở session với `DmlExecutionProvider`, `session.disable_cpu_ep_fallback=1`, `enable_mem_pattern=False`, `ORT_SEQUENTIAL`; bỏ `FRAMEFORGE_ONNX_DEVICE`, `preferred_providers`, `device_name` và nhánh tự chuyển sang CPU khi GPU lỗi. `inspect_model` khi nhập cũng mở trên GPU, nên model GPU không chạy được bị từ chối ngay lúc nhập. `inference_capabilities` chỉ báo `available` khi có DirectML, kèm `gpu_error` nếu không. `list_models` ẩn bản ghi `.pt` cũ.
- **Test:** model ONNX tí hon chạy thật trên DirectML (bỏ qua khi máy không có GPU); thêm test từ chối khi không có GPU, khi runtime chỉ có CPU và khi model cần node CPU (thông báo hướng dẫn xuất `end2end=False`). `pnpm test:engine` 120 passed, `pnpm test:ui` 21, `pnpm build`, `pnpm test:rust` 8 pass.
- **Đóng gói:** cắt thêm công cụ Python của onnxruntime; engine 247 → 234 MB, thư mục portable 239 MB. Smoke-check bắt buộc inference chạy `directml`; CI đặt `FRAMEFORGE_ALLOW_NO_GPU=1`.
- **Model thật:** 4 file ONNX do `yolo-train` xuất (YOLO26n/YOLO26s, thường và end2end) chạy qua engine đóng gói: bản thường khớp nhãn tốt (số liệu ở bảng trạng thái), bản end2end bị từ chối.
- **Môi trường dev:** gỡ PyTorch, Ultralytics và phụ thuộc khỏi `.venv` (1.244 → 412 MB), `pip check` sạch.
- **Phiên bản:** 2.0.0 trong `package.json`, `tauri.conf.json`, `Cargo.toml`/`Cargo.lock`, `engine/pyproject.toml` vì model `.pt` cũ không còn dùng được.
- **Chưa kiểm chứng:** bấm “Nhập model .onnx” và Auto label bằng chuột trong cửa sổ app; dataset thật của người dùng.

### 2026-11-29 — Chuyển inference sang ONNX, bỏ PyTorch

- **Yêu cầu (user decision):** app chỉ một người dùng, cần nhẹ nhất; dùng model `.onnx` (ví dụ `VALORANT_HEAVY_640_FP16.onnx`).
- **Engine:** module mới `engine/frameforge/onnx_detector.py` (`OnnxDetector`, `inspect_model`, `letterbox`). `models.py` nhập `.onnx` (lưu `weights/model.onnx`, `format: onnx`, `end2end`, `input_height/width`), không còn `yolo_architecture()`/đọc `args.yaml`; `inference.py` gọi `_load_detector()` thay cho Ultralytics; `project_annotations.py` nhận `.onnx`. `inference_capabilities` báo onnxruntime và provider.
- **Phụ thuộc:** `engine[inference]` = `onnxruntime-directml`; `engine[dev]`/`engine[package]` thêm `onnx` (dựng model test, smoke-check).
- **Đóng gói:** `scripts/package_engine.py` chỉ gom `cv2` + `onnxruntime`, loại torch/ultralytics/matplotlib/polars/pandas/scipy/sympy…; smoke-check nhập model ONNX cố định và kiểm box `[5, 5, 15, 15]`.
- **Rust/UI:** `require_checkpoint` nhận đuôi `onnx`; hộp chọn tệp lọc `.onnx`, bỏ hộp xác nhận tin cậy, nhãn “Nhập model .onnx”.
- **Kiểm thử:** engine 117 passed trong venv không có PyTorch; `pnpm test:ui` 21 passed; `pnpm build` pass; `pnpm test:rust` 8 passed; `cargo fmt --check` pass; `pnpm build:engine` 241 MB, smoke-check pass trên DirectML; model thật qua engine đóng gói: 20 ảnh, `device_actual = directml`.
- **Chưa kiểm chứng:** click-through nút “Nhập model .onnx” và Auto label trong cửa sổ app; độ chính xác box của model thật so với nhãn người vẽ.

### 2026-11-29 — Công cụ train chuyển sang YOLO26n/YOLO26s

- **Yêu cầu:** người dùng train bằng YOLO26n và YOLO26s, chỉ dùng GPU RX 6600.
- **Hiện trạng:** thư mục `yolo-train` cũ và `.venv-train` đã mất; công cụ được dựng lại ở `C:\Users\CiyE\Desktop\yolo-train` trong phiên riêng, với `.venv-train` nằm trong thư mục đó. `train.bat`/`finetune.bat` dùng YOLO26n, `train_s.bat`/`finetune_s.bat` dùng YOLO26s.
- **Tài liệu:** `AGENTS.md`, `README.md`, `PRODUCT.md` thay quy định YOLO11n cũ. Sau đó FrameForge chuyển sang chỉ nhập `.onnx` (mục “Chuyển inference sang ONNX”): `best.pt` phải qua `export.bat` trước khi nhập.
- **Chưa kiểm chứng:** lúc ghi mục này công cụ train chưa chạy thử trên GPU; trạng thái thật nằm trong README của `yolo-train`.

### 2026-11-29 — Gỡ macOS, chỉ hỗ trợ Windows

- **Yêu cầu:** người dùng chỉ dùng Windows, xóa hoàn toàn macOS.
- **Code:** `deletion.py` bỏ `_home_trash` (`~/.Trash`), ngoài Windows báo lỗi; `models.py`/`session.py` chỉ còn thư mục `%LOCALAPPDATA%\com.frameforge.desktop` (bỏ `~/Library/Application Support` và XDG); `inference_capabilities` bỏ phát hiện MPS (`devices` chỉ còn `cpu`/`cuda`); `scripts/build_portable.mjs` chỉ build Windows; `tauri.conf.json` bỏ `icons/icon.icns` và xóa tệp; CSS bỏ font `-apple-system`/`BlinkMacSystemFont`.
- **CI:** chỉ còn job `windows-latest` (bỏ matrix, runner macOS/Ubuntu, bước cài thư viện Linux, bước build và smoke-check `FrameForge.app`).
- **Rust/script:** `lib.rs` bỏ nhánh `cfg(not(target_os = "windows"))` và đường dẫn `.venv/bin/python`/`frameforge-engine` không đuôi; `python-runner.mjs`, `build_portable.mjs`, `package_engine.py` chỉ dùng đường dẫn Windows.
- **Tài liệu:** bỏ trạng thái `TESTED_MACOS` khỏi bảng; các mục chỉ kiểm chứng trên macOS được ghi lại theo bằng chứng Windows hiện có hoặc là chưa kiểm chứng. Nhật ký cũ giữ nguyên làm lịch sử.

### 2026-11-29 — Sửa lỗi sau audit giai đoạn U/D

- **Đóng cửa sổ:** `onCloseRequested` (`src/hooks/useSession.ts`) làm Tauri chặn lệnh đóng gốc (`tauri` `manager/window.rs`: có JS listener thì `prevent_close`), frontend phải gọi `destroy()`; capability thiếu `core:window:allow-destroy` nên nút X không đóng được app. Thêm quyền vào `src-tauri/capabilities/default.json`.
- **Mở thư mục:** `std::fs::canonicalize` trên Windows trả đường dẫn `\\?\C:\...` và đường dẫn này được đưa thẳng cho opener; đổi sang `dunce::canonicalize` (khai báo `dunce = "1"`, cùng bản 1.0.5 đã có trong `Cargo.lock`). Test `open_directory_only_accepts_existing_dirs_inside_allowed_roots` kiểm tra đường dẫn trả về không có tiền tố `\\?\`.
- **Kiểm chứng:** `pnpm test:rust` (8 passed), `cargo fmt --check` (pass). Chưa bấm thử nút X và nút Mở thư mục trong cửa sổ desktop (thuộc E5).

### 2026-11-29 — Giai đoạn U2, U3 và D1–D4 (tối ưu UX Gán nhãn/Lọc ảnh, luồng 4 bước, dọn kiến trúc)

- **U2.0–U2.5:** Tách `src/ManualLabeling.tsx` thành các module con (`src/labeling/types.ts`, `useAnnotationHistory.ts`, `useLabelShortcuts.ts`, `ImageList.tsx`, `LabelCanvas.tsx`, `ModelPanel.tsx`); gập gọn khối Gợi ý AI (`ModelPanel`) có nhớ trạng thái; đưa nút Đã review và Duyệt/Loại tất cả lên thanh công cụ canvas; thêm khóa zoom khi chuyển ảnh, ẩn/hiện nhãn box (`H`), đường gióng chữ thập khi vẽ; lọc tuyến tính `filterImages` + nhảy `#N` (đã test tổng hợp 100.000 ảnh bằng Vitest trong ~112 ms, không thay cho đo dự án SQLite/UI thật); kéo chỉnh rộng danh sách ảnh và rút gọn giữa tên tệp; tách bộ lọc `Ảnh trống chờ xác nhận`; thêm phím tắt toàn app (`Ctrl+S`/`Ctrl+O`/`Ctrl+N`), phím mũi tên chỉnh box toàn cục, `Backspace` xóa box, `V`/`W`/`H`/`E` và modal `?` dạng bảng phím → hành động; tab Lọc ảnh thêm lightbox ảnh sắc nét (`lossless`) kèm `←`/`→`/`Esc`, thanh hành động cố định với `Khôi phục đề xuất`/`Giữ cả nhóm`/`Bỏ hoặc Giữ tất cả ảnh mờ` và thống nhất thang độ nét `0–500` (`src/sharpness.ts`).
- **U3.1–U3.5:** Thêm `tauri-plugin-opener` và lệnh `open_directory` (Rust chỉ cho phép mở thư mục đã tồn tại nằm trong thư mục dự án hoặc thư mục xuất đã quan sát, có unit test) cùng nút `Mở thư mục` / `Sao chép` ở Dataset và Trích xuất; bấm dòng trong mục `Không xuất` của Dataset mở thẳng tab Gán nhãn với bộ lọc tương ứng; thêm nút hành động ở màn hình trống, mở ảnh từ Gallery sang Gán nhãn, và hiện số đếm thật trên thanh bước; tab Trích xuất thêm nút `Tất cả`, `Từ đây`/`Đến đây`, overlay lưới (`src/extractGrid.ts`), phím `Space`/`←`/`→` và khóa nút Trích xuất khi kích thước crop không hợp lệ; thêm menu 8 dự án gần nhất, phủ `.drop-overlay` toàn cửa sổ và thông báo `Đã lưu` thoáng qua trên statusbar.
- **D1–D4:** Thêm test đặc trưng cho toàn bộ allowlist trong `src-tauri/src/lib.rs` và rút gọn `validate_request` bằng helper; tách `engine/frameforge/project.py` thành `project_schema.py`, `project_store.py`, `project_annotations.py` (giữ `project.py` làm facade); tách `engine/tests/test_engine.py` thành `test_media.py`, `test_project.py`, `test_dataset.py` và `test_engine.py` cùng `conftest.py`/`helpers.py`; tách `src/App.tsx` sang `src/workspaceTypes.ts` và 4 hook (`usePanelLayout`, `useProject`, `useExtraction`, `useSession`).
- **Kiểm chứng tự động:** `pnpm test:ui` (21 passed), `pnpm test:engine` (117 passed), `pnpm build` (pass), `cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check` (pass), `pnpm check:rust` (pass), `pnpm test:rust` (8 passed).
- **Còn chờ người dùng kiểm chứng thủ công / phần cứng (Giai đoạn E):**
  - **E1:** Build bản portable (`pnpm build:portable` / `scripts/package_engine.py`) và click-through toàn pipeline trên Windows với checkpoint YOLO `.pt` thật (xác nhận PyInstaller gom đủ `project_schema`/`project_store`/`project_annotations` và pass smoke health/inference).
  - **E2:** Thử xóa ảnh vào Thùng rác (Recycle Bin) từ tab Gán nhãn và tab Lọc ảnh trên dữ liệu mẫu rồi khôi phục thử.
  - **E3:** Chạy soak extraction trên video thực (FHD và 4K UHD dài, nhiều codec) và đo thời gian/RAM thực tế.
  - **E4:** Mở dự án lớn thực tế (~100.000 ảnh nếu có) để đo thời gian mở, lọc, chuyển ảnh trong app desktop.
  - **E5:** Click-through UX các thay đổi U1–U3 trong cửa sổ desktop (gồm bố cục tối thiểu 1024×700, giữ trạng thái khi đổi tab, phím tắt `?`/`V`/`W`/`H`/`E`, mở Explorer từ Dataset/Trích xuất, kéo thả toàn cửa sổ).

### 2026-11-29 — Giai đoạn A, B, C và U1 (môi trường Windows, đồng bộ tài liệu, nền test UI, sửa lỗi UX)

- **A1–A3:** Dựng `.venv` Python 3.12.16 (`engine[dev]`), cài `pnpm 9.15.9` + `node_modules` từ lockfile; thêm `scripts/rust-check.mjs` (`pnpm test:rust`, `pnpm check:rust`) tạo placeholder `engine/dist` cục bộ cho check/test; tách 35 file làm dở trước đó thành 4 commit theo chủ đề trên nhánh `feat/ux-improvements`.
- **B1–B3:** Đồng bộ ngưỡng confidence mặc định `0.35` (35%) ở `engine/frameforge/inference.py`, `engine/frameforge_engine.py`, `src-tauri/src/lib.rs`, `src/ManualLabeling.tsx` và tài liệu; cập nhật tài liệu cũ (`README.md`, `DEVELOPMENT.md`, `AGENTS.md`) kèm các quyết định Q1–Q6 (user decision 2026-11-29); chuyển dispatcher sang `COMMAND_HANDLERS` và thêm `engine/tests/test_commands.py` đối chiếu command giữa Rust và Python.
- **C1–C3:** Gom IPC vào `src/engine.ts`, tách hàm thuần Gán nhãn sang `src/labeling/geometry.ts` và `src/labeling/filters.ts`, cài `vitest@5.1.2` (`pnpm test:ui`) và nối vào `.github/workflows/ci.yml`.
- **U1.1–U1.9:** Giữ `ManualLabeling` và `ImageCleanup` mounted khi chuyển tab (khóa phím/preview lúc ẩn, hỏi xác nhận khi đổi dự án hoặc đóng app lúc tác vụ nền đang chạy); cách ly state `ImageCleanup`/`DatasetManager` theo dự án (`key`); nút `<`/`>` tuân theo bộ lọc; sửa `min-width`/`min-height` theo `zoom: 1.12`; thêm `frame_start`/`frame_end` vào progress `extract_frames` để tính % theo frame; sửa chỉ số box ở dòng tọa độ; rút gọn giữa đường dẫn lưu Dataset bằng `src/paths.ts`; thêm chip `Tùy chỉnh` cho Ảnh trống tối đa; bỏ chú thích trong ngoặc ở thanh kết quả trích xuất.
- **Kiểm chứng:** `pnpm test:engine` (117 passed), `pnpm test:ui` (16 passed), `pnpm build` (pass), `cargo fmt --check` (pass), `pnpm test:rust` (6 passed). Chưa click-through trong cửa sổ desktop đóng gói (chờ người dùng kiểm tra, gồm xác nhận bố cục ở 1024×700).

### 2026-11-18 — Video 4K UHD, crop giữ pixel và lớp theo dự án

- Import, preview và extraction nhận video tối đa 3840×2160. Crop tâm/lưới giữ pixel đã giải mã, dùng PNG mặc định và đo độ nét trên crop gốc. Ô lưới được tạo lần lượt để giới hạn bộ nhớ tạm.
- Dự án mới có danh sách lớp trống. Thêm lớp ở cuối giữ ID và trạng thái của nhãn hiện có; shape JSON khớp lớp mới được đưa vào dự án.
- Xác minh trên Windows: 94 bài kiểm thử Python, 6 bài kiểm thử Rust và build frontend đều qua. Fixture MP4 H.264 tổng hợp 3840×2160 được đọc và trích PNG 641×481 lẫn 3840×2160, cả hai khớp từng pixel với frame đã giải mã. Cửa sổ Tauri dev báo engine sẵn sàng. Chưa chạy soak test 4K hoặc đóng gói portable cho lượt này.

### 2026-10-25 — Xóa ảnh cùng JSON

- **Thay đổi:** Xóa ảnh (user request 2026-10-25): nút thùng rác trên thanh ảnh hoặc Shift+Delete trong tab Gán nhãn hỏi xác nhận rồi gọi `delete_images` (`engine/frameforge/deletion.py`): chuyển ảnh và JSON cạnh nó vào Thùng rác hệ thống (Windows `SHFileOperationW` với FOF_ALLOWUNDO, macOS `~/.Trash`) trước, chỉ khi thành công mới xóa ảnh khỏi dự án (box/candidate cascade, `ai_inference_attempts`, `sidecar_state`), rồi chuyển sang ảnh kế tiếp. Không xóa vĩnh viễn.
- **Kiểm tra:** engine 83 test pass (test xóa dùng thùng rác giả: file vào thùng rác, dự án mất ảnh và box; ảnh ngoài dự án hoặc thùng rác lỗi thì không đổi gì); `cargo test` 4 pass; `tsc` sạch; gọi `SHFileOperationW` thật với một tệp tạm đã vào Recycle Bin. Chưa click-through.

### 2026-10-25 — Mở lại ảnh làm việc cuối

- **Thay đổi (user request):** tab Gán nhãn nhớ ảnh đang mở theo từng dự án đã lưu (`localStorage` `frameforge.last-image.v1:<đường dẫn .ffproj>`) và mở lại ảnh đó khi vào tab lần sau, kể cả sau khi tắt app; ảnh không còn trong dự án thì về ảnh đầu. `tsc` sạch, build lại portable; chưa click-through.

### 2026-10-25 — Box tự vẽ không cần review, sửa Enter

- **Vấn đề (user report):** Enter không đánh dấu review được (bị bỏ qua khi focus ở bất kỳ nút nào, ví dụ nút class hoặc dòng ảnh vừa bấm).
- **Thay đổi:** Box do người vẽ/sửa không cần review (user request 2026-10-25): lưu là `reviewed`, ảnh có box và không còn gợi ý AI/candidate chờ duyệt tự thành `reviewed`; export đưa box thủ công vào dataset bất kể trạng thái review cũ (`unreviewed_annotation_excluded_count` luôn 0). Chỉ gợi ý AI cần duyệt. Enter hoạt động cả khi focus đang ở nút: duyệt mọi gợi ý AI đang chờ của ảnh, đánh dấu ảnh reviewed (ảnh trống = xác nhận âm tính) rồi sang ảnh chưa xong; bị chặn khi còn candidate ảnh trống chờ xác nhận.
- **Kiểm tra:** engine 82 test pass (test export đổi thành `test_dataset_export_includes_manual_boxes_without_review`); `tsc` sạch. Chưa click-through.

### 2026-10-25 — Ảnh zoom sắc nét

- **Vấn đề (user report):** ảnh zoom mờ so với X-AnyLabeling: preview gán nhãn là JPEG chất lượng 82 (nhòe màu/artefact trên head ~7 px), ảnh > 1600 px bị thu nhỏ, và CSS `scale` phóng bitmap cỡ vừa khung với làm mịn dưới 3×.
- **Thay đổi:** Ảnh tab Gán nhãn sắc nét như X-AnyLabeling: `preview_frame` với `lossless: true` trả PNG đủ độ phân giải, đúng từng pixel (tab Trích xuất vẫn JPEG ≤1600 px và báo kích thước nguồn cho overlay crop); ảnh được vẽ ở đúng kích thước hiển thị (không CSS `scale` bitmap cỡ vừa khung), căn giữa bằng `position: absolute`, và hiển thị nearest-neighbor (`image-rendering: pixelated`) khi phóng ≥ 1 pixel màn hình/pixel ảnh.
- **Kiểm tra:** engine 82 test pass (`test_labeling_preview_keeps_every_pixel`: PNG giải mã bằng đúng ảnh nguồn 2000×1800; preview trích xuất vẫn JPEG ≤1600 px, báo kích thước nguồn); `cargo test` 4 pass; `tsc` sạch. Chưa so sánh trực quan trong app.

### 2026-10-25 — Bấm chọn box khi đang vẽ

- **Thay đổi (user request):** khi công cụ vẽ đang bật, bấm (di chuyển dưới 4 px màn hình) vào một box sẽ chọn box đó để resize bằng handle; kéo vẫn vẽ box mới, kể cả bắt đầu bên trong box khác; kéo bên trong box đang chọn (không trúng handle) di chuyển cả box ở mọi công cụ. `tsc` sạch, build lại portable; chưa click-through.

### 2026-10-25 — Sửa phím A/D, kéo ảnh bằng chuột phải, resize box vừa vẽ

- **Vấn đề (user report):** A/D chỉ chạy một lần (phím bắt trên section; canvas bị gỡ khi tải ảnh mới nên mất focus); resize box vừa vẽ lúc được lúc không (công cụ vẽ vẫn bật nên bấm vào handle lại vẽ box mới, và handle có thể bị box vẽ sau che).
- **Thay đổi:** phím tắt gán nhãn nghe trên `window` (bỏ qua input/select/dialog và phím mũi tên canvas đã xử lý); handle resize ưu tiên hơn công cụ vẽ, handle của box đang chọn vẽ trên cùng, vùng bấm 12 px; chuột phải kéo ảnh và tắt context menu trên ảnh. `tsc` sạch; chưa click-through.

### 2026-10-25 — Hiệu năng dự án lớn và zoom ảnh

- **Thay đổi:** Dự án lớn (mục tiêu 100.000+ ảnh, user request 2026-10-25): Rust giữ tối đa 3 engine chạy nền (`EnginePool`) cho lệnh ngắn thay vì khởi động engine ~0,7 s mỗi lệnh; tác vụ hủy được (`extract_frames`, `predict_crops`, `auto_label_project`) vẫn chạy tiến trình riêng. Bảng `annotations`/`ai_negative_candidates` có index theo `image_path`. Đồng bộ JSON đọc mtime/size bằng một lần liệt kê mỗi thư mục, chỉ đọc file đổi, và chỉ ghi ảnh có digest nhãn trong DB khác lần ghi trước (`sidecar_state.mtime_ns/size/db_digest`). Quét thư mục nhập bằng `os.scandir`, không `resolve`/`is_file` từng tệp; không đưa danh sách đường dẫn khổng lồ vào `IN (...)`. Danh sách ảnh tab Gán nhãn ảo hóa (dòng cố định 49 px), không có phép tìm O(n²). Khi dự án đã lưu và không có thay đổi chưa lưu, snapshot phiên là "light": không gửi ảnh, không băm `.ffproj`; khởi động mở lại dự án gốc. Zoom ảnh 25%–3200%: lăn chuột zoom quanh con trỏ, `+`/`-`/`0`, nút; chuột phải, chuột giữa hoặc Space + kéo để di chuyển ảnh (menu chuột phải bị tắt trên ảnh); ảnh hiển thị pixel sắc nét khi một pixel ảnh lớn hơn 3 pixel màn hình.
- **Đo:** Đo trên máy người dùng (2026-10-25, thư mục tổng hợp 100.000 PNG 640×640 trong %TEMP%, 30.000 JSON một box; engine Python trong `.venv`, không qua app): nhập 39,6 s (chạy thử 3,3 s), mở lại khi không đổi 2,2 s, `load_project` 1,0 s (phản hồi 55 MB), `save_project` 1,5 s, ghi lại toàn bộ JSON khi không đổi 2,1 s. Trước tối ưu: nhập 292,6 s, mở 6,9 s, `load_project` 2,0 s, `save_project` 5,2 s, ghi lại 12,5 s; nhập >32k ảnh còn lỗi `too many SQL variables` (đã sửa). Dự án thật 4.454 ảnh trước tối ưu: mỗi lệnh engine 0,7 s, mở dự án 3,7 s.
- **Kiểm tra:** engine 81 test pass (thêm test phiên light); `cargo test` 4 pass, `cargo build` không cảnh báo; `tsc` sạch. Chưa đo trong app đóng gói và chưa click-through zoom/danh sách ảo.

### 2026-10-25 — Mở app vào tab chính và mở lại dự án gần nhất

- **Vấn đề (user report):** mỗi lần mở app nhảy sang tab Dataset (khôi phục `active_tab` của snapshot một dự án trống chưa lưu); thêm thư mục ảnh bằng nút Thư mục ở tab Trích xuất chỉ tạo nguồn cắt frame nên `640_yellow` không vào dự án.
- **Thay đổi:** app luôn mở ở tab Trích xuất; snapshot không có dự án/ảnh/nguồn thì mở lại dự án `.ffproj` gần nhất (`localStorage` `frameforge.last-project.v1`, ghi khi mở/tạo/lưu); tab khác Trích xuất không còn tự tạo snapshot. Chọn/kéo thả thư mục chỉ có ảnh hỏi "Thêm để gán nhãn" (đi qua `import_images`) hay "Nguồn cắt frame"; kéo thả hoặc chọn file `.ffproj` thì mở dự án. `tsc` sạch, build lại portable; chưa click-through.

### 2026-10-25 — Điều hướng gán nhãn và thư mục frame mặc định

- **Thay đổi:** Danh sách ảnh lọc được theo Tất cả / Chưa xong / Đã review / Có gợi ý AI chờ duyệt / Có box của từng class; phím `A`/`D` (hoặc PageUp/PageDown) ảnh trước/sau trong danh sách đang lọc, `N` ảnh chưa xong kế tiếp, `Enter` đánh dấu đã review rồi sang ảnh chưa xong kế tiếp; chữ `A`, `D`, `N` không dùng làm phím class. Trích xuất video không cần chọn thư mục khi dự án đã lưu: mặc định ghi vào `<tên dự án>_frames` cạnh file `.ffproj` (engine tạo thư mục; allowlist Rust nhận thư mục chưa tồn tại nếu thư mục cha có sẵn), vẫn đổi được bằng nút chọn thư mục. yolo-train `build_model.py` mặc định `--export-formats onnx` và in đường dẫn `.onnx` để import vào SysX.
- **Kiểm tra:** `tsc --noEmit` sạch; `cargo test` 4 pass; engine 80 test pass; `build_model.py` chỉ kiểm tra cú pháp (chưa chạy build thật vì cần `.venv-train` và GPU). Chưa click-through trong app.

### 2026-10-25 — Nhãn lưu JSON cạnh ảnh

- **Thay đổi:** `engine/frameforge/sidecar.py` (ghi/đọc JSON, bảng `sidecar_state`), lệnh `import_images` (nhiều thư mục, `dry_run`), hook đồng bộ trong `frameforge_engine.py`, nút **Nhập ảnh** chọn nhiều thư mục và chỉ hỏi Đã review khi có JSON ngoài; lỗi ghi JSON hiện trên banner sau khi lưu nhãn.
- **Kiểm tra:** engine 80 test pass (`test_labelme.py` 10 test: đọc JSON khi nhập mà không sửa file, ghi JSON sau khi lưu nhãn và giữ trường/shape ngoài, JSON sửa bên ngoài thắng khi mở, JSON bị xóa được ghi lại, gợi ý AI không vào `shapes`, dự án cũ ghi nhãn ra JSON); `cargo test` 4 pass; `tsc --noEmit` sạch. Dự án thật `640_yellow.ffproj`: nén 1.464 JSON gốc vào `C:\Users\CiyE\Documents\dataset\640_yellow_json_backup_2026-10-25.zip` (kiểm tra zip), đồng bộ lần đầu ghi 1.463 JSON trong 6,7 giây, lần sau 2,2 giây không ghi gì; nhãn trong dự án không đổi. `yolo-train/labelme_to_yolo.prepare` trên thư mục mới dùng 1.463 ảnh, bỏ 2.991 ảnh chưa gán.

### 2026-10-25 — Nhập nhãn LabelMe/X-AnyLabeling và phím tắt class

- **Thay đổi:** `engine/frameforge/labelme.py` + lệnh `import_labelme_folder` (allowlist Rust kiểm tra dự án, thư mục, `mark_reviewed` boolean); nút **Nhập nhãn** trên toolbar lưu dự án nếu cần, hỏi Đã review/Chưa review, nhập rồi nạp lại ảnh qua `load_project`. `saveProject` trả về đường dẫn đã lưu. Kích thước ảnh đọc từ header PNG/JPEG, định dạng khác giải mã bằng OpenCV. Phím `1`–`9`/chữ cái đầu đổi class box đang chọn hoặc chọn class để vẽ.
- **Kiểm tra:** `.venv` (Python 3.14.7, numpy 2.5.4, OpenCV 4.14.0, pytest 8.4.2, không cài torch): engine 76 test pass (6 test mới trong `test_labelme.py`); `cargo test` 3 pass (cần `engine/dist` tồn tại, tạo rỗng tạm thời); `tsc --noEmit` sạch. Nhập thật `C:\Users\CiyE\Documents\dataset\640_yellow` vào dự án tạm: 4.454 ảnh, 1.463 ảnh có 1.480 box (toàn head), 2.991 ảnh chưa có JSON, 1 JSON không có ảnh (`train_crop_20260728_201224_932_000088`), 57 nhóm split, 5,2 giây. Chưa click-through trong app đóng gói.
- **Chuyển dữ liệu (user request: từ nay chỉ gán nhãn bằng FrameForge, không ghi ngược ra JSON):** tạo `C:\Users\CiyE\Documents\dataset\640_yellow.ffproj` và nhập `640_yellow` với Đã review: 4.454 ảnh, 1.463 ảnh/1.480 box head đã review, 2.991 ảnh chưa gán; JSON không bị sửa (so SHA-256 trước/sau). `validate_dataset`: hợp lệ, 1.463 ảnh vào dataset (train/val/test 1.230/122/111, 18 nhóm), cảnh báo class body chưa có box.
- **Build Windows portable (2026-10-25, máy người dùng):** `.venv` Python 3.14.7 + `engine[inference,package]` (PyTorch 2.14.1+cpu, Ultralytics 8.4.187, PyInstaller 6.22.3); `package_engine.py` pass smoke health/inference (engine 917 MB); `tsc` + `vite build`; `tauri build --no-bundle` với `beforeBuildCommand` rỗng vì máy không có `pnpm` trong PATH; `stage_windows_portable.py` ra `src-tauri/target/release/FrameForge` (922 MB). `import_labelme_folder` chạy đúng trên engine đóng gói với fixture nhỏ. Chưa mở cửa sổ app để click-through; inference chạy CPU (không DirectML/ROCm).

### 2026-10-25 — Tách công cụ train khỏi repo

- **Thay đổi:** Toàn bộ script train/tối ưu/xuất model và `config.yml` chuyển sang `C:\Users\CiyE\Desktop\yolo-train`. Đổi tên các phần mang tên app: project mặc định `runs`, model `runs/models`, tune `runs/tune`, log `progress.log`, marker `yolo_train_export.json`. Launcher mặc định dùng Python `frameforge/.venv-train` (đổi bằng `YOLO_TRAIN_PYTHON` hoặc `-Python`). Các mục nhật ký 2026-10-24/25 bên dưới về `scripts/train_yolo.py` … mô tả lịch sử trước khi tách.
- **Kiểm tra:** tại thư mục mới, với torch/ultralytics giả: `train_rocm.cmd check`; `build -DryRun` trên `640_yellow` (1.454 ảnh có nhãn lúc chạy, head 1.471, body 0); `build_model.py` giả xuất `.pt`/`.json`/`config.yml`/`build_summary.json` và `progress.log`. Repo FrameForge không còn file train trong `scripts/`.

### 2026-10-25 — Gộp train/tối ưu/xuất model và config.yml

- **Thay đổi:** `scripts/build_model.py` gọi `train_yolo.run_training` (tách từ `main`), `optimize_model.evaluate`/`measure_latency`/`benchmark`/`run_tune`, rồi xuất `.pt` + `.json` + `config.yml` + `build_summary.json` vào `runs/frameforge/models/<thời điểm>/`; model khuyến nghị chọn theo mAP50-95 trong `--max-latency-ms`. `scripts/config.yml` giữ class ID; `labelme_to_yolo.load_class_names` kiểm tra ID liên tục, tên không rỗng/trùng; `train_yolo` chặn `data.yaml` lệch config. Bỏ ràng buộc với app: IoU mặc định 0,5/0,6/0,7, latency mặc định đo trên GPU, bỏ lời nhắc nhập model trong output. Launcher thêm `build`/`build-finetune`, `-Config`, `-MaxLatencyMs`, `-TuneIterations`.
- **Lỗi tìm được khi kiểm thử:** `measure_latency` trả danh sách rỗng khi số ảnh < số lần warmup (đã sửa, thêm kiểm tra rỗng); file export không được chép sang thư mục model vì benchmark không lưu đường dẫn (đã thêm `artifact`).
- **Kiểm tra:** `py_compile`; với Python 3.14 tạm và `ultralytics`/`torch` giả (mô phỏng train + callback, val, predict, export): `build_model.py train --imgsz 640 256` xuất đủ `.pt`/`.json`/`config.yml`/`build_summary.json`, chọn 640 trong ngân sách 3 ms; `--export-formats onnx openvino` chép `.onnx`, bỏ qua OpenVINO thiếu gói kèm lệnh pip; config đảo ID bị chặn; `train_rocm.cmd build -DryRun` trên `640_yellow` thật (1.428 ảnh có nhãn lúc chạy: train 1.115 / val 313; `data.yaml` `0: "head"`, `1: "body"`). Chưa chạy trên GPU/model thật.

### 2026-10-25 — Script tối ưu latency và độ chính xác

- **Thay đổi:** `scripts/optimize_model.py` với `evaluate` (val conf 0,001 cho đủ đường cong PR; conf F1 tốt nhất lấy từ `box.px`/`f1_curve` trung bình các class có mặt), `benchmark` (latency end-to-end từng ảnh có warmup, median/p95/FPS, thời gian preprocess/inference/postprocess; export ONNX/OpenVINO từ bản sao trong thư mục optimize; validate lại mAP từng format), `all` (latency mọi imgsz trên thiết bị đích, chọn mAP50-95 cao nhất trong ngân sách, format nhanh nhất giảm mAP50-95 ≤ 0,005), `tune` (`model.tune`, AdamW, `cache=False`). `train_yolo.py` thêm `--hyp` (chỉ nhận key hyperparameter) và `resolve_data_path`.
- **Kiểm tra:** `py_compile`; chạy `all`, `evaluate`, `tune` và `train_yolo.py --hyp --dry-run` với Python 3.14 tạm cùng `ultralytics`/`torch` giả: chọn imgsz 640 trong ngân sách 5 ms (800/960 vượt), conf 0,30, ONNX nhanh nhất, OpenVINO thiếu gói bị bỏ qua kèm lệnh pip, `report.md`/`report.json` được ghi, key lạ trong hyp bị bỏ qua. Đã đối chiếu API trong Ultralytics 8.4.187 của `.venv-train` (`YOLO_AUTOINSTALL`, `Metric.px/f1_curve/p_curve/r_curve/ap_class_index/ap`, `Tuner` → `best_hyperparameters.yaml`) bằng cách đọc mã nguồn. **Chưa chạy trên model/GPU thật.**

### 2026-10-25 — Train trực tiếp từ thư mục LabelMe `640_yellow`

- **Dataset `C:\Users\CiyE\Documents\dataset\640_yellow` (đang gán nhãn dở):** 4.454 PNG 640×640 phẳng cùng JSON X-AnyLabeling 4.2.0. Lúc kiểm tra có 1.392–1.397 JSON (tăng trong lúc người dùng gán), toàn bộ box là rectangle `head` (1.405–1.410 box), **chưa có `body`**; 1 JSON trỏ tới ảnh không tồn tại; 10 ảnh trùng byte (đều nằm trong nhóm chưa gán); box trung vị 7,3 × 10,2 px, nhỏ nhất 1,8 × 3,2 px; không có box vượt biên.
- **Thay đổi:** `scripts/labelme_to_yolo.py` chuyển sang YOLO (head 0, body 1), hardlink ảnh vào `images/train|val`, ghi label UTF-8, `data.yaml` và marker `frameforge_labelme_export.json`; split theo cụm 10 phút từ tên file + SHA-256 trùng. `train_yolo.py --data <thư mục>` tự chuyển trước khi train và cảnh báo khi box trung vị sau khi thu nhỏ < 6 px (ở 256 chỉ còn ~2,9 px). Launcher `train_rocm.ps1` tách giá trị bị `powershell -File` gộp bằng dấu phẩy và thêm `-PreparedDir`/`-ValRatio`.
- **Kiểm tra:** chuyển dataset thật vào scratchpad (1.391 ảnh dùng: train 1.180 / val 211, 17 nhóm; label `0 0.518125 ...`; thư mục nguồn giữ nguyên 5.846 file). Dry-run trọn đường `train_rocm.cmd` → `train_yolo.py` → chuyển LabelMe với torch/ultralytics giả: 640 batch 16, 256 batch 64 kèm cảnh báo box nhỏ, `--patience 0` qua `-Extra`, fine-tune `-Weights "640=...","256=..."` tách đúng, `-Imgsz 320` bị từ chối. Chưa train thật.

### 2026-10-25 — Launcher train ROCm cho Windows

- **Thay đổi:** `scripts/train_rocm.ps1` (UTF-8 BOM) và `scripts/train_rocm.cmd` (ASCII, `-ExecutionPolicy Bypass` chỉ cho tiến trình này). Launcher ghi đoạn kiểm tra GPU ra file `.py` tạm (PowerShell 5.1 làm hỏng ngoặc kép trong `-c` và chèn BOM vào stdin), yêu cầu `torch.version.hip` khác rỗng và `torch.cuda.is_available()`, in tên GPU/VRAM/gfx arch/HIP, rồi chuyển tham số sang `train_yolo.py`; `check` chỉ kiểm tra. `runs/` thêm vào `.gitignore`.
- **Kiểm tra:** chạy `.cmd` bằng Python 3.14 tạm cùng module `torch`/`ultralytics` giả qua `PYTHONPATH`: thiếu torch, torch CPU, ROCm `check`, thiếu `-Data`, fine-tune thiếu `-Weights`, `train -DryRun` (640 batch 16, 256 batch 64, `smoke-640`/`smoke-256`). Không chạy với torch ROCm cộng đồng trong `.venv-train`.

### 2026-10-25 — Script train imgsz 640 và 256

- **Thay đổi:** `scripts/train_yolo.py` hỗ trợ `--imgsz` thuộc {640, 256}, mặc định chạy lần lượt cả hai thành run riêng `<tên>-<imgsz>`. Batch mặc định theo VRAM và kích thước: GPU 8 GB → 16 ở 640, 64 ở 256 (tối đa 64 vì 4 worker CPU). Fine-tune nhận `--weights SIZE=PATH` hoặc một checkpoint chung, kiểm tra task/class của mọi checkpoint trước khi train và cảnh báo khi imgsz checkpoint khác đích. `--resume` tiếp tục theo từng `<tên>-<imgsz>/weights/last.pt`. Train mới từ `yolo11n.pt` (alias `yolov11n.pt`). `ProgressTracker` gắn callback Ultralytics (`on_train_start`, `on_train_epoch_start`, `on_fit_epoch_end`, `on_train_end`) để in thanh tiến độ run/tổng, thời gian epoch, đã chạy, ETA (ước tính kích thước chưa chạy theo thời gian epoch hiện tại), mAP, và ghi `frameforge_progress.log`; dừng sớm thì tổng epoch được thu lại.
- **Kiểm tra:** `py_compile`; bằng Python 3.14 không có torch: mặc định [640, 256], batch 16/64, worker 4, tên run, ánh xạ `--weights` theo kích thước và dùng chung, các lỗi thiếu checkpoint/nhiều checkpoint chung/imgsz không hỗ trợ (320); mô phỏng callback tiến độ bằng trainer giả cho 640 (dừng sớm ở 2/3) và 256, file log được ghi. Agent không chạy `.venv-train` vì torch ROCm trong đó là bản dựng cộng đồng; người dùng tự chạy `--dry-run` và train. **Chưa train thật.**

### 2026-10-24 — Gallery toàn bộ ảnh và script train ngoài app

- **Gallery:** `ProjectGallery` hiển thị mọi ảnh của project, chỉ render vùng nhìn thấy (bước 120 px) và tải thumbnail theo lô ≤64 qua `image_thumbnails` (engine + Tauri allowlist); cache tối đa 3.000 thumbnail. Thumbnail của lượt trích vừa xong được dùng sẵn.
- **Train:** `scripts/train_yolo.py` (chạy ngoài app) có `train` (từ `yolo11n.pt`) và `finetune` (checkpoint, kiểm tra class khớp dataset, AdamW lr0 0.001, freeze 10, 50 epoch); imgsz cố định 640, batch theo VRAM (8 GB → 16), worker = min(4, CPU/2), AMP, `cache=False`, `--resume`, `--dry-run`, `--hsa-override`. Dùng GPU qua `torch.cuda`, dừng nếu không có GPU trừ khi `--allow-cpu`.
- **Phần cứng máy này:** AMD Radeon RX 6600 (gfx1032, 8 GB), i3-12100F 4 nhân/8 luồng, 15,9 GB RAM, Windows 10, Python 3.14. Index nightly ROCm chính thức `gfx103X-dgpu` không có wheel torch; Ultralytics không hỗ trợ DirectML để train. Đường GPU khả thi: Linux + ROCm (`HSA_OVERRIDE_GFX_VERSION=10.3.0`) hoặc wheel ROCm cộng đồng cho Windows (Python 3.12, không chính thức).
- **Môi trường train (người dùng tự chạy):** `.venv-train` dùng Python 3.12.10 từ python.org cùng Ultralytics 8.4.187 từ PyPI. Wheel ROCm 7.1.1 cộng đồng (guinmoon/rocm7_builds, GFX103X-all) do người dùng tự tải và tự cài với `--no-index --no-build-isolation`. Kết quả người dùng báo: `pip check` sạch; torch `2.9.1+rocmsdk20251207`, HIP `7.2.53150`, `torch.cuda.is_available()` = True, thiết bị `AMD Radeon RX 6600`. Chưa chạy train/dry-run nên chưa xác nhận RX 6600 train được.
- **Kiểm tra:** engine pytest — 70 passed (thêm test thumbnail); `pnpm build`, `cargo fmt --check`, `cargo check --locked`, `cargo test --lib` — pass; script: `py_compile`, `--help`, lỗi thiếu data.yaml/thiếu Ultralytics và cấu hình tính được (batch 16, worker 4) cho GPU 8 GB. **Chưa chạy train thật** và chưa click-through gallery trong app Tauri.

### 2026-10-24 — Sửa lỗi audit pipeline

- **Thay đổi:** `set_project_classes` cho phép dự án chưa có annotation/candidate dùng class của model (UI hỏi ngay khi nhập và có nút trong panel Model; panel hiện cả khi chưa có ảnh). `extract_frames` trả `images` cho mọi ảnh đã ghi kèm cờ `overwritten` và `extraction_settings` chung; frontend thêm tất cả vào project, xóa nhãn/candidate/lượt inference của ảnh bị ghi đè. Bảng `ai_inference_attempts` (tạo idempotent, không đổi schema version 4) ghi lượt chạy mà mọi box chạm biên crop; `save_ai_suggestions` nhận `skipped_large_objects`, batch bỏ qua cặp checkpoint + fingerprint đã chạy (`skipped_attempted`). Ngưỡng confidence chỉnh được, nút Duyệt/Loại tất cả, bỏ Đã review đưa box thủ công về `unreviewed`, `predict` nhận `imgsz` từ registry.
- **Kiểm tra:** engine pytest — 69 passed (thêm test extraction vượt giới hạn gallery và ghi đè, đổi class trước/sau khi có nhãn, lượt inference chạm biên ở ảnh đơn và batch, `imgsz`); `pnpm build` — thành công; `cargo fmt --check`, `cargo check --locked`, `cargo test --lib` — pass; dispatcher JSON-lines nhận `set_project_classes`.
- **Chưa xác minh:** chưa click-through UI trong app Tauri, chưa chạy Ultralytics/checkpoint thật, chưa build lại portable app.

### 2026-10-24 — Thu gọn về pipeline gán nhãn

- **Thay đổi:** Gỡ toàn bộ phần liên quan tới train model. Xóa tab Huấn luyện, `TrainingWorkspace`, `ProjectDiscovery`, module engine `training.py`/`discovery.py`, các command training/evaluation/Champion-Challenger/discovery/ONNX inspect trong engine và Tauri allowlist, cùng lineage/replay/đóng băng val-test trong `dataset.py` và tab Dataset. Registry và trust flow nhập checkpoint chuyển sang `engine/frameforge/models.py` (`inference_capabilities`, `list_models`, `import_yolo_checkpoint`). Tab Gán nhãn có nút “Nhập model .pt” rõ ràng. Extra Python `train` đổi thành `inference` (torch + ultralytics); bỏ `onnxruntime`, `psutil`, `lap`; script đóng gói smoke-check `inference_capabilities`.
- **Kiểm tra:** engine pytest — 64 passed (venv tạm với numpy/OpenCV/Pillow/PyYAML/pytest, không có torch/ultralytics; test inference dùng fake runtime); `pnpm build` — tsc + Vite thành công; `cargo fmt --check`, `cargo check --locked`, `cargo test --lib --locked` — 2 passed.
- **Chưa xác minh:** Chưa build lại portable app hoặc chạy `scripts/package_engine.py` với runtime mới; chưa click-through UI hay chạy với checkpoint YOLO11n thật. Manifest dataset không còn trường `version`/`parent_*`/`fixed_validation_set`/`frozen_test_set`.

### 2026-10-14 — YOLO11n mặc định và kế thừa imgsz khi fine-tune

- **Thay đổi:** Giữ YOLO11n pretrained `yolo11n.pt` làm nguồn tạo run mới khi không chọn checkpoint fine-tune. Khi chọn checkpoint nội bộ/đã nhập đã xác minh, tự chọn `imgsz` của run/checkpoint; importer ưu tiên metadata checkpoint, đọc `args.yaml` cùng run nếu thiếu và chỉ fallback 640 khi cả hai không có. Toast nhập checkpoint và ghi chú Huấn luyện hiển thị kích thước/nguồn.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 110 passed; `pnpm build` — thành công với 1.922 module; `cargo fmt --check` và `cargo check` — thành công; `git diff --check` — sạch.
- **Giới hạn:** Checkpoint và `args.yaml` không lưu `imgsz` thì kích thước train gốc không thể khôi phục; 640 chỉ là mặc định Ultralytics, không phải kết luận về lịch sử model. Registry cũ thiếu nguồn được đánh dấu chưa xác định. Chưa click-through UI.

### 2026-10-14 — Nhập thư mục làm việc đã chuyển

- **Thay đổi:** Đổi Discovery thành luồng nhập workspace. Path POSIX/Windows cũ được đối chiếu trong thư mục người dùng chọn; engine tạo `data.yaml` riêng và file list local có giới hạn, giữ ảnh/nhãn nguồn nguyên trạng. Preflight đọc metadata import để từ chối workspace bị di chuyển, đường dẫn ngoài scope và ảnh/nhãn qua symlink. UI có thao tác nhập checkpoint riêng với trust flow.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 106 passed trong 11,01 giây; `pnpm build` bằng Node workspace — thành công, 1.922 module; `cargo fmt --check`, `cargo check` và `git diff --check` — thành công.
- **Giới hạn:** UI mới được xác minh bằng TypeScript/Vite build, chưa click-through trong app bundle. Chưa nạp checkpoint ngoài thật; checkpoint được phát hiện vẫn không tự động tin cậy. Video đầu vào giữ giới hạn FHD 1920×1080, không scale.

### 2026-10-14 — Khôi phục dataset khi data.yaml nằm ngoài thư mục dataset

- **Thay đổi:** Khi `path` cũ trong YAML là đường dẫn tuyệt đối và YAML nằm ngoài dataset, tìm trong workspace thư mục duy nhất khớp các split khai báo. Từ chối trường hợp nhiều kết quả, symlink, hoặc lượt tìm kiếm vượt giới hạn độ sâu/số mục; không sửa YAML, ảnh, nhãn hay checkpoint nguồn. Scan chỉ liệt kê `.pt` và giữ trạng thái cần trust.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 108 passed; fixture end-to-end xác nhận scan → chọn dataset → preflight và checkpoint vẫn chưa được hash/nạp. Chưa click-through trong app bundle.

### 2026-10-14 — Nhập checkpoint YOLO11n có xác nhận tin cậy

- **Thay đổi:** Thêm import `.pt` cho YOLO11n detection sau xác nhận cảnh báo mã thực thi. Engine kiểm tra kích thước không quá 2 GiB, task, kiến trúc/scale, class names và SHA-256 trước/sau khi nạp/copy; lưu file trong thư mục riêng, hạn chế quyền, giữ tên/hash/đường dẫn nguồn và đăng ký vào model registry. UI Gán nhãn hiển thị tên checkpoint nhập; Huấn luyện cho phép fine-tune khi class schema trùng dataset. Run tìm thấy bằng Smart Folder Discovery vẫn không được nạp tự động.
- **Kiểm tra:** `pnpm test:engine` — 91 passed; `pnpm build` — thành công; `cargo fmt --check` — thành công; `cargo check` — thành công; `git diff --check` — sạch.
- **Giới hạn:** Importer/fine-tune integration dùng fake Ultralytics runtime; chưa có tệp YOLO11n ngoài phù hợp để click-through inference hoặc training model thật. UI chỉ được kiểm tra bằng TypeScript/Vite build trong lượt này. Giới hạn video giữ nguyên ở FHD 1920×1080; không thêm tùy chọn video độ phân giải cao.
- **Git:** Commit `cefe0ca` (`feat(training): import trusted YOLO11n checkpoints`) đã lưu trên `feature/manual-labeling`. Push tới `origin/feature/manual-labeling` tiếp tục bị chặn do thiếu HTTPS username/credentials (`could not read Username for 'https://github.com': Device not configured`).
- **Bước tiếp:** Dùng checkpoint YOLO11n thật đã nhập hoặc train để kiểm tra luồng inference/review/export/evaluation trong app.

### 2026-10-14 — Bỏ qua object vượt biên crop trong inference

- **Thay đổi:** Bỏ detection box nếu một cạnh nằm cách biên ảnh không quá 1 px; đây có thể là object bị crop hoặc lớn hơn vùng crop. Engine trả số box đã bỏ qua. Nếu toàn bộ box bị bỏ qua, không tạo negative candidate; ảnh vẫn cần người dùng review. UI ảnh hiện tại và batch project hiển thị số lượng.
- **Kiểm tra:** `pnpm test:engine` — 83 passed trong 10,71 giây; `pnpm build` — thành công với TypeScript/Vite; `git diff --check` — thành công. Lệnh dùng Node và Python runtime đóng gói workspace.
- **Giới hạn:** Kiểm tra biên là heuristic; object hợp lệ thực sự chạm mép ảnh cũng bị bỏ qua. Engine behavior được kiểm tra bằng fake YOLO runtime; chưa click-through với checkpoint thật vì registry local không có checkpoint usable.
- **Git:** Commit local `d129744` (`fix(inference): skip crop-edge detections`). Push tới `origin/feature/manual-labeling` thất bại: `could not read Username for 'https://github.com': Device not configured`.

### 2026-11-19 — Công cụ train ngoài repo (`C:\Users\CiyE\Desktop\yolo-train`)

- Không thuộc repo FrameForge. Model export ghi `train_args.imgsz` đúng cỡ, nên FrameForge đọc được `imgsz` qua `overrides` khi nhập (đã kiểm bằng Ultralytics: `best-256.pt` → imgsz 256, kiến trúc `yolo11n`).
- Đã chạy thật trên RX 6600: train auto, fine-tune, export độc lập; 24 test của công cụ pass. Chưa thử với dataset thật của người dùng.

### 2026-11-18 — Audit mã nguồn và dọn build/cache

- **Sửa:** tab Lọc ảnh không còn kẹt thumbnail đang tải khi cuộn/“Hiện thêm” nhanh (đường dẫn chưa tải được yêu cầu lại, lỗi tải hiện “Không đọc được”); khi trích, nhóm ảnh tĩnh được ghi trước khi mở video kế tiếp nên không bị gộp với frame video (test `test_a_still_image_never_joins_the_group_of_the_next_video`); bỏ import thừa (`inference.py`, `test_labelme.py`), CSS không còn dùng và 2 cảnh báo clippy.
- **Kiểm thử:** `pytest engine/tests` 113 pass, `pyflakes` sạch, `cargo clippy --all-targets` 0 cảnh báo, `cargo fmt --check`, `cargo test`, `tsc`, `vite build` pass.
- **Dọn:** xóa `dist/`, `src-tauri/target/` (~4,8 GB), `src-tauri/gen/`, `__pycache__`, `.pytest_cache`, `engine/frameforge_engine.egg-info`. Giữ `node_modules/`, `.venv/`, `.venv-train/`. Lần build tiếp theo biên dịch Rust lại từ đầu.

### 2026-11-18 — Nhận nhiều loại model YOLO

- **Thay đổi:** `import_yolo_checkpoint` bỏ ràng buộc YOLO11n; `yolo_architecture()` chỉ nhận YOLOv8, YOLO11, YOLO26 (cỡ n/s/m/l/x, hậu tố như `-p6`) và từ chối họ YOLO khác, RT-DETR, YOLO-World/YOLOE, task khác detect. Registry kiểm `architecture` thay vì so `YOLO11n`.
- **Kiểm thử:** `pytest engine/tests` (có test nhận YOLOv8/11/26 và từ chối v5/v9/v10/YOLO12) pass với Ultralytics giả lập; `tsc` pass. Chưa nạp checkpoint thật của từng họ model vì `.venv` phát triển không có Ultralytics và máy không có file `.pt`.

### 2026-11-18 — Tab Dataset tự kiểm tra, bỏ chữ giải thích

- **Thay đổi:** `DatasetManager` viết lại: tự gọi `validate_dataset` khi đổi cài đặt, preset dạng chip, mục Nâng cao, tổng kết dính, thư mục xuất nhớ theo dự án. Bỏ ghi chú/ngoặc ở Trích xuất, Lọc ảnh, Gán nhãn; bỏ dòng crop Object-centered/Thủ công chưa khả dụng.
- **Kiểm thử:** `tsc`, `vite build`; xem trong bản debug Windows với dự án mẫu (Dataset tự tính 1 ảnh, mục Không xuất, cảnh báo gập, Nâng cao). Chưa bấm xuất thật từ UI vì hộp chọn thư mục không cho tự động gõ đường dẫn; engine export không đổi và đã có test.

### 2026-11-18 — Rework lọc ảnh trùng/mờ và giao diện

- **Thay đổi:** Lọc trùng khi trích chuyển từ dHash ≤1 bit (gần như không bắt được frame vật thể dịch chuyển nhẹ) sang gộp nhóm theo độ khác biệt thumbnail và giữ crop nét nhất. Thêm `find_similar_images` và tab Lọc ảnh cho ảnh đã có. Gỡ Vite dev server/localhost. Thanh bước đánh số, tăng cỡ chữ toàn app, tinh chỉnh màu nền.
- **Kiểm thử:** `pytest engine/tests` (101 test) pass; `tsc`, `vite build`, `cargo test` pass. Đã mở bản debug trên Windows với dự án mẫu 12 ảnh: bốn tab hiển thị đúng; tab Lọc ảnh quét ra 3 nhóm và 2 ảnh mờ, giữ ảnh có nhãn, đổi Giữ/Bỏ bằng click. Chưa bấm chuyển ảnh vào Thùng rác trong app (đã có test engine của `delete_images`); ngưỡng mặc định 5% chưa hiệu chỉnh trên video thật.
- **Sửa thêm:** engine đọc stdin bằng cp1252 trên Windows nên dự án tên tiếng Việt làm hỏng snapshot phiên; `serve()` giờ ép UTF-8 (test `test_engine_pipe_reads_utf8_whatever_the_windows_code_page`).

### 2026-10-14 — Siết lọc ảnh gần trùng bằng dHash

- **Thay đổi:** Hạ ngưỡng mặc định từ 5 xuống 1 bit trong extraction và negative sampling. Chỉ bỏ crop gần như trùng; tăng ngưỡng mới lọc mạnh hơn. Quota negative 10% là quy tắc lấy mẫu riêng, không do dHash đặt ra.
- **Kiểm tra:** `git diff --check` — thành công. Không chạy test hoặc build trong lượt này.

### 2026-10-14 — Làm rõ ngưỡng dHash

- **Thay đổi:** Giải thích ngay dưới thanh trượt rằng ngưỡng là số bit Hamming tối đa giữa hai hash 64-bit, không phải số ảnh. Hiển thị số crop gần giống thực tế bị lọc trong gallery. Không đổi thuật toán: so sánh với tối đa 4.096 crop đã giữ gần nhất.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 81 passed trong 11,34 giây; TypeScript + Vite production build qua Node runtime đóng gói — thành công, 1.922 modules.
- **Giới hạn:** Số lượng bị lọc phụ thuộc nội dung video và tần suất lấy mẫu; 5 chỉ là ngưỡng giống nhau. Không thêm độ phân giải video cao hơn FHD.

### 2026-10-14 — Batch soak fixture FHD tổng cộng 4 giờ

- **Fixture:** Tạo H.264 1920×1080, 30 fps, dài một giờ; sao chép thành bốn đường dẫn đầu vào và xử lý trong cùng một batch. Crop tâm 320×320, lấy một frame mỗi giây, tắt lựa chọn lọc blur/duplicate; mã vẫn tính điểm blur và dHash cho crop.
- **Kết quả:** Giải mã ước tính 432.000 frame, xuất đủ 14.400/14.400 crop trong 519,16 giây; 0 nguồn lỗi, 0 lỗi ghi, tốc độ tương đương 27,74× thời lượng video. Tổng JPEG 48.064.436 byte; peak RSS 892,3 MiB. Tạo fixture mất 158,6 giây và không tính trong throughput.
- **Giới hạn:** Bốn nguồn là bản sao cùng một fixture ít chuyển động và cùng codec. Một batch chạy 8,7 phút chưa xác nhận soak nhiều giờ theo thời gian thực, hành vi trên footage người dùng hoặc hiệu năng codec khác. Không mở rộng giới hạn nguồn: chỉ dùng FHD.
- **Git:** Ghi kết quả vào commit tài liệu local `docs: record four-hour FHD extraction benchmark`. Push branch `feature/manual-labeling` lên `origin` vẫn bị chặn do thiếu GitHub HTTPS username.

### 2026-10-14 — Champion/Challenger và xác nhận giới hạn FHD

- **Thay đổi:** Thêm state Champion/Challenger trong training registry; validation mới thành Challenger, test không được promote. So sánh yêu cầu cùng fixed validation/fingerprint, class schema, inference/runtime/hardware; xác minh checksum, target tổng/theo class và regression (mặc định tolerance 0). Promote cần thao tác xác nhận; rollback khôi phục Champion trước và lưu lịch sử. Giữ video nguồn tối đa FHD 1920×1080, từ chối nguồn lớn hơn và không scale; `imgsz` training vẫn độc lập.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 81 passed trong 10,65 giây; `pnpm build` qua Node runtime đóng gói — thành công (1.922 modules); `cargo fmt --check`, `cargo check` qua Rust toolchain local — thành công; `git diff --check` — thành công.
- **UI/chưa xác minh:** Mở tab Huấn luyện trong app macOS dev, xác nhận PyTorch 2.14.1, Ultralytics 8.4.177 và MPS sẵn sàng. Registry local có 0 checkpoint nội bộ; do đó chưa click-through đánh giá/promote model thật. Benchmark media tổng hợp mới nhất xử lý batch 4 giờ nguồn trong 519,16 giây; vẫn chưa chạy nhiều giờ trên video thực.
- **Git:** Commit local (`feat: add champion challenger model promotion`) trên `feature/manual-labeling`. Push lên `origin/feature/manual-labeling` bị chặn: `could not read Username for 'https://github.com': Device not configured`.
- **Bước tiếp:** Xác minh trên checkpoint nội bộ thật khi có model khả dụng; sau đó triển khai benchmark/export deployment. Không thêm tuỳ chọn video vượt FHD.

### 2026-10-14 — Fixed-set model evaluation

- Thêm evaluator trong tab Huấn luyện, chỉ nhận checkpoint FrameForge nội bộ đã đăng ký và fixed validation/test từ manifest FrameForge. Trước khi load model, kiểm tra class schema, split membership, SHA-256 toàn bộ ảnh, hash ảnh/label fixed set, cùng leakage fingerprint/group giữa train và evaluation.
- Đo Precision, Recall, F1 (từ Precision/Recall), mAP50, mAP50–95 và metric theo class. Lưu checkpoint/dataset/manifest/fixed-set fingerprints, imgsz, confidence, NMS IoU, batch, thiết bị/hardware, framework, cảnh báo, mục tiêu tổng/per-class và lịch sử vào training registry.
- Mục tiêu quality/deployment là tùy chọn, không đặt ngưỡng mặc định. Checkpoint size được đo; latency/P50/P95/P99/FPS/throughput/memory vẫn `not_measured` đến khi có benchmark triển khai thật. Đánh giá có thể hủy ở ranh giới batch và không lưu kết quả dở dang.
- Kiểm tra lượt này: `./.venv/bin/python -m pytest engine/tests -q` — 75 passed; `pnpm build` — thành công; `cargo fmt --check` và `cargo check` — thành công. Shell không có Node/Cargo trên PATH ban đầu; chạy lại với runtime workspace và Rust toolchain local.
- Chưa xác minh: Ultralytics evaluation bằng checkpoint thật và app bundle click-through; registry local không có checkpoint usable. Frontend chỉ được production-build kiểm tra.
- Git: commit `d1b57c3` (`feat: add fixed-set model evaluation`) đã lưu local trên `feature/manual-labeling`. Push với `git push --set-upstream origin feature/manual-labeling` thất bại do môi trường không cung cấp GitHub HTTPS credentials.
- Bước tiếp: chạy evaluator trên checkpoint nội bộ thật, sau đó xây so sánh Champion/Challenger và promotion history.

### 2026-10-14 — Nối inference vào gán nhãn

- **Thay đổi:** Tab Gán nhãn chọn checkpoint nội bộ đã xác minh và chạy YOLO trên ảnh đang mở. Gợi ý được lưu vào SQLite schema v3 với model ID, checkpoint SHA-256, confidence và trạng thái `needs_review`; duyệt, chỉnh sửa hoặc loại từng box; autosave giữ provenance và các gợi ý AI. Chạy lại cùng checkpoint trên cùng ảnh được mở sau khi loại hết gợi ý trước đó. Engine từ chối box/confidence dạng chuỗi hoặc boolean.
- **Dataset:** Export YOLO bỏ box AI chưa duyệt/bị loại; ảnh chỉ còn gợi ý AI chờ xử lý không được tính là negative. Manifest ghi provenance box được duyệt. Video đầu vào vẫn tối đa FHD 1920×1080; video lớn hơn bị từ chối, không scale.
- **Tệp:** `engine/frameforge/project.py`, `engine/frameforge/dataset.py`, `engine/tests/test_engine.py`, `src/ManualLabeling.tsx` và tài liệu roadmap/sản phẩm.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 57 passed; TypeScript `tsc` và Vite production build — thành công; `cargo fmt --check` và `cargo check` — thành công (dùng Rust toolchain tuyệt đối vì shell không có `cargo`/`rustc` trên PATH); `git diff --check` — thành công. `pnpm tauri build --bundles app` — app macOS 4.33 MiB; JSON-lines health từ engine đã đóng gói trả `status: ok`.
- **Chưa xác minh:** UI inference chưa click-through với checkpoint thật vì training registry hiện không có checkpoint dùng được. Windows chưa được build/kiểm thử.
- **Benchmark giới hạn:** Phép đo video FHD tổng hợp dài một giờ trước đó đạt 3.600 crop trong 132,27 giây, RSS lấy mẫu tối đa 807,3 MiB. Đây là một lượt extraction, không phải soak test nhiều giờ; không đại diện mọi codec.
- **Git:** Commit `f202b4b` (`feat(label): connect verified inference review workflow`) trên `feature/manual-labeling`. Push qua HTTPS thất bại do môi trường không cấp username; thử SSH cũng thất bại vì host key GitHub chưa được xác minh.
- **Bước tiếp:** Nối inference hàng loạt cho các ảnh của project, nạp model một lần mỗi lượt và giữ review từng box.

### 2026-10-14 — YOLO11n inference engine

- **Thay đổi:** Thêm `predict_crops` qua JSON-lines/Tauri, batch tối đa 500 ảnh, NMS/score từ Ultralytics, filter confidence inclusive và class, tọa độ box pixel, kiểm schema model, progress/hủy. Từ chối checkpoint không đăng ký, sai checksum hoặc class schema lệch.
- **Kiểm tra:** `pytest engine/tests -q` — 51 passed; `pnpm build`, `cargo fmt --check`, `cargo check` thành công. Smoke thật: YOLO11n fine-tune 1 epoch trên một fixture tổng hợp train/val bằng CPU, registry xác minh checkpoint; inference một ảnh trên MPS hoàn tất. Kết quả fixture chỉ xác nhận pipeline, không đánh giá chất lượng model.
- **Bundle:** `pnpm tauri build --bundles app` tạo `FrameForge.app` 4.30 MiB; gọi JSON-lines health từ `Contents/Resources/engine/frameforge_engine.py` trả `status: ok` và liệt kê `yolo11n_inference`. Auto-label/review UI chưa có.
- **Bước tiếp:** Kết nối `predict_crops` với ảnh crop sau extraction, lưu AI suggestions kèm model/checkpoint/confidence ở trạng thái Needs Review; không ghi đè manual/reviewed annotations.

### 2026-10-14 — Audit phục hồi và khóa nguồn checkpoint fine-tune

- **Audit:** Đối chiếu code với master prompt v1.0; tạo `TASKS.md` với sáu nhóm trạng thái, phụ thuộc và thứ tự tiếp theo. Giữ nguyên mọi thay đổi đang có trong working tree. Phạm vi video giữ tối đa FHD 1920×1080, không nhận hoặc scale nguồn lớn hơn.
- **Sửa lỗi:** Engine từ chối fine-tune từ tệp `.pt` chưa đăng ký hoặc run quét ngoài. Checkpoint phải đến từ run YOLO11n detection của FrameForge, nằm trong thư mục run, có trạng thái hoàn tất/đã hủy và khớp SHA-256 trong registry. Bổ sung hồi quy cho checkpoint tùy ý, checkpoint external, fine-tune checkpoint hợp lệ và checksum.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 47 passed; `pnpm build` — thành công bằng Node.js runtime đi kèm Codex; `cargo fmt --check` và `cargo check` — thành công; benchmark video FHD một giờ được giữ theo phép đo đã ghi ở mục kế tiếp.
- **Git:** Commit local `85dc842`; push bị chặn vì GitHub HTTPS yêu cầu username nhưng môi trường không cung cấp (`could not read Username for 'https://github.com': Device not configured`).
- **Chưa xác minh:** Chưa click-through discovery/training trên app bundle mới. Session API chưa nối với autosave/restore trong frontend. Inference, auto-label, đánh giá model, resume, export và Windows còn nằm trong roadmap phát triển.
- **Bước tiếp:** Tạo YOLO11n inference adapter chỉ nhận checkpoint đã xác minh, kèm test đầu ra box/confidence/class trên fixture ảnh nhỏ.

### 2026-10-14 — Giới hạn video FHD và benchmark video dài

- **Thay đổi:** Chỉ nhận video có kích thước tối đa 1920×1080. Import, preview và extraction từ chối video lớn hơn, không tự scale; thông báo lỗi đầu tiên được hiển thị trong UI. Giới hạn crop/output FHD được giữ nguyên.
- **Benchmark:** Trên máy macOS hiện tại, engine giải mã fixture H.264 tổng hợp 1920×1080, 30 fps, dài 3.600 giây (108.000 frame); lấy mẫu mỗi giây và xuất crop tâm 320×320 JPG, tắt blur/duplicate filter. Extraction mất 132,27 giây (27,22× nhanh hơn thời lượng clip), xử lý 3.600/3.600 crop, không lỗi; tổng JPG 16,5 MB. RSS process đo được tăng từ 581,4 lên tối đa 807,3 MiB (182 lần lấy mẫu progress). Tệp fixture 10,7 MB; tạo fixture mất 159,53 giây và không tính vào thời gian extraction.
- **Kiểm tra:** `pytest engine/tests -q` — 45 passed; TypeScript và Vite production build — thành công; `git diff --check` — thành công.
- **Giới hạn phép đo:** Nội dung fixture tổng hợp ít chuyển động; kết quả chỉ xác nhận một lượt xử lý video FHD dài một giờ trên máy này, không dự đoán tốc độ cho mọi codec/nội dung và không phải stress test chạy liên tục nhiều giờ. Chưa click-through thông báo từ chối trong app bundle.

### 2026-10-14 — Inference project, negative review và training dataset lớn

- **Thay đổi:** Thêm inference toàn project: nạp model một lần, predict batch 16 ảnh, ghi theo chunk 64 ảnh, kiểm fingerprint ở ranh giới commit và giữ chunk đã lưu khi hủy. Ảnh không có detection trở thành candidate negative có provenance; chỉ export sau khi người dùng xác nhận ảnh trống. SQLite schema v4 migrate từ v1/v2/v3.
- **Training:** Preflight chấp nhận hơn 20.000 ảnh và trên 300 epoch cho mỗi `imgsz`; đặt Patience = 0 để tắt early stopping. Test tổng hợp tạo 20.003 JPEG 320×320 rồi kiểm tra hai job 301 epoch bằng fake trainer trong 9,53 giây. Đây chỉ là xác nhận plumbing/cấu hình, không đo train YOLO thật ở quy mô đó.
- **Giới hạn video:** Chỉ nhận nguồn video tối đa FHD 1920×1080; nguồn vượt chiều rộng hoặc chiều cao bị từ chối tại import, preview và extraction, không tự scale. Nguồn nhỏ hơn giữ nguyên độ phân giải gốc.
- **Kiểm tra lượt này:** `./.venv/bin/python -m pytest engine/tests -q` — 63 passed trong 10,19 giây; `pnpm build` — thành công; `cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check`, `cargo check --manifest-path src-tauri/Cargo.toml` và `git diff --check` — thành công.
- **Chưa xác minh:** Chưa build lại app bundle hoặc click-through inference UI bằng checkpoint thật. Phép đo media một giờ ở mục trước là một lượt extraction, không phải soak test nhiều giờ. Train YOLO thật trên hơn 20.000 ảnh trong hơn 300 epoch vẫn chưa được chạy.
- **Git:** Commit `f6ad23c` (`feat: add batch inference and large dataset support`) đã lưu local. Push `origin feature/manual-labeling` thất bại vì terminal không có GitHub HTTPS username (`could not read Username for 'https://github.com': Device not configured`).
- **Bước tiếp:** Dataset lineage/replay và frozen test set, rồi evaluation cố định và Champion/Challenger.

### 2026-10-14 — YOLO11n training và xác nhận preview

- Thay đổi: Nối tab Huấn luyện vào workspace; thêm preflight dataset, capability detection, đề xuất cấu hình, queue imgsz độc lập, progress/metrics/runtime, hủy tại epoch boundary, registry SQLite và fine-tune từ checkpoint đã đăng ký. Pretrained yolo11n.pt được cache trong app data. Lọc event epoch trùng do validation cuối và giữ metadata job/queue qua progress event.
- Preview: App giữ frame nguồn video FHD 1920×1080, vẽ khung crop 320×320 tại x=800, y=380; UI dùng `preview_frame`, không dùng ảnh crop làm frame preview. Khung cam liền nét giúp thấy rõ ranh giới vùng crop.
- Kiểm tra: pnpm test:engine — 34 passed; pnpm build — thành công; cargo fmt --check, cargo check và git diff --check — thành công; pnpm tauri build --bundles app — thành công. MPS smoke: torch 2.14.1, Ultralytics 8.4.177, Apple M1 Pro, 1 epoch imgsz 64 trên fixture tổng hợp 4 ảnh train + 4 val; run completed, best.pt được lưu và registry ghi thiết bị mps. mAP50=0 trên fixture chỉ phản ánh smoke test, không phải đánh giá chất lượng.
- Giới hạn: Chưa có resume, inference, benchmark hoặc deployment export. Windows/DirectML/RX 6600 chưa kiểm thử. Smoke chạy trực tiếp engine trên venv và fixture tổng hợp; chưa click-through tab Huấn luyện trên bundle.


### 2026-10-13 — Exact Center Crop

- **Thay đổi:** Cài đặt crop W×H chính xác từ tâm frame, crop preview và overlay khóa; thêm preset và kiểm tra kích thước; đo blur/dHash trên crop nguồn; lưu crop rectangle và provenance trong SQLite schema v2.
- **Tài liệu:** Cập nhật README, PRODUCT, agent notes, DESIGN, CHANGELOG và hợp đồng giao diện Extract.
- **Kiểm tra:** `pnpm test:engine` — 21 passed; `pnpm build` — thành công; `cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check` — thành công; `cargo check --manifest-path src-tauri/Cargo.toml` — thành công; `pnpm tauri build --bundles app` — thành công; `git diff --check` — thành công.
- **Giới hạn:** Tạo DMG lỗi trong `bundle_dmg.sh`; Windows vẫn `PENDING_WINDOWS_VALIDATION`.
- **Git:** Commit `1c97231` — `feat(crop): implement exact center crop`; push chưa thành công vì thiếu GitHub HTTPS credentials (`could not read Username`). Remote đã cấu hình là `https://github.com/0xciye/frameforge.git`, nhưng API trả 404 khi kiểm tra unauthenticated nên chưa xác nhận repo public/tồn tại.
- **Bước tiếp:** Thiết lập GitHub authentication để tạo/đẩy remote; sau đó hoàn tất filtering và bắt đầu manual labeling theo roadmap.

### 2026-10-14 — Dataset lineage, replay và fixed evaluation sets

- **Thay đổi:** Export có manifest lineage/version và parent SHA-256; val/test chỉ đóng băng khi cả hai split có ảnh và mọi ảnh đã review. Child xác minh ảnh, nhãn, split, class schema và hash của parent, giữ nguyên byte ảnh cùng labels của fixed val/test, chia dữ liệu mới theo nhóm, và hỗ trợ replay train `all`, `balanced`, `new`. Training preflight, queue và run config nhận dataset version, parent, replay policy và fixed-set IDs.
- **Giới hạn FHD:** Video đầu vào vẫn chỉ tối đa 1920×1080. Không thêm tuỳ chọn video độ phân giải cao hơn; nguồn vượt giới hạn bị từ chối, không scale. `imgsz` training là cấu hình riêng.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 68 passed; `pnpm build` — thành công; `cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check`, `cargo check --manifest-path src-tauri/Cargo.toml` và `git diff --check` — thành công.
- **Chưa xác minh:** Dataset controls đã qua TypeScript/Vite build nhưng chưa click-through trong app bundle. Fixed-set evaluation/Champion-Challenger chưa triển khai. Benchmark một giờ là một lượt extraction trên fixture H.264 tổng hợp FHD; không phải soak test nhiều giờ hoặc mọi codec. Train YOLO thật trên hơn 20.000 ảnh trong hơn 300 epoch chưa chạy.
- **Git:** Commit `7cbae6d` (`feat(dataset): add lineage and frozen evaluation sets`) đã lưu local trên `feature/manual-labeling`. Push bị chặn do GitHub HTTPS yêu cầu username nhưng phiên này không cung cấp (`could not read Username for 'https://github.com': Device not configured`).
- **Bước tiếp:** Triển khai evaluation trên fixed validation/test sets và lưu metric theo từng run trước khi xây Champion/Challenger.

### 2026-10-14 — Tự lưu và khôi phục workspace

- **Thay đổi:** Frontend tự lưu snapshot cục bộ sau debounce và khôi phục project, cài đặt, nguồn/frame đang chọn, thư mục output và tab sau health check. Không hiện hộp thoại phục hồi. Snapshot dùng quyền riêng; nếu `.ffproj` gốc mất hoặc SHA-256 đổi thì mở nội dung phục hồi thành project chưa lưu để tránh ghi đè.
- **FHD:** Giữ nguyên phạm vi đầu vào tối đa 1920×1080. Video lớn hơn bị từ chối ở import/preview/extraction, không scale và không thêm lựa chọn độ phân giải cao hơn. Benchmark gần nhất vẫn là 4 giờ nguồn tổng hợp H.264 FHD, không phải soak test nhiều giờ theo thời gian thực.
- **Kiểm tra:** `pnpm test:engine` — 93 passed; `pnpm build` — thành công; `git diff --check` — sạch. Chưa click-through UI trên app bundle mới.
- **Git:** Commit milestone được lưu local trên `feature/manual-labeling`; remote GitHub chưa xác thực được trong workspace.

### 2026-10-14 — Chặn export và replay nhãn thủ công chưa review

- **Thay đổi:** Dataset validation/export loại toàn bộ ảnh còn box thủ công `unreviewed` và báo số ảnh bị loại. Replay parent bỏ ảnh train cũ có nhãn thủ công hoặc negative chưa review; parent có fixed validation/test chứa box thủ công chưa review bị từ chối.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 96 passed trong 10,53 giây; `pnpm build` — thành công với 1.922 module bằng Node.js runtime đi kèm Codex; `git diff --check` — sạch.
- **Phạm vi video:** Giữ nguyên giới hạn nguồn tối đa FHD 1920×1080; video lớn hơn bị từ chối ở import, preview và extraction, không scale và không thêm lựa chọn độ phân giải cao hơn. `imgsz` training vẫn riêng biệt.
- **Chưa xác minh:** Chưa click-through UI trên app bundle mới. Benchmark media vẫn là fixture H.264 FHD tổng hợp, không phải soak test nhiều giờ trên footage thực.

### 2026-10-14 — Negative sampling cho dataset

- **Thay đổi:** Dataset validation/export có giới hạn negative mặc định 10%, preset 0/5/10/25% hoặc tùy chỉnh 0–100%. Seed cho kết quả tái lập; dHash ≤5 bỏ ảnh negative gần giống. Negative đã thuộc fixed validation/test của parent luôn được giữ và report cảnh báo khi vượt quota.
- **Phạm vi video:** Chỉ nhận nguồn tối đa FHD 1920×1080; video lớn hơn bị từ chối tại import/preview/extraction, không scale và không thêm lựa chọn độ phân giải cao hơn. `imgsz` training vẫn độc lập.
- **Hiệu năng media:** Giữ nguyên benchmark fixture tổng hợp trước đó: bốn bản sao H.264 FHD, tổng 4 giờ nguồn, 14.400 crop trong 519,16 giây, peak RSS 892,3 MiB. Fixture lặp không thay thế soak test nhiều giờ trên footage thực.
- **Kiểm tra:** `./.venv/bin/python -m pytest engine/tests -q` — 98 passed trong 11,11 giây; TypeScript/Vite production build — thành công (1.922 modules); `cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check`, `cargo check --manifest-path src-tauri/Cargo.toml` và `git diff --check` — thành công. Regression xác nhận quota 0% vẫn giữ negative trong fixed val/test.
- **Chưa xác minh:** Chưa click-through giao diện Dataset trên app bundle mới.

## Quy trình thay đổi

Đọc `AGENTS.md`, `PRODUCT.md`, `DESIGN.md` và mục liên quan trong file này trước khi sửa. Sau thay đổi đáng kể, chạy kiểm tra phù hợp, ghi kết quả thật, cập nhật tài liệu và xem lại diff. Không commit môi trường `.venv`, `node_modules`, cache, media người dùng hoặc model weights.

## Windows handoff

Windows chưa được build hoặc xác nhận. Các việc còn lại: xác nhận native dialogs/paths, đóng gói Python và DLL của OpenCV/ONNX Runtime, build Tauri, kiểm tra Windows 10/11, tích hợp DirectML và benchmark trên RX 6600. Chỉ ghi `TESTED_WINDOWS_CI` hoặc `VERIFIED_WINDOWS_HARDWARE` sau đúng loại kiểm thử đó.

## Rà soát repository — 2026-10-14

- Project settings có `settings_version`; khi mở project/session legacy, ngưỡng dHash mặc định 5 được chuyển về 1 đúng một lần. Giá trị người dùng chọn sau đó được giữ qua các lần mở tiếp theo; `extraction_settings` của ảnh cũ không bị thay đổi.
- Repository dùng GNU AGPL-3.0-or-later do tích hợp Ultralytics; README dẫn tới điều khoản hiện hành cho người cần phân phối thương mại hoặc đóng nguồn.
- Xóa `agent.md` và `TASKS.md` vì nội dung lặp lại hướng dẫn chuẩn trong `AGENTS.md` và trạng thái/roadmap trong `DEVELOPMENT.md`.
- GitHub Actions chạy build frontend, engine tests và Rust formatting cho pull request và push lên `main`.
- Kiểm tra local: `pnpm test:engine` — 100 passed; `pnpm build` — thành công; `cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check` — thành công; `cargo check --manifest-path src-tauri/Cargo.toml` — thành công; `git diff --check` — thành công.
- Hosted GitHub Actions của PR #3 — `verify` passed trong 51 giây, gồm frontend build, engine tests và Rust formatting.

### 2026-10-14 — Rà soát source và merge PR #1

- **Source:** Worktree ban đầu sạch tại `8807a5d`; không có thay đổi source chưa commit cần dọn. Rà danh sách file tracked không thấy cache/build, media/model hoặc mẫu token/private key thông dụng. Lượt này chỉ chỉnh tài liệu hướng dẫn publish và ghi nhận trạng thái.
- **GitHub:** Đã cài GitHub CLI arm64 chính thức, xác minh SHA-256 và đăng nhập thành công. Nhánh `feature/manual-labeling` đã push lên `origin`; PR #1 được squash-merge vào `main` (merge commit `1d90c1b`). `main` được đặt làm default branch và local checkout đã fast-forward theo remote. Tại thời điểm merge, PR ở trạng thái `CLEAN`, không có CI checks hoặc branch protection.


### 2026-11-30 — Bản ONNX VALORANT tương thích DirectML

- Tệp ngoài repo: `C:\Users\CiyE\Desktop\sysx_revamp\src\models\onnx\VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx`; giữ nguyên tệp gốc. SHA-256 bản sửa: `cd9a56e75dc682607e88a8f8d754fc413cee7bfbc24bee44e3426ba78a94d4c6`. Báo cáo `.verification.json` cạnh model lưu kết quả inference thật.
- Model gốc có metadata hợp lệ nhưng engine Rust từ chối phần end2end do DirectML không hỗ trợ hết node. Bản sửa cắt nhánh TopK/Gather, đổi tọa độ xyxy sang xywh trước khi nhân stride, xuất float32 `[1,9,33600]`, metadata `end2end=False`; tính toán FP16, toàn bộ 184 tensor weight/bias và 5 class giữ nguyên. FrameForge dùng NMS hiện có. Không sửa source app hoặc thêm công cụ xuất model vào repo.
- Đã kiểm tra nhập và inference 20 ảnh thật trong `Desktop/dataset/valorant` bằng `target/release/frameforge-engine.exe` và engine của `Desktop/FrameForge 2.0.0`; cả hai trả `device_actual=directml`, 30 box ở ngưỡng 0,35. Registry thử nghiệm nằm trong thư mục tạm riêng; không sửa dự án, nhãn hoặc registry sử dụng thật. Checksum xác nhận model gốc không đổi.
- Giới hạn: chưa click-through UI, chưa so sánh độ chính xác với đầu ra end2end gốc; smoke xác nhận nhập/inference thực, không phải đánh giá chất lượng. Không chạy lại test/build toàn app vì chỉ tạo model ngoài repo và bổ sung tài liệu.
