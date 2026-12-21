# Phát triển FrameForge

## Trạng thái hiện tại

| Khả năng | Trạng thái | Ghi chú |
|---|---|---|
| Ứng dụng desktop Rust thuần (`eframe/egui 0.37 + wgpu`) | TESTED_WINDOWS_LOCAL | Giao diện tiếng Việt vẽ trực tiếp bằng GPU (DX12 ưu tiên, fallback Vulkan, không OpenGL), nhúng Inter v4.1 + Lucide; 3 tab (1 Trích ảnh · 2 Gán nhãn · 3 Dataset). |
| Phạm vi pipeline | IMPLEMENTED | Nhập model → nhập ảnh/video → model gắn nhãn → người dùng duyệt/gán lại → lưu dataset. |
| Windows portable Rust thuần (`cargo xtask build`) | TESTED_WINDOWS_LOCAL | Thư mục `target/release/FrameForge/` gồm đúng 3 tệp (`frameforge.exe`, `frameforge-cli.exe`, `DirectML.dll`, ~61,6 MiB); `cargo xtask smoke` xác nhận `health=ok` + GPU DirectML trên RX 6600. Chưa kiểm chứng máy sạch. |
| Backend in-process & worker tách tiến trình | TESTED_WINDOWS_LOCAL | Lệnh ngắn gọi trực tiếp thư viện `frameforge-engine` trên thread pool 3 luồng + hàng đợi ghi tuần tự FIFO; 3 lệnh dài có hủy chạy trên tiến trình con `frameforge.exe --engine-worker` (`CREATE_NO_WINDOW`, `cancel_file`, giới hạn stderr 256 KiB). |
| Nhập media, metadata, preview, timeline | TESTED_WINDOWS_LOCAL | Dialog native (`rfd`), kéo thả, Windows Media Foundation D3D11 + `image`/`zune-png` giải mã trực tiếp sang texture GPU; video tối đa 3840×2160; seek chạy luồng nền bỏ request cũ. |
| Exact Center Crop, preview overlay | TESTED_WINDOWS_LOCAL | Preview hiển thị frame nguồn thật trên texture GPU và vẽ khung cam liền nét (hoặc lưới mảnh) đúng pixel nguồn; đã kiểm chứng trên ảnh chụp bản portable và unit test `grid.rs`. |
| Trích frame, lọc crop, letterbox/grid, JPG/PNG | TESTED_ENGINE | Blur và độ khác biệt (`gray_pixel` khớp OpenCV) tính trên crop nguồn; crop liên tiếp gần giống gộp nhóm, chỉ ghi crop nét nhất; worker `extract_frames` có tiến độ, hủy và xác nhận ghi đè. |
| Lọc AI lúc trích | TESTED_WINDOWS_LOCAL | `ObjectFilter` chạy model DirectML trên từng crop trước khi gộp trùng; chạy thật trên RX 6600 với cắt tâm và lưới. |
| CLI cho agent (`frameforge-cli.exe`) | TESTED_WINDOWS_LOCAL | Chạy thật cả chuỗi trích → gợi ý → sửa/duyệt → xuất trong lúc app mở cùng thư mục. |
| MCP server (`frameforge-cli mcp`) | TESTED_WINDOWS_LOCAL | Thử bằng client tự viết theo đặc tả: kết nối, 17 công cụ, tiến độ, hủy, `ping`, hình ảnh, đóng kết nối. Chưa thử trong Claude hay ứng dụng MCP khác. |
| Dự án SQLite `.ffproj` & sidecar JSON | TESTED_ENGINE | Create/save/load; schema v1/v2/v3 migrate lên v4 khi ghi; đồng bộ 2 chiều với JSON LabelMe cạnh ảnh (`sidecar.rs`); annotation và negative candidate AI lưu provenance/fingerprint. |
| Inference ONNX GPU-only (`onnx_detector.rs`) | TESTED_WINDOWS_LOCAL | `ort` DirectML: chỉ chạy GPU (`disable_cpu_ep_fallback=1`), delay-load `DirectML.dll`, letterbox như Ultralytics, đầu ra thô NMS IoU 0,7; mặc định confidence 35%. Đã chạy thật trên RX 6600 với YOLO26n/s và `VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx`. |
| Auto-label, Gán nhãn thủ công & lớp dự án | TESTED_WINDOWS_LOCAL | Texture GPU mượt (`TextureFilter::Linear` theo X-AnyLabeling), zoom lăn chuột `1,15×`, vẽ box liên tiếp, 8 tay nắm, undo/redo giữ tombstone `rejected`, thêm & xóa lớp (`delete_project_class`), xóa ảnh vào Thùng rác (`Delete`), duyệt/loại AI và xác nhận ảnh trống (`Enter`). Người dùng đã chạy thử trực tiếp trên dự án `valorant` (4.215 ảnh). |
| Dataset validation, negative sampling & YOLO export | TESTED_WINDOWS_LOCAL | Tự chạy `validate_dataset` debounce 250 ms, đối chiếu khớp 100% `data.yaml` + YOLO `.txt` + sidecar `.json` (kiểm chứng 2026-11-30); negative sampling theo seed + dHash ≤1; mục `Ảnh không được xuất` nhảy thẳng sang bộ lọc tab Gán nhãn. |
| Thư mục làm việc tự cập nhật & tùy chọn cục bộ | TESTED_WINDOWS_LOCAL | Mở lại thư mục gần nhất; `notify` theo dõi thêm/chuyển/xóa ảnh; tùy chọn UI (`ui-prefs.json`) ghi nguyên tử theo thư mục. |
| CI GitHub Actions (`windows-latest`) | IMPLEMENTED | `cargo xtask check`, `cargo xtask build`, `FRAMEFORGE_ALLOW_NO_GPU=1 cargo xtask smoke`. |
| Ký executable Windows | NOT_REQUIRED | Chưa ký; chỉ nhắm chạy trên máy Windows phát triển này. |

Các giới hạn chưa kiểm chứng: máy Windows sạch, GPU ngoài RX 6600 và soak test nhiều giờ video thực đa codec.

## Cấu trúc

| Crate | Vai trò |
|---|---|
| `app` | Giao diện `eframe/egui` + `wgpu`. `backend/` gọi engine, `textures.rs` giữ ảnh trên GPU, `state/` giữ dự án, phím tắt và tùy chọn, `ui/` là ba tab. |
| `engine-rs` | Thư viện media, dự án `.ffproj`, sidecar JSON, dataset và inference ONNX DirectML. `examples/make_big_project.rs` tạo dự án 100.000 ảnh tổng hợp để đo. |
| `xtask` | `cargo xtask check`, `build`, `smoke`. |

Lệnh ngắn chạy trong tiến trình app: 3 luồng đọc và 1 luồng ghi tuần tự. `extract_frames`, `predict_crops`, `auto_label_project` chạy ở tiến trình con `frameforge.exe --engine-worker`.

## Lệnh thường dùng

Cần Rust stable với toolchain MSVC.

```powershell
cargo run -p frameforge --release
cargo xtask check
cargo xtask build
cargo xtask smoke
```

`build` dựng `target/release/FrameForge/`. Đo giao diện: `frameforge.exe --project <thư mục> --bench switch|zoom4k|scroll100k --bench-out <tệp.json>`; chụp màn hình: `--tab extract|label|dataset --screenshot <tệp.png>`. Đặt `FRAMEFORGE_APP_DATA` sang thư mục tạm khi đo để không đụng dữ liệu thật.

## Giao thức worker

Mỗi request là một dòng JSON UTF-8 qua stdin:

```json
{"id":"job-1","command":"health","arguments":{}}
```

Dòng tiến độ có `id`, `ok` và `event`; dòng cuối có `id`, `ok` và `data` hoặc `error`. Chẩn đoán ghi ra stderr, không ghi log vào stdout.

## Dữ liệu và giới hạn

- Frame gốc không bị sửa. Ảnh đầu ra được ghi atomically qua tệp tạm; collisions có lựa chọn bỏ qua, đổi tên hoặc ghi đè.
- Video chỉ được nhận khi chiều rộng ≤3840 và chiều cao ≤2160. Import, preview và extraction đều kiểm tra frame giải mã; video vượt một trong hai giới hạn bị từ chối và không tự scale. Video nhỏ hơn giữ nguyên độ phân giải.
- Gộp trùng khi trích: mỗi ô crop giữ một nhóm (chữ ký thumbnail 32×32 của crop đầu nhóm, crop nét nhất và metadata); crop mới khác dưới `similarity_threshold`% thì vào nhóm, ngược lại nhóm cũ được ghi. Nhóm của video được ghi khi hết video; ảnh tĩnh liên tiếp có thể chung nhóm. dHash chỉ còn phục vụ negative sampling trong dataset.
- Center crop dùng `floor((frame - crop) / 2)` và half-open slicing; crop vượt frame trả lỗi rõ ràng. Full-frame letterbox giữ tỷ lệ khi resize; grid giữ kích thước pixel và thêm viền khi cần. PNG mặc định cho trích xuất mới.
- Blur/Laplacian đo trên pixel gốc của crop với bộ đệm Laplacian 16 bit. dHash đo source crop trước output resize/padding. `candidate_crops`, `blurry_crops` và `duplicate_crops` là số liệu crop-level; `candidate_frames` giữ nghĩa frame-level.
- Mỗi ảnh lưu source identity (SHA-256 từ path/size/mtime), frame/timestamp, crop rectangle, sharpness score và extraction settings. Đây là identity fingerprint, không phải content hash.
- SQLite schema v4 thêm provenance model/checkpoint cho annotation AI và bảng candidate âm tính có fingerprint; schema v1/v2/v3 được đọc và migrate khi người dùng ghi. Metadata crop cũ vẫn được giữ.
- Annotation lưu tọa độ pixel ảnh gốc trong SQLite; fingerprint ngăn ghi nhãn lên file ảnh đã bị thay đổi kể từ lúc preview. Undo/redo, xóa và review đi qua cùng hàng đợi ghi dự án để giữ thứ tự autosave.
- Dự án mới bắt đầu với danh sách lớp trống. Dự án cũ giữ lớp và ID đã lưu. Tab Gán nhãn hỗ trợ inference trên ảnh hiện tại hoặc project; thao tác cần project đã lưu.
- `save_ai_suggestions` xác minh lại checkpoint, class schema project và fingerprint ảnh; box được lưu `needs_review` với model ID/checkpoint SHA-256/confidence. Batch project nạp model một lần, predict theo batch 16 và lưu từng chunk 64 ảnh trong transaction; fingerprint được recheck trước commit, ảnh đổi bị bỏ qua, hủy giữ phần đã lưu. Kết quả chỉ gồm box bị bỏ qua sát biên không tạo candidate âm tính; ảnh thực sự không có detection tạo candidate chờ người review.
- `ai_inference_attempts(image_path, checkpoint_sha256)` lưu lượt inference chỉ có box chạm biên; không có foreign key nên `save_project` không xóa, fingerprint khác thì ảnh lại đủ điều kiện. `set_project_classes` chỉ cho nối thêm lớp khi đã có annotation/candidate. Khi thay toàn bộ danh sách, lệnh xóa lượt inference và đưa ảnh reviewed về ready.
- Dataset validator đọc lại ảnh thật, kiểm tra kích thước so với project, class ID và box hữu hạn/còn trong biên. Chỉ box thủ công, AI `reviewed` và negative candidate được người dùng xác nhận mới được export; pending/rejected bị loại, ảnh pending không trở thành negative dù có trạng thái reviewed. Manifest ghi provenance candidate.
- Split theo source gom toàn bộ frame/crop cùng video; split theo segment dùng timestamp hoặc frame/FPS. Ảnh có SHA-256 trùng nội dung luôn được gộp cùng nhóm split. Khi số nhóm độc lập ít hơn số split được bật, báo cảnh báo và chỉ gán các nhóm có sẵn.
- YOLO export tạo thư mục phiên bản mới nguyên tử dưới thư mục người dùng đã chọn, sao chép ảnh gốc và xác minh SHA-256 sau khi sao chép; nhãn dùng `class x_center y_center width height` chuẩn hóa 8 chữ số thập phân. `manifest.json` lưu mapping class, split, fingerprint, hình học crop và provenance nguồn. Export không sửa project/ảnh nguồn.
- Hạn mức frame áp dụng tổng trên các nguồn đã chọn. Extraction trả `images` (metadata mọi ảnh đã ghi); ảnh có `overwritten=true` bị app reset nhãn. Gallery tự giải mã thumbnail lên texture GPU.
- Registry model nằm ở `<App Data>/training/registry.sqlite3`; model nhập được sao chép vào `<App Data>/training/imported/<id>/weights/model.onnx`. Cỡ ảnh inference lấy từ shape đầu vào của model.
- `predict_crops` chỉ dùng model đã đăng ký, còn khớp SHA-256 và có class schema khớp. Nó trả box `xyxy` theo pixel ảnh gốc, lọc `score >= threshold` (mặc định 35%), bỏ box cách biên crop không quá 1 px và áp luật một object một box mỗi lớp (`box_rules.rs`).

## Đo hiệu năng media

Batch tổng hợp 4 giờ nguồn FHD: bốn bản sao của cùng một fixture H.264 dài một giờ, mỗi nguồn 1920×1080 ở 30 fps. Engine giải mã xấp xỉ 432.000 frame, lấy mẫu mỗi giây và ghi 14.400 crop tâm 320×320 JPG. Một tiến trình hoàn tất trong 519,16 giây (27,74× tổng thời lượng nguồn), không có lỗi; output 48.064.436 byte và peak RSS 892,3 MiB. Fixture tạo mất thêm 158,6 giây, không tính vào thời gian extraction. RSS mẫu tăng nhẹ từ khoảng 855 MiB lên peak 892,3 MiB trong suốt batch.

Đây là một lượt chạy khoảng 8,7 phút với nội dung tổng hợp lặp lại và một codec. Kết quả xác nhận batch dài theo thời lượng nguồn; chưa xác nhận soak nhiều giờ theo thời gian thực, video người dùng, nội dung đa dạng hoặc codec khác. Đây là media extraction benchmark, không phải model deployment benchmark.

## Số đo hiện tại

i3-12100F, RAM 15,9 GB, RX 6600, Windows 11, dự án `valorant` 4.215 ảnh:

- RAM khi mở dự án: 212–230 MB working set, CPU rảnh 0,00 s, một tiến trình.
- Khởi động tới khi ảnh hiện: khoảng 0,65 s.
- Chuyển ảnh kế tiếp: p50 4,2 ms. Khung hình UI khi cuộn/zoom: p95 dưới 1 ms.
- Trích video VP9 4K60: đoạn 3 s ở giây 150 mất 1,9 s; cả video 3,7 phút lấy 1 crop/giây mất 88 s.

## Nhật ký

### 2026-12-21 — Mỗi ảnh một tệp nhãn

- **Lỗi:** `a.png` và `a.bmp` dùng chung `a.json`, nên ảnh lưu sau ghi đè box của ảnh lưu trước trong JSON, và thư mục không mở lại được (`UNIQUE constraint failed: annotations.annotation_id`). Chép ảnh kèm JSON sang tên khác cũng gây lỗi này. Xóa một ảnh thì JSON dùng chung vào Thùng rác theo.
- **Sửa:** `LabelFiles::find` chọn tệp nhãn: `a.json` thuộc ảnh nó ghi tên, ảnh còn lại dùng `a.bmp.frameforge.json`. Box có ID đã thuộc ảnh khác được cấp ID mới. Thư mục đã bị lỗi mở lại được, box lấy từ cơ sở dữ liệu.
- **Kiểm chứng:** fmt, clippy, test (app 55, engine 44), `build`, `smoke` pass; ba test mới trượt trên mã cũ. Mở bản sao 94.191 ảnh mất 4–5 giây như trước. Chưa thử xóa ảnh trùng tên thật vào Thùng rác, đã thay bản portable đang dùng.

### 2026-12-21 — Ghi nhãn hàng loạt nhanh hơn, có tiến độ

- **Lý do:** duyệt 94.191 ảnh mất khoảng 4 phút và app không cho biết đã tới đâu.
- **Nguyên nhân:** 96% thời gian là flush từng tệp JSON; tệp nhãn của ảnh trống (khoảng 300 byte) còn chậm gấp 6 lần vì NTFS cất trong MFT.
- **Sửa:** ghi theo lô 512 tệp, mỗi lô một lần flush ổ trước khi thay tệp cũ; tệp nhỏ có cụm đĩa riêng. Duyệt hàng loạt và xóa lớp hiện số ảnh đã ghi trên tổng số.
- **Kiểm chứng:** fmt, clippy, test (app 55, engine 41), `build`, `smoke` pass. Bản sao tệp nhãn VALORANT, 94.191 ảnh: duyệt từ 210 giây còn 50 giây. Chụp cửa sổ app lúc đang duyệt và xóa lớp trên 12.000 ảnh (lệnh do mã thử tự gọi, chưa bấm tay). Đã thay bản portable đang dùng.

### 2026-12-21 — Xóa lớp nhanh và sạch

- **Lỗi:** xóa một lớp không có box vẫn ghi lại cả 71.264 tệp JSON (khoảng 2,5 phút), vì digest của mỗi ảnh gồm cả danh sách lớp. Xóa lớp có box thì box còn trong JSON như nhãn lạ, thêm lại lớp cùng tên là box cũ hiện lại.
- **Sửa:** `db_digest` tính theo tên lớp của từng box. `delete_project_class` tự ghi JSON của những ảnh mất box và bỏ shape của lớp đó (`write_without_class`); tệp không ghi được thì app báo lỗi (`json_errors`).
- **Kiểm chứng:** fmt, clippy, test (app 55, engine 40), `build`, `smoke` pass. Bản sao tệp nhãn VALORANT: 15.000 JSON của công cụ khác, xóa lớp trống từ 15.000 tệp bị ghi lại còn 0 tệp; trên 94.191 ảnh, xóa hai lớp có 2.429 và 10.723 box mất 10,1 và 12,6 giây, không còn nhãn cũ trong JSON. Duyệt cả 94.191 ảnh trên bản sao mất 215 giây. Chưa bấm thử trong cửa sổ app, đã thay bản portable đang dùng.

### 2026-12-21 — Ảnh đã xuất giữ nguyên tập

- **Lý do:** thêm ảnh rồi xuất lại thì cả bộ bị chia lại, nên model train tiếp được chấm trên ảnh nó đã học.
- **Sửa:** nhớ tập của từng ảnh đã xuất, chỉ chia ảnh mới (`keep_exported_splits`, `follow_kept_images`, `split_groups` với `later_batch`). Thêm `--keep on|off` và ô “Giữ tập của ảnh đã xuất”.
- **Kiểm chứng:** `cargo xtask check` (app 55 test, engine 39), `build`, `smoke` pass. Thử ba vòng trên bản sao 20.000 ảnh VALORANT: 16.700 ảnh cũ không ảnh nào đổi tập, 3.000 ảnh mới liền nhau chia 2.400/296/304. Chia lại từ đầu như trước thì 68% ảnh Val/Test của vòng hai là ảnh Train của vòng một. Đã thay bản portable; chưa bấm thử ô mới trong cửa sổ app.

### 2026-12-21 — Cỡ ít ảnh cũng chia đúng tỷ lệ

- **Lỗi:** cụm luôn dài 100 ảnh, nên 204 ảnh 1920×1080 chỉ thành ba cụm và nằm trọn trong Train.
- **Sửa:** `loose_blocks` rút ngắn cụm theo số ảnh của từng cỡ (khoảng 20 cụm mỗi cỡ, từ 100 ảnh trở lên).
- **Kiểm chứng:** `cargo xtask check` (app 55 test, engine 38), `build`, `smoke` pass. Bộ VALORANT sau khi cắt 204 ảnh FHD thành 640×640 không còn cỡ nào ít ảnh, nên trường hợp này chỉ được kiểm bằng unit test; bốn cỡ và bốn lớp của bộ đó được 80–82% / 9–10% / 9–11%. Đã thay bản portable; chưa mở tab Dataset trong cửa sổ app.

### 2026-12-21 — Chia tập cho ảnh không lấy từ video

- **Lỗi:** mỗi ảnh chép vào thư mục được tính là một nguồn riêng, nên khung hình liền kề rơi vào cả Train lẫn Val. Trên bộ VALORANT 71.264 ảnh có box, 79,7% ảnh Val/Test có một ảnh Train chụp cách không quá 1 giây.
- **Sửa:** ảnh không lấy từ video chia theo cụm tối đa 100 ảnh liền tên; ảnh giống nhau (dHash ≤2) dồn về một tập; chọn tập cho nhóm cân cả kích thước ảnh và lớp. Cùng bộ đó còn 1,9% (trong 5 giây: 90,5% còn 6,2%); mỗi lớp và mỗi cỡ từ 256 tới 640 được 80–83% / 9–10% / 9–11%. Cùng seed, bản này chia tập khác bản cũ.
- **Giới hạn:** dựa vào tên ảnh theo thứ tự chụp; tên ngẫu nhiên chỉ còn dHash giữ. Cỡ có dưới 100 ảnh không được chia riêng.
- **Kiểm chứng:** `cargo xtask check` (app 55 test, engine 37), `build`, `smoke` pass. `check` trên 94.191 ảnh mất 35 giây lần đầu (tính dHash), 8,6 giây các lần sau; xuất thử 71.264 ảnh qua CLI. Đã thay bản portable; chưa mở tab Dataset trong cửa sổ app.

### 2026-12-21 — Dọn mã lần hai

- Không đổi cách app chạy. Engine chỉ còn mở những module app cần (`box_rules`, `media`, `project_store`, `sidecar`, `util`, `workspace`), nên trình biên dịch tự báo hàm không ai dùng. Gộp phần lặp: đọc cài đặt xuất dataset (`DatasetOptions`), đọc ảnh và nhãn từ cơ sở dữ liệu (`load_images`), kiểm tra tệp dữ liệu (`resolve_project`), câu lệnh thêm box (`INSERT_ANNOTATION`), hoàn tác/làm lại, duyệt gợi ý (`settle_suggestions`), tên phím tắt. Bỏ một nhánh không bao giờ chạy của nút Duyệt ảnh; màu lặp chuyển vào `theme.rs`.
- **Kiểm chứng:** `cargo xtask check` (app 55 test, engine 36). Chưa build lại bản portable.

### 2026-12-21 — Tắt app là tắt hết

- Người dùng thấy hai dòng “FrameForge Dataset Workstation” còn chạy sau khi tắt app: đó là MCP server do Claude mở (`frameforge-cli.exe mcp` và `frameforge.exe --cli mcp`), sống theo phiên Claude. Để không nhầm và không có tiến trình sót: mọi tiến trình con vào Job Object kill-on-close, `frameforge-cli.exe` có tên “FrameForge CLI”.
- **Kiểm chứng:** bản release: kill `frameforge-cli.exe` thì tiến trình con chết theo; mở rồi đóng cửa sổ app không còn tiến trình nào. `cargo xtask check` qua (app 55, engine 36). Chưa thử kill app giữa lúc đang trích ảnh.

### 2026-12-21 — Bấm thử giao diện Studio

- Bấm tay cả ba tab trên bản release (2 clip VALORANT, 40 ảnh), cửa sổ toàn màn hình và cửa sổ hẹp (khoảng 1030 điểm ở tỷ lệ 132%). Sửa: nút **Duyệt ảnh** bị tắt khi ảnh còn gợi ý AI dù `Enter` vẫn duyệt được, giờ nút làm đúng như `Enter`; gõ `#5` rồi `Enter` không mở ảnh 5 (ô một dòng mất focus ngay khi nhấn `Enter`); **Bỏ lọc** chỉ bỏ ô lọc mà giữ lối tắt, giờ về Tất cả ảnh; đổi bộ lọc mà ảnh đang mở không còn trong danh sách thì mở ảnh đầu danh sách (duyệt ảnh thì không nhảy); hàng lọc tab Gán nhãn xuống hai dòng khi thẻ giữa hẹp hơn 820 px; tên lớp viết hoa chữ đầu ở cả thanh bên và tab Dataset.
- **Kiểm chứng:** `cargo xtask check` (app 55 test, engine 36), bấm thử menu thư mục, nhóm ảnh trích theo video, mọi lối tắt và ô lọc, tìm `#N`, vẽ box, hoàn tác/làm lại, duyệt tất cả, bảng phím tắt, ẩn nhãn, lọc theo video, tab Dataset và nút nhảy sang ảnh bị loại. Chưa thử tỷ lệ giao diện khác, trình đọc màn hình, nút xóa ảnh và xuất dataset thật trong lần này.

### 2026-12-21 — Giao diện Studio

- Người dùng chê ba bản nháp đầu, chọn **Studio** trong ba bản nháp vòng hai. Đổi bảng màu, nút, ô chọn, thẻ bo góc; thanh bên mới thay thanh trên, thanh bước và thanh trạng thái; dựng lại tab Gán nhãn (bỏ danh sách ảnh bên trái, thêm thanh nút nổi và dải ảnh ngang); tab Trích ảnh tách Video nguồn, Ảnh tự thêm và Ảnh trích theo từng video.
- **Kiểm chứng:** `cargo xtask check` (app 54 test), chụp cửa sổ thật cả ba tab với 2 clip VALORANT, 39 ảnh trích và một ảnh tự thêm. Bấm thử tay ở mục kế trên.

### 2026-12-21 — Audit pipeline và bộ lọc

- **Mất ảnh:** hai video trùng tên ở hai thư mục con dùng chung tên ảnh, nên ảnh bị bỏ hoặc ghi đè. Mẫu thử 2 clip 10 giây: 15/16 ảnh trước khi sửa, 16/16 sau khi sửa.
- **Chia tập:** một clip 30 giây từng ra 12/0/0; nay 9/1/2 với mức 80/10/10. Trước đó ba nhóm đầu luôn chia mỗi tập một nhóm bất kể to nhỏ.
- **Lỗi khác đã sửa:** lớp bắt buộc còn giữ khi đổi thư mục; “Tất cả” chọn luôn ảnh đã trích; hàng nút dưới video bị che; nút không có tên cho trình đọc màn hình.
- **Thêm:** bộ lọc và sắp xếp ảnh, lọc danh sách video và ảnh, bỏ đối tượng nhỏ khi lọc AI. Cùng seed, bản này chia tập khác bản cũ.
- **Kiểm chứng:** `cargo xtask check` (app 54 test, engine 36). Chạy thật qua CLI trên clip VALORANT và CS2; xem ảnh chụp cửa sổ app. Chưa bấm tay các ô lọc, chưa thử với trình đọc màn hình.

### 2026-12-20 — Viết lại câu chữ

- Viết lại khoảng 180 câu trong giao diện và hơn 200 câu lỗi, lưu ý của engine theo một bộ từ thống nhất (xem `AGENTS.md`). Tên lệnh và tham số CLI giữ nguyên.
- Ô “Đến” và “Tối đa” hiện “Hết video” và “Không giới hạn” thay vì số 0. Nút duyệt ghi “Duyệt ảnh” khi chưa duyệt và “Đã duyệt” khi đã duyệt. Ảnh AI không thấy đối tượng ghi “AI không thấy gì” trong danh sách thay vì “1 AI”.
- **Kiểm chứng:** xem ảnh chụp cửa sổ thật của ba tab và bảng phím tắt với 12 ảnh trích từ clip VALORANT. Chưa xem từng hộp thoại xác nhận và từng câu lỗi trong app, chưa xem ở cửa sổ hẹp.

### 2026-12-20 — Bảng phím tắt và CI

- Bảng phím tắt chỉ cao hơn một dòng: cửa sổ đặt chiều cao 0 nên danh sách co về mức tối thiểu 64 px của egui. Nay danh sách dùng hết chiều cao cần thiết, chia hai cột, chữ và ô phím to hơn.
- CI của `bf5055c` đỏ vì một test so đường dẫn tạm dạng ngắn (`RUNNER~1`) với đường dẫn đầy đủ engine trả về. Lỗi của test, không phải của app; đã tái hiện bằng junction rồi sửa.
- **Kiểm chứng:** xem ảnh chụp cửa sổ app thật ở 1920×1009; cửa sổ hẹp chỉ có test. Chưa bấm đổi phím bằng chuột trong bảng mới.

### 2026-12-20 — Dọn mã

- Bỏ nhánh không phải Windows trong engine, hai bản chép của `is_image_ext`, hai icon và các trường không ai đọc, danh sách `capabilities` trong `health`, và lệnh engine `relocate_images` (đồng bộ thư mục vẫn tự tìm ảnh đã chuyển chỗ).
- `cargo xtask check` nay lint cả engine; trước đó chỉ lint `app` và `xtask`, nên engine còn 54 cảnh báo. Đã sửa 50, tắt 4 cảnh báo về kiểu dữ liệu dài (`type_complexity`).
- Bỏ `PRODUCT.md`, `DESIGN.md`, `CHANGELOG.md` vì trùng `AGENTS.md` và nhật ký này; điều chỉ có ở đó đã chuyển sang `AGENTS.md`.
- **Kiểm chứng:** `cargo xtask check` (app 50 test, engine 34), `build`, `smoke` pass. Bản portable chép sang thư mục khác: trích có lọc AI 8 ảnh từ clip VALORANT 59 giây, gợi ý, duyệt, xuất 7 ảnh, mở được cửa sổ app. Chưa bấm tay trong cửa sổ.

### 2026-12-20 — MCP server và hoàn thiện CLI

- **Một bảng lệnh:** `app/src/cli/spec.rs` khai báo lệnh và tham số; dòng lệnh, `help` và schema MCP sinh từ đó.
- **Lệnh mới:** `settings`, `delete`, `delete-class`, `delete-model`; `boxes --update`; `label` cho riêng vài ảnh; `boxes --approve/--reject all` xử lý cả gợi ý ảnh trống. `delete` không nhận `--filter all`.
- **Lỗi đã sửa:** app đang mở không cập nhật cài đặt trích xuất khi lệnh bên ngoài đổi nó.
- **Kiểm chứng:** `cargo xtask check` (app 50 test, engine 34), `build`, `smoke` (gồm CLI và `tools/list`) pass. Chạy thật qua MCP trên clip VALORANT 59 giây với app mở cùng thư mục: trích có lọc AI 31 ảnh trong 14,8 giây, gợi ý, xem, sửa, duyệt, xóa, xuất; `ping` trả lời ngay trong lúc trích; client mất giữa lúc trích thì server tự thoát sau 5,7 giây.

### 2026-12-20 — Lọc AI lúc trích và CLI cho agent

- **Lọc AI:** model xem từng crop đã qua bộ lọc mờ, trước khi gộp trùng. Hai clip VALORANT 1080p (118 giây, model `YOLO26n_heavy` 640, ngưỡng 35%): 243 → 54 ảnh, 25,8 → 31,0 giây. Cả 45 ảnh mà gợi ý AI thấy đối tượng khi không lọc đều còn đúng frame đó khi lọc. Chế độ Lưới 640: 728 ô trong 32 giây.
- **Giới hạn do model:** model này hay nhận nhầm tâm ngắm là `body`. Trong 51 ảnh có gợi ý, số ảnh chỉ có box nhỏ ở tâm ngắm: 7 ở ngưỡng 35%, 2 ở 50%, 0 ở 70%; đổi lại ngưỡng cao giữ ít ảnh hơn (34 ở 50%, 27 ở 70%).
- **CLI:** `frameforge-cli.exe` gọi `frameforge.exe --cli`. Tắt CLI giữa chừng không để lại tiến trình nào.
- **Lỗi đã gặp:** app đang mở không thấy ảnh CLI vừa duyệt, vì app chỉ nạp lại khi lần đồng bộ của chính nó có thay đổi. CLI giờ báo qua `.frameforge/changed-by-cli`.
- **Kiểm chứng:** `cargo xtask check` (app 47 test, engine 34), `build`, `smoke` (gồm gọi CLI) pass. Phần “Lọc bằng AI” đã xem trong cửa sổ app; chưa bấm từng nút của phần này bằng chuột.

### 2026-12-19 — Bộ lọc mờ hợp với nhiều game và 4K

- Chạy thử trên VALORANT và Delta Force 4K60 cùng sáu clip CS2 cho thấy bộ lọc của mục dưới bỏ phần lớn ảnh nét: 70% khoảng lấy mẫu của VALORANT 4K bị bỏ, và gần như mọi ảnh CS2 bị bỏ đều nét, nhiều ảnh có địch.
- Nguyên nhân: `motion_clarity` so năng lượng gradient của cả bề mặt, nên bê tông và bóng đổ bị coi là nhòe khi camera quay. CS2 tụt từ 0,29 xuống 0,12 chỉ vì quay. `edge_crispness` chỉ đo các cạnh gắt nhất: CS2 cho 1,00 ở mọi tốc độ.
- Thêm 276 nhãn mắt thường (4K và CS2). Nhãn "nhòe" cũ được xem lại ở kích thước thật: 33 trong 47 ảnh chỉ mềm một phần, chuyển sang nhóm lưng chừng và không tính. Nhãn dùng để so: 25 nhòe, 488 nét.
- Nhóm chỉnh ngưỡng: bắt 19/19 → 17/19 ảnh nhòe, mất 49% → 15% ảnh nét. Nhóm giữ riêng (hai đoạn 4K, hai clip CS2, một clip VALORANT): 6/6 → 6/6, mất 62% → 10%. Nhóm giữ riêng có góp phần chọn giữa vài luật gần ngang nhau, và chỉ có 6 ảnh nhòe.
- "Độ nét tối thiểu" tính theo 1080p, giảm còn 1/4 ở 4K: trước đó ngưỡng 20 một mình đã loại 39–52% khoảng lấy mẫu của VALORANT 4K.
- Ảnh ghi ra với cài đặt mặc định: VALORANT 4K 384 → 1.026, Delta Force 4K 1.062 → 2.395, sáu clip CS2 198 → 371. Xem ngẫu nhiên 48 ảnh mỗi video 4K: không ảnh nào nhòe cả cảnh, hai ảnh Delta Force hơi mềm.
- Giới hạn: khi quay nhanh ở 4K vẫn bỏ nhầm khoảng 30% ảnh nét; còn lọt vài ảnh tường trơn. Letterbox từ nguồn 4K chậm hơn khoảng 24% (19 → 24 s cho 8 s video), cắt tâm không chậm hơn.

### 2026-12-19 — Trích xuất: ảnh nét và đa dạng trên nhiều video

- Bản cũ chấm 8 frame mỗi khoảng (4 với Lưới/Letterbox) bằng phương sai toàn ảnh: súng, ống ngắm đứng yên kéo điểm frame nhòe lên (một frame nhòe được 371 điểm, tường bê tông nét 83). Nay chấm mọi frame bằng `motion_clarity`, và camera quay càng nhanh thì ảnh càng phải nét (`BlurGate`).
- Nhãn bằng mắt: 480 frame của 9 video YouTube 1080p60 (6 VALORANT, 3 Delta Force), 388 nhãn rõ ràng và có số đo. Ngưỡng tuyến tính chỉnh trên ba video đầu bắt 45/47 ảnh nhòe nhưng bỏ 45% ảnh nét và chỉ giữ 42% số cảnh khác nhau. Ngưỡng theo lũy thừa bắt 38/47 và bỏ 19% ảnh nét.
- Nhiều ảnh nhòe còn lọt được chọn ngay khung thứ 9 sau cú kéo, khi bộ nhớ chuyển động vừa hết mà hình vẫn nhòe. Tốc độ nay giảm một nửa sau mỗi 6 frame, hệ số ngưỡng tăng từ 0,42 lên 0,46: bắt 45/47, bỏ 39% ảnh nét (người dùng ưu tiên không có ảnh mờ). Xem bằng mắt 432 ảnh ngẫu nhiên từ 9 video: khoảng 4 ảnh hơi mềm, kể cả bảng điểm đang chuyển cảnh.
- Chống trùng so cả với ảnh cũ của video: ảnh lặp ở đoạn nhiều menu túi đồ giảm từ 24% xuống 15%, trong khi ảnh có địch vừa xuất hiện được giữ. Cùng cảnh lệch tối đa 60 px (trên crop 320) cũng được gộp. Trước đây ảnh mới chỉ so với ảnh đầu nhóm, nên ảnh ghi ra có thể giống hệt ảnh kế tiếp.
- Video tổng hợp biết trước frame nét: chọn đúng 9/20 → 20/20 khoảng, từng ô lưới 2/20 → 20/20. Tốc độ khoảng 10 lần thời gian thực ở 1080p60, crop 320.
- Mọi video H.264 1080p từng bị đọc thành 1088 hàng (kích thước mã hóa). Letterbox 1920×1080 vì vậy bị co, chỉ còn 68% năng lượng chi tiết; cắt tâm lệch 4 px; hàng ô lưới cuối và đường CPU dính 8 hàng rác. Nay đọc `MF_MT_MINIMUM_DISPLAY_APERTURE`: chênh trung bình so với FFmpeg 12,75 → 0,18 mức màu (Letterbox), đường GPU và CPU cho kết quả như nhau.
- Siết ngưỡng nét thêm không giảm tỉ lệ ảnh nhòe (1,7% → 1,8% ảnh có nhãn khi số ảnh giảm 41%), nên giữ mức hiện tại.
- Giới hạn: còn khoảng vài phần trăm ảnh mềm, chủ yếu ở Delta Force (có nhòe chuyển động, ống ngắm, video nén mềm). Media Foundation không đọc được MP4 phân mảnh (DASH tải thẳng từ YouTube, "Video không có frame đọc được"); ghép lại bằng `ffmpeg -c copy` thì đọc được.
- **Kiểm chứng:** `cargo xtask check` (app 45 test, engine 32), `build`, `smoke` pass. Dừng giữa chừng qua worker thật: ảnh đã ghi giữ đủ nguồn, không còn tệp dở. Chạy lớp `FrameForgeApp` thật không cửa sổ bằng sự kiện chuột egui và engine thật (bài thử tạm, không giữ trong repo): trích 2 video, dừng giữa chừng, đồng bộ thư mục. Cửa sổ thật chỉ mới chụp ảnh, chưa bấm tay.

### 2026-12-01 — Di chuyển box vừa vẽ, không mất box đang vẽ

- Lưu một box vốn mất khoảng 11 ms (đo trên bản sao 7.950 ảnh); box mất là do phím class, `D`, `Enter`… hoặc chuột phải trước khi nhả chuột làm app bỏ thao tác dở. Nay `finish_gesture` lưu nó trước rồi mới chạy phím.
- Box vừa vẽ được chọn; kéo trong box đang chọn là di chuyển. Cả dòng trong danh sách box bấm được (trước chỉ phần chữ, bấm lệch rồi `Delete` là xóa ảnh).
- **Kiểm chứng:** `cargo xtask check` (app 40 test, engine 23), `build`, `smoke` pass. Test chạy cả tab Gán nhãn không cửa sổ bằng sự kiện chuột/phím thật của egui; chưa thử tay trên cửa sổ thật.

### 2026-12-01 — Delete xóa ảnh nhanh

- `Delete` khi không chọn box xóa ảnh ngay vào Thùng rác; bỏ `Shift+Delete` (egui đổi thành `Event::Cut` nên chưa từng chạy). Ảnh rời danh sách trước khi engine xong để xóa liên tiếp không phải chờ.
- **Kiểm chứng:** `cargo xtask check` (app 38 test, engine 23), `build`, `smoke` pass. Bản release trên 6 ảnh tạm: nhấn 1 lần còn 5, hai lần cách 150 ms còn 3. Giữ phím và `Delete` ngay sau khi xóa box chỉ có unit test.

### 2026-12-01 — Thư mục ảnh là dự án, tự cập nhật

- Trước: ảnh dán vào thư mục không hiện cho tới khi bấm thêm thư mục media, và phải quản lý tệp `.ffproj`. Nay `open_workspace`/`sync_workspace`/`save_workspace` (`engine-rs/src/workspace.rs`) giữ dữ liệu trong `.frameforge` ẩn, `FolderWatcher` (`app/src/watcher.rs`, crate `notify 8`) báo thay đổi. Bỏ Mới/Lưu/Nhập ảnh, hộp thoại nhập JSON, snapshot phiên và module `session.rs`.
- Đồng bộ ghi sau khi quét thư mục; thư mục ẩn và dataset đã xuất không bị quét. Nguồn trong thư mục do engine quản lý nên lưu cài đặt không ghi đè danh sách mới.
- **Kiểm chứng:** `cargo xtask check` (app 37 test, engine 23), `build`, `smoke` pass. Bản sao dự án thật 5.460 ảnh/10.448 box (đường dẫn trong bản sao đã đổi): chuyển `.ffproj` vào `.frameforge`, số ảnh, box, lớp giữ nguyên. App chạy thật trên bản sao: chép thêm 7 ảnh thì 5.460 → 5.467, xóa thì về 5.460; thư mục mới 6 ảnh, thêm thư mục con 6 ảnh thành 12; đóng app và mở lại đúng thư mục. Chưa thử ổ mạng và chưa chạy trích video trong thư mục mới bằng giao diện.

### 2026-11-30 — Thanh cuộn danh sách

- Danh sách Nguồn media, thiết lập trích xuất, công cụ gán nhãn và tab Dataset đặt nội dung rộng hơn vùng cuộn nên thanh cuộn bị đẩy ra ngoài; tay nắm cũng gần trùng màu nền. Nay nội dung theo `ui.available_width()`, thanh rộng 9 px, tay nắm sáng hơn.
- `show_rows` cộng thêm 6 px `item_spacing` cho mỗi dòng nên danh sách hụt ở cuối và danh sách ảnh cuộn lệch: ảnh 3.901/4.214 mở ở dòng 3.472. Nay đúng dòng.
- **Kiểm chứng:** `cargo xtask check` (app 37 test, engine 21), `build`, `smoke` pass; so ảnh chụp app trước/sau với dự án thử 4.214 nguồn. Chưa kéo thanh cuộn bằng chuột thật.

### 2026-11-30 — Duyệt cả ảnh không nhãn, ảnh trống tính theo ảnh có box

- `review_images` duyệt cả ảnh không có box và xác nhận candidate âm tính khi SHA-256 tệp khớp fingerprint. Giữ lại ảnh đã đổi/mất (`skipped_changed_count`), ảnh mà mọi box chạm biên crop hoặc người dùng đã loại candidate (`skipped_not_empty_count`).
- `sample_negative_images`: mức tối đa là `floor(ảnh có box × tỷ lệ)` (trước là tỷ lệ trên dataset cuối); ảnh trống không vượt mức thì giữ hết và không tính dHash. `negative_ratio_actual` cũng tính trên số ảnh có box.
- `Enter` xác nhận ảnh trống rồi sang ảnh chưa xong kế tiếp; bỏ phím `E`. Kết quả xác nhận được áp thẳng vào ảnh thay vì nạp lại cả dự án.
- **Kiểm chứng:** `cargo xtask check` (app 37 test, engine 21), `build`, `smoke` pass. Bản sao 4.214 ảnh VALORANT (3.997 ảnh có box, 217 ảnh trống): duyệt toàn bộ 589 ms, thêm 192 ảnh trống; mức 0/5/10/25%/Tất cả giữ 0/199/217/217/217 ảnh trống; xuất mức 5% được 4.196 ảnh. Bấm thật trên bản release với 20 ảnh tạm: `Enter` xác nhận 2 ảnh trống, “Duyệt 20 ảnh” xác nhận 6 ảnh còn lại, tab Dataset hiện 1 ảnh trống giữ và 7 ảnh vượt giới hạn.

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

### 2026-11-30 — Bản ONNX VALORANT tương thích DirectML

- Tệp ngoài repo: `C:\Users\CiyE\Desktop\sysx_revamp\src\models\onnx\VALORANT_HEAVY_640_FP16_FRAMEFORGE.onnx`; giữ nguyên tệp gốc. SHA-256 bản sửa: `cd9a56e75dc682607e88a8f8d754fc413cee7bfbc24bee44e3426ba78a94d4c6`. Báo cáo `.verification.json` cạnh model lưu kết quả inference thật.
- Model gốc có metadata hợp lệ nhưng engine Rust từ chối phần end2end do DirectML không hỗ trợ hết node. Bản sửa cắt nhánh TopK/Gather, đổi tọa độ xyxy sang xywh trước khi nhân stride, xuất float32 `[1,9,33600]`, metadata `end2end=False`; tính toán FP16, toàn bộ 184 tensor weight/bias và 5 class giữ nguyên. FrameForge dùng NMS hiện có. Không sửa source app hoặc thêm công cụ xuất model vào repo.
- Đã kiểm tra nhập và inference 20 ảnh thật trong `Desktop/dataset/valorant` bằng engine release; trả `device_actual=directml`, 30 box ở ngưỡng 0,35. Registry thử nghiệm nằm trong thư mục tạm riêng; không sửa dự án, nhãn hoặc registry sử dụng thật. Checksum xác nhận model gốc không đổi.
- Giới hạn: chưa click-through UI, chưa so sánh độ chính xác với đầu ra end2end gốc; smoke xác nhận nhập/inference thực, không phải đánh giá chất lượng.

## Quy trình thay đổi

Đọc `AGENTS.md` và mục liên quan trong file này trước khi sửa. Sau thay đổi đáng kể, chạy kiểm tra phù hợp, ghi kết quả thật, cập nhật tài liệu và xem lại diff. Không commit cache, media người dùng hoặc model weights.
