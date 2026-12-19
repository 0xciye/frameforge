# Thiết kế

## Runtime desktop

- Ứng dụng desktop Rust thuần dùng `eframe/egui 0.37` + `wgpu` (ưu tiên DirectX 12 trên GPU rời, tự fallback sang Vulkan, không dùng OpenGL). Nhúng sẵn font Inter v4.1 (OFL) và bộ icon Lucide (ISC); tỷ lệ phóng giao diện mặc định `1,12` (`Ctrl+=`/`Ctrl+-`/`Ctrl+0`).
- Bản portable `target/release/FrameForge/` mở trực tiếp `frameforge.exe` kèm `DirectML.dll`; `frameforge-cli.exe` chạy lệnh cho script và agent, kèm MCP server. Lệnh ngắn chạy trực tiếp in-process; tác vụ dài có hủy chạy qua tiến trình con `frameforge.exe --engine-worker`.

## Hướng hình ảnh

Workspace desktop tối, gọn và thiên về thao tác: nền than chì nhiều lớp, separator mảnh, chữ xám sáng, xanh dương dành cho lựa chọn và hành động chính. Màu xanh lá/vàng/đỏ chỉ báo trạng thái. Bố cục và mật độ lấy từ screenshot FrameForge người dùng cung cấp.

## Bố cục

- Thanh công cụ trên cùng: tên và đường dẫn thư mục, Mở thư mục (kèm danh sách 8 thư mục gần nhất), Auto label, Xuất YOLO và trạng thái engine. Không có Mới/Lưu/Nhập ảnh: thư mục là dự án và tự cập nhật.
- Thanh bước đánh số theo pipeline: 1 Trích xuất (nhập ảnh/video), 2 Gán nhãn (nhập model, gợi ý AI, duyệt/gán lại), 3 Dataset (lưu dataset), hiển thị số đếm thật của dự án; bước đang mở có nền xanh và số tô đậm. Nút Auto label trên toolbar mở tab Gán nhãn. Cỡ chữ tối thiểu 10px (rework 2026-11-18 tăng từ 7–9px để dễ đọc).
- Cột trái: import, kéo thả và chọn nguồn media (có nút chọn/bỏ chọn tất cả và thanh cuộn kéo được); drag overlay phủ toàn cửa sổ phản hồi khi người dùng kéo tệp vào app ở mọi tab.
- Trung tâm: preview frame thật từ video tối đa 3840×2160 giải mã trực tiếp lên texture GPU, overlay crop tâm cam liền nét hoặc lưới mảnh khớp công thức engine, điều khiển frame/timeline (kèm `Từ đây`/`Đến đây` và phím `Space`/`←`/`→`). Tọa độ overlay dùng kích thước frame nguồn.
- Cột phải: sampling, filter, chế độ crop, kích thước crop/output, định dạng và thư mục đầu ra (có nút Mở thư mục trong Explorer và Sao chép đường dẫn).
- Gallery ngang ở dưới: hiển thị mọi ảnh trong dự án (mới nhất trước), chỉ render vùng đang cuộn tới và tải thumbnail thật theo lô; double-click ảnh mở thẳng trong tab Gán nhãn; ảnh đã review có ghi chú. Trạng thái tổng kết và thông báo “Đã lưu” thoáng qua ở thanh cuối.

## Dataset

- Bố cục hai cột: trái là cài đặt bằng chip (Chia tập, Ảnh trống tối đa so với ảnh có box gồm mức Tùy chỉnh, Chỉ ảnh có đủ class, Nâng cao gập lại); phải là bảng tổng kết dính trên cùng với số ảnh sẽ xuất, thanh chia train/val/test, số box theo class, mục “Không xuất” (bấm từng dòng nhảy thẳng sang tab Gán nhãn với bộ lọc tương ứng), cảnh báo gập lại, thư mục lưu (rút gọn giữa kèm nút Mở thư mục và Sao chép) và nút “Xuất N ảnh”. Không có đoạn giải thích.

- Tab Dataset cho phép chọn split theo video nguồn hoặc đoạn thời gian, đặt tỷ lệ và seed, xem số ảnh/box/class cùng cảnh báo trước khi xuất.
- Điều khiển “Ảnh trống tối đa so với ảnh có box” có preset 0/5/10/25%/Tất cả và tỷ lệ tùy chỉnh; report nêu số ảnh trống được giữ/bỏ.
- Ảnh trống chưa review không được export; candidate negative do inference tạo ra chỉ thành negative đã review sau khi người dùng xác nhận ảnh trống bằng `Enter`, nút “Xác nhận trống (Enter)” hoặc “Duyệt N ảnh”. Negative đã xác nhận có nhãn TXT rỗng. Ảnh được sao chép nguyên pixel, còn labels chuẩn hóa theo kích thước nguồn.
- Box AI dùng nét đứt và nhãn confidence để phân biệt với nhãn thủ công. Mỗi gợi ý có thao tác Duyệt/Loại; chỉnh sửa box AI cũng xác nhận gợi ý. Gợi ý chưa duyệt/bị loại không vào export mặc định; ảnh chỉ có gợi ý chờ review không được tính negative.
- Nút “Nhập model .onnx” trong khu vực Gợi ý AI (có thể gập gọn thành một thanh nhớ trạng thái) mở hộp chọn tệp `.onnx` (không cần xác nhận tin cậy vì ONNX không chạy mã); khi dự án chưa có ảnh, tab Gán nhãn vẫn hiện panel Model để nhập trước. Danh sách hiển thị mọi checkpoint hợp lệ, đánh dấu “class khác dự án”; khi dự án chưa có nhãn có nút “Dùng class của model cho dự án”. Trường “Ngưỡng confidence (%)” 1–99, mặc định 35. Thanh công cụ canvas có “Đã review”, “Duyệt tất cả (n)”, “Loại tất cả”, khóa zoom khi chuyển ảnh, ẩn/hiện nhãn box (`H`), đường gióng chữ thập khi vẽ và nút `?` mở bảng phím tắt; danh sách ảnh bên trái kéo chỉnh được độ rộng, hỗ trợ tìm theo tên hoặc `#N`. Inference áp dụng vào ảnh đang mở hoặc toàn bộ project theo batch có giới hạn. Hiển thị trạng thái chạy/dừng, lỗi, kết quả và thao tác làm mới registry. Hủy giữ các chunk đã lưu; ảnh thay đổi trong lúc chạy bị bỏ qua khi commit.
- Mỗi lần export tạo thư mục phiên bản mới với `data.yaml` và manifest; thao tác không sửa dự án hay ảnh nguồn.

## Lọc ảnh trùng và ảnh mờ khi trích

- Khi trích: công tắc “Gộp ảnh gần giống” và thanh “Độ khác biệt” (1–30%, mặc định 5%); công tắc “Bỏ ảnh mờ” với thanh “Độ nét” thang `0–500`.

- “Lọc bằng AI”: công tắc “Chỉ giữ ảnh có đối tượng”; khi bật hiện danh sách model, “Ngưỡng tin cậy” và chip “Mọi lớp” cùng từng lớp của model. Chưa có model thì hiện nút “Nhập model .onnx” và chưa cho trích xuất. Dòng kết quả thêm “trống N”.

Ba vùng làm việc giữ đồng thời trên màn hình. Splitter giữa source/preview/settings và trên gallery kéo được bằng chuột; kích thước lưu trong `<AppData>/ui-prefs.json`. Cửa sổ khởi tạo ở 1440×960, tối thiểu 1024×700.

## Exact Center Crop

- Đây là chế độ crop mặc định, dùng hình chữ nhật W×H cố định ở tâm frame video nguồn tối đa 3840×2160. Tọa độ bắt đầu dùng `floor((frame - crop) / 2)` và vùng lấy theo half-open slicing, không resize hoặc padding vùng crop.
- Preview giữ frame nguồn đã giải mã và vẽ viền cam liền nét tại tâm theo đúng W×H pixel, co giãn cùng frame khi preview đổi kích thước. Ảnh crop đầu ra được xem trong gallery sau khi trích xuất.
- Preset vuông 192, 256, 320, 416, 512 và 640 chỉ là lối tắt; hai trường W/H vẫn nhận kích thước nguyên tùy chỉnh độc lập.
- Crop/output nhận kích thước nguyên tối đa rộng 3840, cao 2160 px; crop lớn hơn frame bị báo lỗi trước khi trích. Letterbox/Grid có cùng giới hạn tối đa. Blur và near-duplicate ở chế độ center đo trên crop của frame video nguồn.
- Full Frame/Letterbox giữ tỷ lệ khi đổi kích thước. Grid giữ nguyên kích thước pixel của từng ô và thêm viền khi cần. Nút “Dùng kích thước nguồn” điền W×H gốc. Đầu ra mặc định là PNG.

## Lớp của dự án

- Tab Gán nhãn hiển thị nút khai báo lớp ngay cả khi chưa nhập ảnh. Mỗi dòng trong ô nhập tương ứng một lớp; khi dự án có nhãn, biểu mẫu chỉ nhận lớp mới để giữ thứ tự ID. Màu box và ô màu chọn lớp dùng cùng màu theo ID.

## Tương tác và tiếp cận

- Chỉ số media do engine Rust (`windows` Media Foundation và `image`/`zune-png`) đọc từ đường dẫn người dùng chọn. Không có hình demo hay detection giả.
- Dialog native (`rfd`) chọn nguồn, dự án, model và thư mục đầu ra.
- Các điều khiển có nhãn, focus ring nhìn thấy được, disabled/loading/error/empty states và tích hợp AccessKit.
- Màu không phải tín hiệu duy nhất; trạng thái có chữ và icon.
- Timeline seek chạy trên luồng nền (`PreviewTextureLoader`); request cũ bị bỏ qua khi có request mới hơn.
