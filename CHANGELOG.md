# Nhật ký thay đổi

## Chưa phát hành

- Trích xuất có “Lọc bằng AI”: chỉ giữ ảnh mà model thấy đối tượng, chọn được model, ngưỡng tin cậy và lớp cần tìm.
- `frameforge-cli.exe`: trích ảnh, gợi ý AI, duyệt, sửa box, xem ảnh và xuất dataset bằng lệnh, kết quả là JSON. App đang mở cùng thư mục tự cập nhật theo.
- MCP server (`frameforge-cli mcp`): agent AI dùng FrameForge như công cụ, xem ảnh kèm box ngay trong kết quả, theo dõi tiến độ và dừng lệnh dài.
- Video 1080p được đọc đúng 1920×1080 thay vì 1920×1088: ảnh Letterbox không còn bị co và mềm đi, khung cắt tâm đúng tâm, ô lưới cuối không còn hàng rác.
- Trích xuất video bỏ frame nhòe do kéo chuột: so mọi frame trong mỗi khoảng, camera quay càng nhanh thì ảnh càng phải nét mới được giữ. Frame ngay sau cú kéo mà còn nhòe cũng bị bỏ.
- Bộ lọc ảnh mờ không còn bỏ nhầm ảnh nét của CS2, video 4K và cảnh có bề mặt trơn; ảnh nhòe thật vẫn bị bỏ.
- "Độ nét tối thiểu" tự giảm theo độ phân giải với video lớn hơn 1080p.
- Ảnh trích ra đa dạng hơn: menu, bảng điểm và góc giữ lâu chỉ lấy một lần trong cả video; cùng góc nhưng có địch xuất hiện vẫn là ảnh mới.
- "Độ nét tối thiểu" mặc định 20 thay vì 80, không còn bỏ ảnh nét có nền ít chi tiết.
- Chế độ Lưới chọn frame nét nhất riêng cho từng ô.
- "Tối đa N ảnh" đếm ảnh được ghi; trước đó đếm cả ảnh bị lọc.
- Dừng trích xuất giữ ảnh đã ghi cùng video và frame nguồn.
- Lấy mẫu theo giây không còn trôi dần với video có tốc độ khung hình không đều.
- Chỉ cần mở thư mục ảnh: bỏ tạo/lưu/mở dự án `.ffproj`; dự án cũ trong thư mục được chuyển sang tự động.
- Ảnh và video dán thêm, chuyển hoặc xóa trong thư mục đang mở tự cập nhật; nhãn JSON do công cụ khác sửa tự đọc lại.
- Box vừa vẽ được chọn sẵn: kéo để di chuyển hoặc chỉnh cỡ mà không vẽ thêm box khác.
- Box đang vẽ không còn mất khi bấm phím hoặc chuột phải trước lúc nhả chuột; chỉ `Esc` bỏ box.
- Bấm cả dòng trong danh sách box đều chọn box, nên `Delete` xóa box đó thay vì xóa ảnh.
- `Delete` xóa nhanh ảnh đang mở vào Thùng rác khi không chọn box, thay `Shift+Delete` (trước đó không chạy).
- Đóng app chờ mọi thay đổi lưu xong.
- Danh sách nguồn media có thanh cuộn kéo được; thanh cuộn ở mọi bảng rõ hơn và không còn bị che.
- Danh sách ảnh ở tab Gán nhãn mở đúng ảnh đang chọn kể cả khi ảnh nằm sâu trong dự án lớn.
- Duyệt N ảnh duyệt cả ảnh không có nhãn; ảnh có thể còn vật hoặc đã đổi được giữ lại.
- Ảnh trống khi xuất được tính theo phần trăm số ảnh có box; ít hơn mức chọn thì giữ hết.
- `Enter` xác nhận ảnh trống rồi sang ảnh kế tiếp, thay phím `E`.
- Mỗi object chỉ còn một box mỗi lớp: không còn hai `head` trên cùng một người, giữ box có confidence cao nhất; box vẽ sau thay box cũ bên dưới.
- Gợi ý AI ghi đè toàn bộ box của ảnh; chỉ hỏi lại khi ảnh có box bạn đã vẽ hoặc duyệt.
- Trích xuất video, auto label và gợi ý một ảnh chạy lại được; trước đó luôn báo "Tác vụ engine thất bại".
- Nhập ảnh thêm ảnh vào dự án; trước đó luôn báo mọi ảnh đã có.
- Vẽ nhiều box liên tiếp không còn mất box khi lần lưu trước trả về muộn.
- Gợi ý từng ảnh nhanh hơn khoảng 13 lần từ lần thứ hai nhờ giữ model trong bộ nhớ.
- Mở ảnh ở xa nhanh gấp đôi; ảnh 4K không còn làm khựng giao diện khi hiện ra.
- Lưu nhãn, duyệt nhiều ảnh, nhập ảnh và lưu dự án nhanh hơn khoảng 2–3 lần.
- Số ảnh đã duyệt hiện đúng, dừng trích xuất không còn báo thành lỗi, danh sách ảnh mở đúng ảnh đang chọn.
- Gỡ mã và tài liệu không còn dùng của các bản trước.

## 3.0.0 — 2026-11-30

Ứng dụng desktop Rust thuần cho Windows (`egui` + `wgpu`).

- Ba bước: Trích xuất, Gán nhãn, Dataset. Ảnh và video hiển thị trực tiếp từ GPU.
- Auto label bằng model ONNX trên GPU qua DirectML.
- Nhãn lưu JSON cạnh ảnh; xuất dataset YOLO có chia tập, ảnh trống và provenance.
- Dự án 100.000 ảnh, tự khôi phục phiên, bản portable hai tệp.
