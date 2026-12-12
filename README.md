<p align="center">
  <img src="assets/brand/app_icon.png" width="96" alt="Whiteboard Studio Pro Icon" />
</p>

<h1 align="center">Whiteboard Studio Pro — by KryonX</h1>

<p align="center">
  <b>Trình biên tập video vẽ tay 2D chuyên nghiệp (Whiteboard Animation Editor) viết bằng Python, PyQt6 & OpenCV.</b><br/>
  Hỗ trợ Dark & Light Mode, Timeline đa lớp kéo thả kiểu CapCut, chữ viết tay, trộn nhạc nền/giọng đọc và xuất MP4 chuẩn H.264.
</p>

---

## ✨ Tính năng nổi bật

- **Giao diện Studio thương mại (Dark & Light Mode)**:
  - Thanh công cụ 3 nhóm rõ ràng (`Dự án`, `Nội dung`, `Công cụ AI`) + nút **Xuất Video** nổi bật.
  - Chuyển nhanh giữa giao diện Tối / Sáng (`🌙 / ☀️`) và đa ngôn ngữ **Tiếng Việt / English** (`VI / EN`).
- **Timeline đa track kéo thả kiểu CapCut (`V1 – V3`, `A1 – A2`)**:
  - `V1 · Ảnh/Vid`: Kéo thả sắp xếp lại thứ tự cảnh trực tiếp, kéo mép để chỉnh thời lượng.
  - `V2 · Tay vẽ`: Kéo thả tự do vị trí và độ dài hiệu ứng vẽ tay.
  - `V3 · Chữ`: Kéo thả thời điểm xuất hiện & độ dài hiển thị chữ viết tay.
  - `A1 · Giọng` & `A2 · Nhạc`: Kéo thả vị trí giọng đọc và hiển thị **waveform âm thanh thật**.
  - Hỗ trợ **Hoàn tác / Làm lại (`Ctrl+Z` / `Ctrl+Y`)**, **Tách tại đầu đọc (`S`)** và thu phóng timeline.
- **Canvas tương tác trực tiếp**:
  - Zoom In / Out / Fit / 100%, Pan chuột phải/giữa, bật Lưới căn chỉnh (`⊞`), Toàn màn hình (`F11`).
  - Kéo thả vị trí chữ viết tay trực tiếp trên khung preview kèm đường căn giữa.
- **8 mẫu bàn tay 2D tách nền sẵn + Tự tải mẫu riêng**:
  - Bút dạ đen, bút chì gỗ, tay nữ bút máy, bút kim tả thực, cọ vẽ mỹ thuật, bút đỏ flat, bút cảm ứng (stylus), nét mực comic.
  - Chấm tọa độ đầu bút trực quan bằng chuột và tự tách nền khi tải ảnh tay riêng.
- **Chữ viết tay & Âm thanh chuyên nghiệp**:
  - Gõ tiếng Việt có dấu với font viết tay đi kèm (`Pangolin`, `Patrick Hand`), tự vẽ theo khung xương từng nét chữ.
  - Trộn nhạc nền (tự lặp, nhỏ dần cuối video) + giọng đọc (tự giảm nhạc nền khi có giọng nói / *ducking*) qua FFmpeg.
- **Lưu & mở dự án `.wbproj` (`Ctrl+S` / `Ctrl+O`)** và **Mẫu thử ngay 1-click** cho người mới.

---

## 🚀 Tải & Sử dụng nhanh (Windows)

### Cách 1: Tải file `.exe` chạy ngay (Không cần cài Python)
Tải **`WhiteboardStudioPro.exe`** tại mục **[Releases](https://github.com/duongvantrong18102012-cmd/whiteboard-studio-pro/releases)** và mở chạy trực tiếp.

### Cách 2: Chạy từ mã nguồn Python
```bash
git clone https://github.com/duongvantrong18102012-cmd/whiteboard-studio-pro.git
cd whiteboard-studio-pro
pip install -r requirements.txt
python main.py
```

---

## 🗂 Cấu trúc dự án

- `main.py` — Điểm khởi chạy ứng dụng (hỗ trợ mở file `.wbproj` qua tham số dòng lệnh).
- `core/engine.py` — Engine rút trích nét khung xương Zhang-Suen, làm mượt Chaikin, lấy mẫu cung đều, tô màu PCA & ghép tay 2D (`cv2.blendLinear` SIMD).
- `core/text_writer.py` — Engine chữ viết tay theo khung xương nét chữ.
- `core/audio.py` — Trộn nhạc nền, giọng đọc, ducking & trích xuất waveform bằng FFmpeg.
- `core/project.py` — Lưu và mở file dự án `.wbproj`.
- `core/history.py` — Hệ thống Undo / Redo.
- `core/i18n.py` — Đa ngôn ngữ Tiếng Việt / English.
- `ui/` — Giao diện Dark/Light Mode, Canvas Zoom/Pan, Timeline đa track và hộp thoại Xuất MP4.
- `assets/` — 8 mẫu bàn tay 2D tách nền, font viết tay OFL, logo KryonX & ảnh mẫu.
- `tests/` — Bộ kiểm thử tự động (`python -m unittest discover -s tests -v`).
