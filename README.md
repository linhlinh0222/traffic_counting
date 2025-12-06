# HỆ THỐNG ĐẾM PHƯƠNG TIỆN GIAO THÔNG (TRAFFIC COUNTER)

Dự án sử dụng YOLOv11 và OpenCV để phát hiện, theo dõi và đếm phương tiện giao thông từ video.

## 🚀 Hướng dẫn Chạy (Quick Start)

### Cách 1: Giao diện Web (Khuyên dùng Demo)
Chạy ứng dụng Streamlit với giao diện trực quan, cho phép vẽ vạch đếm và xem kết quả thời gian thực:
```bash
streamlit run app.py
```

### Cách 2: Chạy dòng lệnh (Batch Processing)
Để chạy nhanh trên video có sẵn với cấu hình trong `config.yaml`:
```bash
python debug_tools/quick_count.py
```

### Cách 3: Tạo Video Kết quả (Visualization)
Xuất video `.mp4` với đầy đủ hiệu ứng vẽ khung, đường đếm và thông số:
```bash
python create_visualization_video.py
```

---

## 📚 Tài Liệu & Báo Cáo
*   **[BÁO CÁO ĐỒ ÁN CHI TIẾT](docs/BAO_CAO_DO_AN.md)**: Giải thích thuật toán, kiến trúc hệ thống và quy trình training.
*   **[Hướng dẫn Video](docs/HUONG_DAN_VIDEO.md)**: Cách tạo video demo.
*   **[Giải thích Đường đếm](docs/GIAI_THICH_DUONG_DEM.md)**: Logic đếm xe.

---

## 📂 Cấu trúc Thư mục
*   `app.py`: Ứng dụng Web (Giao diện chính).
*   `config.yaml`: File cấu hình hệ thống.
*   `docs/`: Chứa báo cáo và tài liệu hướng dẫn.
*   `data/`: Chứa video và kết quả xuất ra.
*   `debug_tools/`: Các script kiểm thử nhanh.
*   `detector.py`, `tracker.py`, `counter.py`: Các module lõi xử lý AI.
