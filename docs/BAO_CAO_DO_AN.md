# BÁO CÁO ĐỒ ÁN MÔN THỊ GIÁC MÁY TÍNH
## ĐỀ TÀI: XÂY DỰNG HỆ THỐNG ĐẾM PHƯƠNG TIỆN GIAO THÔNG SỬ DỤNG YOLOv11

---

## 1. TỔNG QUAN HỆ THỐNG
Hệ thống được xây dựng nhằm mục đích tự động phát hiện, theo dõi và đếm các phương tiện giao thông (ô tô, xe tải, xe buýt, xe máy) từ video camera giám sát.

### Sơ đồ luồng xử lý (Pipeline):
```mermaid
graph LR
    A[Input Video] --> B[Frame Extraction];
    B --> C[Object Detection (YOLOv11)];
    C --> D[Object Tracking (SimpleTracker)];
    D --> E[Counting Logic (Line Crossing)];
    E --> F[Visualization & Reporting];
```

1.  **Input**: Video giám sát giao thông (MP4, AVI...).
2.  **Detection**: Mô hình YOLOv11 nhận diện vị trí các xe trong từng khung hình.
3.  **Tracking**: Thuật toán gán ID duy nhất cho mỗi xe để theo dõi hành trình của nó qua các khung hình liên tiếp.
4.  **Counting**: Kiểm tra xem tâm của hộp bao (bounding box) có cắt qua các đường kẻ ảo (Counting Lines) hay không.
5.  **Output**: Video kết quả có vẽ khung, hiển thị số lượng đếm được và biểu đồ thống kê.

---

## 2. CHI TIẾT CÁC MODULE CHÍNH

### 2.1. Module Nhận Diện (Detector) - file `detector.py`
*   **Công nghệ**: Sử dụng **YOLOv11** (You Only Look Once - version 11), phiên bản mới nhất của Ultralytics.
*   **Model Weights**: `yolo11n.pt` (Nano version). Đây là bản nhẹ nhất, tối ưu cho tốc độ (Real-time) nhưng vẫn đảm bảo độ chính xác khá tốt.
*   **Đầu vào**: Một khung hình (Frame).
*   **Đầu ra**: Danh sách các bounding box `[x1, y1, x2, y2]`, nhãn lớp (Class ID: Car, Truck...), và độ tin cậy (Confidence Score).
*   **Cơ chế**: YOLO chia ảnh thành lưới, dự đoán trực tiếp tọa độ và xác suất lớp vật thể tại mỗi ô lưới chỉ trong 1 lần chạy (single stage), giúp đạt tốc độ FPS cao.

### 2.2. Module Theo Dõi (Tracker) - file `detector.py` (SimpleTracker)
*   **Vấn đề**: YOLO chỉ phát hiện xe ở từng frame riêng lẻ. Nó không biết chiếc xe ở Frame 1 và Frame 2 là cùng một chiếc.
*   **Giải pháp**: Sử dụng thiết kế `SimpleTracker`.
*   **Thuật toán**:
    *   Sử dụng **IoU (Intersection over Union)** để so sánh vị trí hộp bao giữa Frame hiện tại và Frame trước đó.
    *   Nếu IoU > ngưỡng (threshold) và cùng loại xe -> Coi là cùng 1 đối tượng -> Gán cùng ID.
    *   Cơ chế **Memory**: Nếu xe bị che khuất (occlusion) trong vài frame, tracker vẫn lưu nhớ ID đó trong `max_age` frame để chờ xe xuất hiện lại.

### 2.3. Module Đếm (Counter) - file `counter.py`
*   **Logic**: Đếm dựa trên sự kiện "Cắt qua đường thẳng" (Line Crossing).
*   **Cấu hình**:
    *   3 đường kẻ: Upper, Middle, Lower.
    *   Mỗi đường có tọa độ `y` cố định (hoặc vẽ tay).
*   **Thuật toán Vector**:
    *   Sử dụng tích có hướng (Cross Product) để xác định vị trí tương đối của điểm (tâm xe) so với đường thẳng.
    *   Nếu tại Frame `t-1` xe ở phía trên, và Frame `t` xe ở phía dưới -> **Sự kiện Crossing xảy ra** -> Tăng biến đếm.
    *   **Anti-double counting**: Mỗi ID xe chỉ được đếm 1 lần duy nhất cho mỗi loại sự kiện.

### 2.4. Giải thích các Tham số Quan trọng (Technical Parameters)

#### a) Confidence Threshold (Ngưỡng độ tin cậy)
*   **Định nghĩa**: Là mức độ "tự tin" tối thiểu mà mô hình cần có để quyết định một vật thể là xe.
*   **Ví dụ**:
    *   Nếu `Conf = 0.5` (50%): Mô hình chỉ hiển thị các xe mà nó chắc chắn > 50%.
    *   Nếu đặt quá thấp (0.1): Sẽ bắt được nhiều xe hơn nhưng dễ bị **nhầm lẫn** (bụi cây, biển báo cũng nhận thành xe -> False Positive).
    *   Nếu đặt quá cao (0.9): Sẽ rất chính xác nhưng dễ bị **bỏ sót** các xe ở xa hoặc mờ (False Negative).

#### b) IoU Threshold (Intersection over Union - Trong NMS)
*   **Ngữ cảnh**: Khi YOLO phát hiện vật thể, nó có thể sinh ra hàng trăm hộp bao (bounding box) chồng chéo lên nhau cho *cùng một chiếc xe*.
*   **NMS (Non-Maximum Suppression)**: Là thuật toán loại bỏ các hộp thừa, chỉ giữ lại hộp tốt nhất.
*   **IoU Threshold**: Là ngưỡng độ chồng lấn để coi 2 hộp là "trùng nhau".
    *   Nếu `IoU > Threshold` (ví dụ 0.45): Hệ thống coi 2 hộp này đang chỉ cùng 1 vật thể -> **Xóa hộp có độ tin cậy thấp hơn**.
    *   Nếu đặt quá thấp: Các xe đi sát nhau hoặc đi song song có thể bị gộp thành 1 xe -> Mất xe.
    *   Nếu đặt quá cao: Một chiếc xe có thể bị vẽ 2-3 khung hình chồng lên nhau -> Đếm thừa.

---

## 3. VỀ MODEL TRAINING (HUẤN LUYỆN MÔ HÌNH)

Trong đồ án này, chúng ta sử dụng phương pháp **Transfer Learning** (Học chuyển giao) với trọng số **Pre-trained**.

### 3.1. Tại sao không train từ đầu (Train from scratch)?
*   Mô hình gốc `yolo11n.pt` đã được huấn luyện trên bộ dữ liệu khổng lồ **COCO Dataset** (Microsoft Common Objects in Context).
*   Bộ COCO này đã chứa sẵn 80 lớp vật thể phổ biến, trong đó có đầy đủ:
    *   **ID 2**: Car (Ô tô con)
    *   **ID 3**: Motorcycle (Xe máy)
    *   **ID 5**: Bus (Xe buýt)
    *   **ID 7**: Truck (Xe tải)
*   Do đó, mô hình có thể nhận diện ngay lập tức các loại xe này với độ chính xác cao mà **không cần train lại**, tiết kiệm thời gian và tài nguyên máy tính.

### 3.2. Quy trình nếu muốn Train lại (Fine-tuning)?
Nếu giảng viên yêu cầu giải thích quy trình train lại (ví dụ để nhận diện thêm "Xe ba gác" hay "Xe cứu thương" chưa có trong COCO), quy trình sẽ như sau:

**Bước 1: Chuẩn bị dữ liệu (Data Preparation)**
*   Thu thập hình ảnh/video giao thông Việt Nam.
*   Sử dụng công cụ gán nhãn (như **LabelImg** hoặc **Roboflow**) để vẽ khung bao quanh các xe và gán nhãn (Car, Motorbike, Ambulance...).
*   Xuất dữ liệu dưới dạng YOLO format (mỗi ảnh kèm 1 file `.txt` chứa tọa độ).

**Bước 2: Cấu hình (Configuration)**
*   Tạo file `data.yaml` khai báo đường dẫn dataset và số lượng class.
    ```yaml
    train: path/to/train/images
    val: path/to/valid/images
    nc: 5  # Số lớp
    names: ['car', 'motorcycle', 'bus', 'truck', 'ambulance']
    ```

**Bước 3: Huấn luyện (Training)**
*   Sử dụng thư viện Ultralytics để train. Lệnh mẫu:
    ```python
    from ultralytics import YOLO

    # Load model pre-trained (để kế thừa kiến thức cũ)
    model = YOLO('yolo11n.pt')

# BÁO CÁO ĐỒ ÁN MÔN THỊ GIÁC MÁY TÍNH
## ĐỀ TÀI: XÂY DỰNG HỆ THỐNG ĐẾM PHƯƠNG TIỆN GIAO THÔNG SỬ DỤNG YOLOv11

---

## 1. TỔNG QUAN HỆ THỐNG
Hệ thống được xây dựng nhằm mục đích tự động phát hiện, theo dõi và đếm các phương tiện giao thông (ô tô, xe tải, xe buýt, xe máy) từ video camera giám sát.

### Sơ đồ luồng xử lý (Pipeline):
```mermaid
graph LR
    A[Input Video] --> B[Frame Extraction];
    B --> C[Object Detection (YOLOv11)];
    C --> D[Object Tracking (SimpleTracker)];
    D --> E[Counting Logic (Line Crossing)];
    E --> F[Visualization & Reporting];
```

1.  **Input**: Video giám sát giao thông (MP4, AVI...).
2.  **Detection**: Mô hình YOLOv11 nhận diện vị trí các xe trong từng khung hình.
3.  **Tracking**: Thuật toán gán ID duy nhất cho mỗi xe để theo dõi hành trình của nó qua các khung hình liên tiếp.
4.  **Counting**: Kiểm tra xem tâm của hộp bao (bounding box) có cắt qua các đường kẻ ảo (Counting Lines) hay không.
5.  **Output**: Video kết quả có vẽ khung, hiển thị số lượng đếm được và biểu đồ thống kê.

---

## 2. CHI TIẾT CÁC MODULE CHÍNH

### 2.1. Module Nhận Diện (Detector) - file `detector.py`
*   **Công nghệ**: Sử dụng **YOLOv11** (You Only Look Once - version 11), phiên bản mới nhất của Ultralytics.
*   **Model Weights**: `yolo11n.pt` (Nano version). Đây là bản nhẹ nhất, tối ưu cho tốc độ (Real-time) nhưng vẫn đảm bảo độ chính xác khá tốt.
*   **Đầu vào**: Một khung hình (Frame).
*   **Đầu ra**: Danh sách các bounding box `[x1, y1, x2, y2]`, nhãn lớp (Class ID: Car, Truck...), và độ tin cậy (Confidence Score).
*   **Cơ chế**: YOLO chia ảnh thành lưới, dự đoán trực tiếp tọa độ và xác suất lớp vật thể tại mỗi ô lưới chỉ trong 1 lần chạy (single stage), giúp đạt tốc độ FPS cao.

### 2.2. Module Theo Dõi (Tracker) - file `detector.py` (SimpleTracker)
*   **Vấn đề**: YOLO chỉ phát hiện xe ở từng frame riêng lẻ. Nó không biết chiếc xe ở Frame 1 và Frame 2 là cùng một chiếc.
*   **Giải pháp**: Sử dụng thiết kế `SimpleTracker`.
*   **Thuật toán**:
    *   Sử dụng **IoU (Intersection over Union)** để so sánh vị trí hộp bao giữa Frame hiện tại và Frame trước đó.
    *   Nếu IoU > ngưỡng (threshold) và cùng loại xe -> Coi là cùng 1 đối tượng -> Gán cùng ID.
    *   Cơ chế **Memory**: Nếu xe bị che khuất (occlusion) trong vài frame, tracker vẫn lưu nhớ ID đó trong `max_age` frame để chờ xe xuất hiện lại.

### 2.3. Module Đếm (Counter) - file `counter.py`
*   **Logic**: Đếm dựa trên sự kiện "Cắt qua đường thẳng" (Line Crossing).
*   **Cấu hình**:
    *   3 đường kẻ: Upper, Middle, Lower.
    *   Mỗi đường có tọa độ `y` cố định (hoặc vẽ tay).
*   **Thuật toán Vector**:
    *   Sử dụng tích có hướng (Cross Product) để xác định vị trí tương đối của điểm (tâm xe) so với đường thẳng.
    *   Nếu tại Frame `t-1` xe ở phía trên, và Frame `t` xe ở phía dưới -> **Sự kiện Crossing xảy ra** -> Tăng biến đếm.
    *   **Anti-double counting**: Mỗi ID xe chỉ được đếm 1 lần duy nhất cho mỗi loại sự kiện.

### 2.4. Giải thích các Tham số Quan trọng (Technical Parameters)

#### a) Confidence Threshold (Ngưỡng độ tin cậy)
*   **Định nghĩa**: Là mức độ "tự tin" tối thiểu mà mô hình cần có để quyết định một vật thể là xe.
*   **Ví dụ**:
    *   Nếu `Conf = 0.5` (50%): Mô hình chỉ hiển thị các xe mà nó chắc chắn > 50%.
    *   Nếu đặt quá thấp (0.1): Sẽ bắt được nhiều xe hơn nhưng dễ bị **nhầm lẫn** (bụi cây, biển báo cũng nhận thành xe -> False Positive).
    *   Nếu đặt quá cao (0.9): Sẽ rất chính xác nhưng dễ bị **bỏ sót** các xe ở xa hoặc mờ (False Negative).

#### b) IoU Threshold (Intersection over Union - Trong NMS)
*   **Ngữ cảnh**: Khi YOLO phát hiện vật thể, nó có thể sinh ra hàng trăm hộp bao (bounding box) chồng chéo lên nhau cho *cùng một chiếc xe*.
*   **NMS (Non-Maximum Suppression)**: Là thuật toán loại bỏ các hộp thừa, chỉ giữ lại hộp tốt nhất.
*   **IoU Threshold**: Là ngưỡng độ chồng lấn để coi 2 hộp là "trùng nhau".
    *   Nếu `IoU > Threshold` (ví dụ 0.45): Hệ thống coi 2 hộp này đang chỉ cùng 1 vật thể -> **Xóa hộp có độ tin cậy thấp hơn**.
    *   Nếu đặt quá thấp: Các xe đi sát nhau hoặc đi song song có thể bị gộp thành 1 xe -> Mất xe.
    *   Nếu đặt quá cao: Một chiếc xe có thể bị vẽ 2-3 khung hình chồng lên nhau -> Đếm thừa.

---

## 3. VỀ MODEL TRAINING (HUẤN LUYỆN MÔ HÌNH)

Trong đồ án này, chúng ta sử dụng phương pháp **Transfer Learning** (Học chuyển giao) với trọng số **Pre-trained**.

### 3.1. Tại sao không train từ đầu (Train from scratch)?
*   Mô hình gốc `yolo11n.pt` đã được huấn luyện trên bộ dữ liệu khổng lồ **COCO Dataset** (Microsoft Common Objects in Context).
*   Bộ COCO này đã chứa sẵn 80 lớp vật thể phổ biến, trong đó có đầy đủ:
    *   **ID 2**: Car (Ô tô con)
    *   **ID 3**: Motorcycle (Xe máy)
    *   **ID 5**: Bus (Xe buýt)
    *   **ID 7**: Truck (Xe tải)
*   Do đó, mô hình có thể nhận diện ngay lập tức các loại xe này với độ chính xác cao mà **không cần train lại**, tiết kiệm thời gian và tài nguyên máy tính.

### 3.2. Quy trình nếu muốn Train lại (Fine-tuning)?
Nếu giảng viên yêu cầu giải thích quy trình train lại (ví dụ để nhận diện thêm "Xe ba gác" hay "Xe cứu thương" chưa có trong COCO), quy trình sẽ như sau:

**Bước 1: Chuẩn bị dữ liệu (Data Preparation)**
*   Thu thập hình ảnh/video giao thông Việt Nam.
*   Sử dụng công cụ gán nhãn (như **LabelImg** hoặc **Roboflow**) để vẽ khung bao quanh các xe và gán nhãn (Car, Motorbike, Ambulance...).
*   Xuất dữ liệu dưới dạng YOLO format (mỗi ảnh kèm 1 file `.txt` chứa tọa độ).

**Bước 2: Cấu hình (Configuration)**
*   Tạo file `data.yaml` khai báo đường dẫn dataset và số lượng class.
    ```yaml
    train: path/to/train/images
    val: path/to/valid/images
    nc: 5  # Số lớp
    names: ['car', 'motorcycle', 'bus', 'truck', 'ambulance']
    ```

**Bước 3: Huấn luyện (Training)**
*   Sử dụng thư viện Ultralytics để train. Lệnh mẫu:
    ```python
    from ultralytics import YOLO

    # Load model pre-trained (để kế thừa kiến thức cũ)
    model = YOLO('yolo11n.pt')

    # Train trên dữ liệu mới
    model.train(data='data.yaml', epochs=100, imgsz=640)
    ```
*   Quá trình này sẽ tinh chỉnh (fine-tune) các trọng số của mạng neuron để nó học thêm các đặc điểm của dữ liệu mới (ví dụ: xe máy ở VN trông khác xe máy trong COCO).

**Bước 4: Đánh giá (Validation)**
*   Kiểm tra độ chính xác trên tập Validation sử dụng các chỉ số mAP@50 (mean Average Precision).

---

## 4. ĐÓNG GÓP CỦA SINH VIÊN (PHẦN THỰC HIỆN)

Mặc dù sử dụng Pre-trained model cho phần nhận diện (Detection), khối lượng công việc và đóng góp chính của đồ án nằm ở việc **Xây dựng hệ thống hoàn chỉnh (System Integration)** và **Thuật toán xử lý hậu kỳ (Post-processing)**:

1.  **Xây dựng Logic Theo dõi & Đếm (Tracking & Counting Logic)**:
    *   Pre-trained model chỉ cho biết "CÓ xe ở đâu" trong 1 ảnh tĩnh. Nó **không thể đếm** xe qua video.
    *   Sinh viên đã tích hợp thuật toán **Tracking** (gán ID) để liên kết các frame.
    *   Tự thiết kế thuật toán **Line Crossing** dựa trên toán học vector (tích có hướng) để xác định chính xác thời điểm xe đi qua vạch, phân biệt chiều đi (lên/xuống).
    *   Xử lý bài toán **Anti-double counting** (chống đếm trùng) và **Occlusion** (xe bị che khuất).

2.  **Phát triển Ứng dụng Thực tế (Application Deployment)**:
    *   Xây dựng công cụ Visualize video tự động (`create_visualization_video.py`) với khả năng co giãn giao diện thông minh (Dynamic Scaling) cho mọi độ phân giải.
    *   Xây dựng **Web App (Streamlit)** cho phép tương tác trực quan: Kẻ vạch đếm, xem kết quả thời gian thực.

3.  **Tối ưu hóa Hệ thống**:
    *   Tổ chức code theo mô hình hướng đối tượng (OOP) rõ ràng: `Detector`, `Tracker`, `Counter`.
    *   Xử lý input đa dạng (video dọc, video ngang, độ phân giải 4K).

---

## 5. KẾT LUẬN & HƯỚNG PHÁT TRIỂN
*   **Kết quả**: Hệ thống hoạt động ổn định, đếm chính xác đa số các trường hợp xe di chuyển rõ ràng. Tốc độ xử lý đạt thời gian thực (Real-time).
*   **Hạn chế**: Khả năng track còn phụ thuộc vào `SimpleTracker` (có thể mất dấu khi xe bị che khuất hoàn toàn quá lâu).
*   **Hướng phát triển**: Nâng cấp lên thuật toán **DeepSORT** hoặc **ByteTrack** để tracking tốt hơn trong điều kiện giao thông đông đúc, hỗn loạn.
