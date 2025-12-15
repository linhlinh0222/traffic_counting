# Hướng Dẫn Train Model YOLOv11 trên Google Colab

Dự án hiện tại của bạn dùng model `yolo11n.pt` (COCO pre-trained). Để nhận diện chính xác xe trong video của bạn, việc train lại (fine-tune) là cần thiết.

## 1. Lấy dữ liệu từ Roboflow (Cách nhanh nhất)

Dựa vào hình ảnh bạn cung cấp, bạn đang ở bước sau khi tạo version dataset trên Roboflow. Hãy làm theo các bước sau để lấy code tải dữ liệu:

1.  **Đóng bảng thông báo hiện tại**: Bấm dấu **X** ở góc trên bên phải của bảng "Next Steps" đó đi.
2.  Nhìn góc trên bên phải màn hình, bấm vào nút **Export Dataset**.
3.  Một bảng chọn sẽ hiện ra:
    *   **Format**: Chọn **YOLOv8** hoặc **YOLOv11** (nếu có).
    *   **Select**: Chọn **Show Download Code**.
4.  Bấm **Continue**.
5.  Nó sẽ hiện ra một đoạn code Python. **Copy đoạn code đó lưu lại**. Nó trông giống như sau:
    ```python
    !pip install roboflow
    
    from roboflow import Roboflow
    rf = Roboflow(api_key="YOUR_API_KEY")
    project = rf.workspace("...").project("...")
    version = project.version(1)
    dataset = version.download("yolov8")
    ```

## 2. Train trên Google Colab

Bây giờ bạn không cần tải file zip về máy rồi up lên Drive nữa, dùng code trên nhanh hơn nhiều.

### Bước 1: Chuẩn bị môi trường
Tạo notebook mới trên Colab, **chọn Runtime -> Change runtime type -> T4 GPU**.

Chạy lệnh cài đặt:
```python
!pip install ultralytics roboflow
```

### Bước 2: Tải dữ liệu về Colab (Dùng code bạn vừa copy)
Dán đoạn code bạn vừa copy từ Roboflow vào cell này và chạy:
```python
# Ví dụ (Thay bằng code thật của bạn):
from roboflow import Roboflow
rf = Roboflow(api_key="xxxxxxxxxxxx")
project = rf.workspace("workspace-name").project("project-name")
version = project.version(1)
dataset = version.download("yolov8")
```

### Bước 3: Bắt đầu Train
Lệnh train bây giờ sẽ gọn hơn vì dataset đã được tải đúng chỗ.
```python
from ultralytics import YOLO

# 1. Load model
model = YOLO('yolo11n.pt')

# 2. Train
# Lưu ý: dataset.location chính là đường dẫn đến folder data vừa tải về
results = model.train(
    data=f"{dataset.location}/data.yaml", 
    epochs=50, 
    imgsz=640
)
```

### Bước 4: Lấy Model về
Sau khi train xong, kết quả nằm trong folder `runs/detect/train...`.
Chạy lệnh này để nén model lại tải về cho dễ:

```python
# Nén folder weights lại thành file zip
!zip -r /content/my_model_weights.zip /content/runs/detect/train/weights
```

Sau đó nhìn sang bảng file bên trái Colab, tìm file `my_model_weights.zip`, chuột phải chọn **Download**.

---

## 3. Cập nhật vào Dự Án Traffic Counter
1.  Giải nén file vừa tải về, lấy file `best.pt`.
2.  Copy `best.pt` vào thư mục dự án trên máy bạn (cùng chỗ `main.py`).
3.  Mở `config.yaml` sửa lại:
    ```yaml
    model:
      name: best.pt
      # Quan trọng: Nếu train dataset mới, số lượng class có thể thay đổi
      # Bạn cần kiểm tra xem model mới train class 0 là gì, class 1 là gì
      # để sửa lại phần classes trong config (nếu cần).
    ```
4.  Chạy lại `main.py` để tận hưởng kết quả!
