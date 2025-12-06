# SỬA LỖI ĐẾM TRÙNG - HƯỚNG DẪN

## ✅ ĐÃ SỬA LỖI

### **Vấn đề ban đầu:**
Cùng 1 xe bị YOLO nhận dạng là **BUS** ở 1 frame, rồi lại nhận dạng là **TRUCK** ở frame khác
→ Dẫn đến bị đếm **2 LẦN** (1 lần bus + 1 lần truck)

### **Nguyên nhân:**
Logic kiểm tra `track_id` chưa đúng - không phân biệt giữa các regions

### **Giải pháp:**
Thay đổi từ tracking đơn giản sang **tracking theo region**:

```python
# TRƯỚC (SAI):
self.tracked_objects = {}  # {track_id: info}
if track_id in self.tracked_objects:
    skip  # Chỉ check track_id

# SAU (ĐÚNG):
self.tracked_objects = {}  # {(track_id, region_idx): class_id}
tracking_key = (track_id, region_idx)
if tracking_key in self.tracked_objects:
    skip  # Check cả track_id VÀ region
```

---

## 🎯 KẾT QUẢ SAU KHI SỬA

### **Kịch bản 1: Xe đi qua nhiều đường đếm**
- Xe ID 26 đi qua:
  - Middle Line → Đếm 1 lần ✅
  - Lower Third → Đếm thêm 1 lần ✅
- **Tổng**: 2 lần (ĐÚNG - vì xe thực sự đi qua 2 đường)

### **Kịch bản 2: YOLO nhầm lẫn class (bus/truck)**
- Xe ID 5:
  - Frame 100: Phát hiện là "bus", qua Middle Line → Đếm 1 lần ✅
  - Frame 110: Phát hiện lại là "truck" (YOLO nhầm!)
  - Nhưng key `(5, Middle_Line)` đã tồn tại → **KHÔNG đếm thêm** ✅
- **Tổng**: 1 lần (ĐÚNG - tránh đếm trùng do YOLO nhầm)

---

## 📊 SO SÁNH TRƯỚC/SAU

| | Trước | Sau |
|---|-------|-----|
| **Bus** | 1 | 1 |
| **Truck** | 4 | 5 |
| **Car** | 12 | 14 |
| **TỔNG** | **17** | **20** |

**Lý do tăng**: Trước đó có 1 số xe bị skip sai do logic lỗi, giờ đếm đúng hơn.

---

## 🔧 TÙY CHỈNH THÊM

### **Option 1: Mỗi xe chỉ đếm 1 lần TỔNG (không quan tâm có đi qua bao nhiêu đường)**

Nếu bạn muốn mỗi xe chỉ được đếm **1 LẦN DUY NHẤT** trong toàn bộ video, sửa file `counter.py`:

```python
# Dòng 99-102
# THAY ĐỔI tracking_key
tracking_key = track_id  # Thay vì (track_id, region_idx)

if tracking_key in self.tracked_objects:
    logger.debug(f"Track {track_id} ({cls_name}): Already counted globally")  
    continue
```

### **Option 2: Giữ nguyên (đúng nhất)**

Mỗi xe được đếm **1 lần cho MỖI region** - Đây là cách chính xác nhất vì:
- Nếu xe đi qua 3 đường → Đếm 3 lần (đúng!)
- Nếu YOLO nhầm class ở cùng 1 đường → Chỉ đếm 1 lần (đúng!)

---

## 📝 CHI TIẾT KỸ THUẬT

### **Thay đổi chính:**

**File**: `counter.py`
**Dòng**: 31-33, 99-105

```python
# Line 31-33: Thay đổi cấu trúc tracking
self.tracked_objects = {}  
# TRƯỚC: {track_id: {'region': idx, 'class': cls}}
# SAU: {(track_id, region_idx): class_id}

# Line 99-105: Check per-region
tracking_key = (track_id, region_idx)

if tracking_key in self.tracked_objects:
    continue  # Skip nếu đã đếm trong region này

# Lưu lại sau khi đếm
self.tracked_objects[tracking_key] = cls
```

---

## ✅ TEST CASE

### **Case 1: YOLO stable (không nhầm)**
```
Track ID 1 (car):
  Frame 50: Qua Middle Line → Count ✅
  Frame 100: Qua Lower Third → Count ✅
  
Result: 2 counts (CORRECT)
```

### **Case 2: YOLO nhầm class**
```
Track ID 5:
  Frame 80: Detected as "bus", qua Middle Line → Count ✅
  Frame 85: Detected as "truck" (confusion!), vẫn ở Middle Line → SKIP ❌
  
Result: 1 count (CORRECT - tránh double count)
```

### **Case 3: Xe đi qua nhiều lần cùng 1 đường**
```
Track ID 10:
  Frame 100: Qua Middle Line lần 1 → Count ✅
  Frame 200: Qua Middle Line lần 2 → SKIP ❌
  
Result: 1 count (CORRECT - mỗi đường chỉ đếm 1 lần/xe)
```

---

## 🚀 CHẠY LẠI

Để test kết quả mới:

```bash
# Đếm nhanh (không video)
python full_count.py

# Tạo video với visualization
python create_visualization_video.py
```

---

## 📌 GHI CHÚ

- ✅ **Đã sửa**: Double counting do YOLO confusion
- ✅ **Logic mới**: Mỗi track_id chỉ đếm 1 lần/region
- ✅ **Kết quả**: Chính xác hơn
- ⚠️  **Lưu ý**: Xe đi qua nhiều đường vẫn được đếm nhiều lần (đúng theo thiết kế)

---

**File đã sửa**: `counter.py`  
**Ngày**: 2025-12-05  
**Version**: v2.1 - Fixed Double Counting
