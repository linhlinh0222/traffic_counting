# Design Document: Image Vehicle Counting

## Overview

This design document outlines the architecture and implementation strategy for adding vehicle counting functionality for static images. Unlike video processing which requires tracking across frames and counting lines, image processing simply needs to detect and count all vehicles present in a single frame.

The key differences from video processing:
- **No tracking needed**: Single frame, no track IDs
- **No counting lines/regions**: Count all vehicles in entire image
- **Simpler logic**: Just detection + counting, no crossing detection
- **Faster processing**: Single inference pass

## Architecture

### Processing Flow for Images

```
Image Upload → Load Image → YOLO Detection → Filter Vehicle Classes → Count by Class → Visualize Results
```

### Key Components

1. **Image Upload Handler**: Handles file upload and validation
2. **YOLODetector**: Detects vehicles in the image (reuse existing)
3. **Image Counter**: Simple counting logic (new, simpler than TrafficCounter)
4. **Visualizer**: Display results with bounding boxes (reuse existing)
5. **Inspector**: Show cropped vehicle images (reuse existing)

## Components and Interfaces

### Image Upload Handler (in app.py)

```python
def save_uploaded_image(uploaded_image) -> str:
    """Save uploaded image to temporary file."""
```

### Image Processing Function (in app.py)

```python
def process_image(image_path: str, detector: YOLODetector, config: dict) -> dict:
    """Process a single image for vehicle counting."""
```

### ImageVehicleCounter Class (new file: image_counter.py)

```python
class ImageVehicleCounter:
    """Simple counter for vehicles in static images."""
    
    def __init__(self, classes: List[int]):
        """Initialize counter with vehicle classes."""
        
    def count_vehicles(self, detections: List[Dict]) -> Dict[str, int]:
        """Count vehicles by class from detections."""
```

## Data Models

### Detection Structure
```python
{
    'bbox': [x1, y1, x2, y2],
    'conf': float,
    'cls': int,
    'cls_name': str,
    'center': [x, y]
}
```

### Count Result Structure
```python
{
    'total': int,
    'car': int,
    'motorcycle': int,
    'truck': int,
    'bus': int,
    'processing_time': float
}
```

## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system.

### Property 1: Vehicle Class Filtering
*For any* set of detections from an image, all returned detections should belong to vehicle classes only (car, motorcycle, bus, truck).
**Validates: Requirements 2.2**

### Property 2: NMS Duplicate Elimination
*For any* pair of detections in the result set, their bounding boxes should not have an IoU (Intersection over Union) greater than the NMS threshold. This ensures that duplicate detections are eliminated.
**Validates: Requirements 2.3**