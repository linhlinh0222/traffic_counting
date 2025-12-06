# Design Document: Vehicle Counting Fix

## Overview

This design document outlines the architecture and implementation strategy for fixing the vehicle counting functionality in the traffic counter application. The main issues to address are:

1. **First frame initialization**: prev_tracks is None on first frame, preventing any counting
2. **Tracking stability**: Ensure consistent track IDs across frames
3. **Crossing detection**: Verify line and polygon crossing logic works correctly
4. **Double counting prevention**: Properly track which vehicles have been counted
5. **Event logging**: Add detailed logging for debugging and verification
6. **Result export**: Ensure counts are exported correctly

## Architecture

### Current Flow
```
Video Frame → YOLO Detection → Tracking → Counting → Visualization → Export
```

### Key Components

1. **YOLODetector**: Detects objects in frames using YOLO11
2. **SimpleTracker**: Maintains track IDs across frames
3. **TrafficCounter**: Counts vehicles crossing regions
4. **TrafficVisualizer**: Visualizes results
5. **DataExporter**: Exports counting results

## Components and Interfaces

### TrafficCounter Class

**Current Issues:**
- `update()` method doesn't handle None prev_tracks properly
- No logging of why vehicles aren't counted
- Crossing detection logic not verified with actual video

**Fixed Interface:**

```python
class TrafficCounter:
    def __init__(self, regions: List[Dict], classes: List[int]):
        """Initialize counter with regions and classes to count"""
        
    def update(self, tracks: List[Dict], prev_tracks: Optional[List[Dict]]) -> Dict:
        """
        Update counts based on track movements.
        
        Args:
            tracks: Current frame tracks
            prev_tracks: Previous frame tracks (can be empty list on first frame)
            
        Returns:
            Dictionary with count updates and debug info
        """
        
    def _check_region_crossing(self, region: Dict, prev_center: Tuple, 
                              curr_center: Tuple, track_id: int) -> bool:
        """Check if vehicle crossed a region, with detailed logging"""
        
    def get_counts(self) -> Dict:
        """Get current counts by class and region"""
        
    def get_events(self) -> List[Dict]:
        """Get detailed event log"""
```

### Main Processing Loop

**Current Issue:**
```python
# ❌ WRONG: prev_tracks starts as empty list, but becomes None on first iteration
prev_tracks = []
while cap.isOpened():
    ret, frame = cap.read()
    detections, tracks = detector.detect_with_tracking(frame, classes, tracker)
    counter.update(tracks, prev_tracks)  # prev_tracks is [] on frame 1, but counter expects None
    prev_tracks = tracks.copy()
```

**Fixed Version:**
```python
# ✓ CORRECT: Always pass list (empty on first frame)
prev_tracks = []
while cap.isOpened():
    ret, frame = cap.read()
    detections, tracks = detector.detect_with_tracking(frame, classes, tracker)
    counter.update(tracks, prev_tracks)  # prev_tracks is [] on frame 1
    prev_tracks = tracks.copy()
```

## Data Models

### Track Structure
```python
{
    'id': int,              # Unique track ID
    'bbox': [x1, y1, x2, y2],  # Bounding box
    'cls': int,             # Class ID (2=car, 3=motorcycle, etc.)
    'cls_name': str,        # Class name
    'conf': float,          # Confidence score
    'center': [x, y],       # Center point
    'age': int,             # Frames since creation
    'hits': int,            # Number of detections
    'missed': int,          # Frames without detection
    'velocity': [vx, vy, vw, vh]  # Velocity for prediction
}
```

### Counting Event Structure
```python
{
    'timestamp': float,     # Unix timestamp
    'track_id': int,        # Track ID
    'class_id': int,        # Class ID
    'class_name': str,      # Class name
    'region_idx': int,      # Region index
    'region_name': str,     # Region name
    'bbox': [x1, y1, x2, y2],  # Bounding box at counting
    'confidence': float,    # Confidence score
    'crossing_type': str    # 'line' or 'polygon'
}
```

### Tracked Objects Structure
```python
{
    track_id: {
        'regions_counted': set,  # Set of region indices already counted
        'class_id': int,
        'first_seen': int,       # Frame number
        'last_seen': int         # Frame number
    }
}
```

## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Property 1: First Frame Initialization
*For any* video, when processing the first frame with empty prev_tracks, the system SHALL NOT count any vehicles but SHALL prepare for counting in subsequent frames.

**Validates: Requirements 1.1, 1.2**

### Property 2: Line Crossing Detection
*For any* vehicle trajectory that crosses a line from one side to the other, the system SHALL detect the crossing and increment the count exactly once.

**Validates: Requirements 2.1, 2.4**

### Property 3: Parallel Movement Non-Detection
*For any* vehicle moving parallel to a line (same side before and after), the system SHALL NOT detect a crossing.

**Validates: Requirements 2.2**

### Property 4: Polygon Entry Detection
*For any* vehicle trajectory that moves from outside a polygon to inside, the system SHALL detect entry and increment the count exactly once.

**Validates: Requirements 3.1, 3.4**

### Property 5: Polygon Persistence Non-Counting
*For any* vehicle that remains inside a polygon across consecutive frames, the system SHALL NOT count it again.

**Validates: Requirements 3.3**

### Property 6: Double Counting Prevention
*For any* vehicle that has been counted for a region, when that vehicle is tracked in subsequent frames, the system SHALL NOT count it again for that same region.

**Validates: Requirements 4.1, 4.2**

### Property 7: Track ID Consistency
*For any* vehicle detected in consecutive frames with sufficient overlap (IoU > threshold), the system SHALL maintain the same track ID.

**Validates: Requirements 5.1**

### Property 8: Event Logging Completeness
*For any* counting event, the system SHALL log all required fields: timestamp, track_id, class_name, region_name, and confidence score.

**Validates: Requirements 6.1**

### Property 9: Export Format Correctness
*For any* export operation, the system SHALL produce valid output in the specified format (CSV or JSON) with all required fields.

**Validates: Requirements 7.1, 7.2, 7.4, 7.5**

## Error Handling

1. **Missing prev_tracks**: Handle gracefully by treating as empty list
2. **Invalid regions**: Validate region configuration on startup
3. **Tracking failures**: Log when tracks are lost or reassigned
4. **Export errors**: Catch and log file I/O errors
5. **Invalid coordinates**: Validate bounding box coordinates

## Testing Strategy

### Unit Tests
- Test line crossing detection with various trajectories
- Test polygon entry detection with various trajectories
- Test double counting prevention logic
- Test event logging format and completeness
- Test export format validation

### Property-Based Tests
- **Property 1**: First frame produces no counts
- **Property 2**: Line crossings are detected correctly
- **Property 3**: Parallel movements don't trigger crossings
- **Property 4**: Polygon entries are detected correctly
- **Property 5**: Polygon persistence doesn't cause recounting
- **Property 6**: Double counting is prevented
- **Property 7**: Track IDs remain consistent
- **Property 8**: All events are logged with required fields
- **Property 9**: Export produces valid format

### Test Configuration
- Use Hypothesis for property-based testing (Python)
- Minimum 100 iterations per property test
- Generate random trajectories, regions, and track data
- Verify against expected behavior

## Implementation Phases

### Phase 1: Fix First Frame Initialization
- Modify main.py to initialize prev_tracks as empty list
- Update counter.update() to handle empty prev_tracks
- Add logging for first frame processing

### Phase 2: Enhance Crossing Detection
- Add detailed logging to _check_region_crossing()
- Verify line crossing logic with test cases
- Verify polygon crossing logic with test cases
- Add debug output for failed crossings

### Phase 3: Improve Tracking Stability
- Review SimpleTracker association logic
- Ensure track IDs are maintained across frames
- Add logging for track creation/deletion

### Phase 4: Implement Event Logging
- Add comprehensive logging to counting events
- Log reasons for non-counting
- Create event log export functionality

### Phase 5: Verify Export Functionality
- Test CSV export format
- Test JSON export format
- Verify all required fields are included

### Phase 6: Write Tests
- Implement unit tests for each component
- Implement property-based tests for correctness properties
- Verify all tests pass
