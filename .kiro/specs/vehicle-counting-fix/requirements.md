# Requirements Document: Vehicle Counting Fix

## Introduction

The traffic counter application is designed to detect and count vehicles crossing predefined regions in video streams using YOLO object detection and tracking. However, the current implementation fails to count vehicles correctly due to critical logic errors in the counting mechanism. This specification defines the requirements for fixing the vehicle counting functionality to ensure accurate and reliable traffic counting.

## Glossary

- **Track**: A unique identifier assigned to a detected object across multiple frames
- **Region**: A defined area (line or polygon) where vehicles are counted when crossing
- **Crossing**: When a vehicle's center point moves from one side of a line to the other, or enters a polygon
- **Frame**: A single image in a video sequence
- **Confidence Score**: The model's confidence level (0-1) that a detection is correct
- **Class ID**: The COCO dataset class identifier (e.g., 2=car, 3=motorcycle, 5=bus, 7=truck)
- **Bounding Box**: Rectangle coordinates [x1, y1, x2, y2] defining object location
- **Center Point**: The geometric center of a bounding box, calculated as ((x1+x2)/2, (y1+y2)/2)

## Requirements

### Requirement 1: Initialize Tracking State

**User Story:** As a traffic monitoring system, I want to properly initialize tracking state on the first frame, so that vehicles are counted from the beginning of video processing.

#### Acceptance Criteria

1. WHEN the counter processes the first frame THEN the system SHALL initialize prev_tracks as an empty list instead of None
2. WHEN prev_tracks is None or empty THEN the system SHALL NOT attempt to count vehicles but SHALL prepare for counting in subsequent frames
3. WHEN the first frame is processed THEN the system SHALL store current tracks for use as prev_tracks in the next frame
4. WHEN transitioning from frame N to frame N+1 THEN the system SHALL use the tracks from frame N as prev_tracks for frame N+1

### Requirement 2: Detect Line Crossings

**User Story:** As a traffic counter, I want to accurately detect when vehicles cross counting lines, so that vehicles entering or exiting regions are counted correctly.

#### Acceptance Criteria

1. WHEN a vehicle's center point moves from one side of a line to the other THEN the system SHALL detect a crossing
2. WHEN a vehicle's center point moves parallel to a line THEN the system SHALL NOT detect a crossing
3. WHEN a vehicle's center point is exactly on a line THEN the system SHALL NOT count it as a crossing
4. WHEN a line crossing is detected THEN the system SHALL increment the count for that vehicle's class and region exactly once
5. WHEN a vehicle crosses the same line multiple times THEN the system SHALL count each crossing separately with different track IDs

### Requirement 3: Detect Polygon Entries

**User Story:** As a traffic counter, I want to accurately detect when vehicles enter polygon regions, so that vehicles in specific zones are counted correctly.

#### Acceptance Criteria

1. WHEN a vehicle's center point moves from outside a polygon to inside THEN the system SHALL detect entry
2. WHEN a vehicle's center point moves from inside a polygon to outside THEN the system SHALL NOT count it as entry
3. WHEN a vehicle is already inside a polygon at frame N and remains inside at frame N+1 THEN the system SHALL NOT count it again
4. WHEN a vehicle enters a polygon THEN the system SHALL increment the count for that vehicle's class and region exactly once

### Requirement 4: Prevent Double Counting

**User Story:** As a traffic counter, I want to ensure each vehicle is counted only once per region, so that traffic statistics are accurate.

#### Acceptance Criteria

1. WHEN a vehicle crosses a region THEN the system SHALL mark it as counted for that region
2. WHEN a vehicle that has already been counted for a region is tracked in subsequent frames THEN the system SHALL NOT count it again for that region
3. WHEN a vehicle exits and re-enters a region THEN the system SHALL count it as a new crossing
4. WHEN a vehicle is assigned a new track ID THEN the system SHALL treat it as a new vehicle and count it separately

### Requirement 5: Maintain Tracking Stability

**User Story:** As a traffic counter, I want stable object tracking across frames, so that vehicles maintain consistent IDs and are counted accurately.

#### Acceptance Criteria

1. WHEN a vehicle is detected in consecutive frames THEN the system SHALL maintain the same track ID if the vehicle is the same object
2. WHEN a vehicle is not detected in a frame but reappears THEN the system SHALL maintain the same track ID if within max_age threshold
3. WHEN a track reaches max_age without detections THEN the system SHALL remove the track
4. WHEN a new detection appears THEN the system SHALL create a new track with a unique ID

### Requirement 6: Log Counting Events

**User Story:** As a system administrator, I want detailed logs of counting events, so that I can debug and verify counting accuracy.

#### Acceptance Criteria

1. WHEN a vehicle is counted THEN the system SHALL log the event with timestamp, track ID, class name, region name, and confidence score
2. WHEN a vehicle is NOT counted THEN the system SHALL log the reason (e.g., "already counted", "not in classes", "no previous track")
3. WHEN processing completes THEN the system SHALL display final counts grouped by class and region
4. WHEN an error occurs during counting THEN the system SHALL log the error with sufficient context for debugging

### Requirement 7: Export Counting Results

**User Story:** As a data analyst, I want to export counting results in standard formats, so that I can analyze traffic patterns in external tools.

#### Acceptance Criteria

1. WHEN processing completes THEN the system SHALL export total counts by vehicle class
2. WHEN processing completes THEN the system SHALL export counts grouped by region and vehicle class
3. WHEN exporting THEN the system SHALL include timestamp and processing metadata
4. WHEN export format is CSV THEN the system SHALL write data in standard CSV format with headers
5. WHEN export format is JSON THEN the system SHALL write data in valid JSON format with proper structure
