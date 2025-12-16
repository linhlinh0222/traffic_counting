# Requirements Document: Image Vehicle Counting

## Introduction

The traffic counter application currently supports video processing with counting lines/regions. However, users need the ability to upload a single image and get an accurate count of all vehicles (cars, trucks, buses, motorcycles) present in that image, without requiring counting lines or regions. This specification defines the requirements for implementing accurate vehicle counting in static images.

## Glossary

- **Static Image**: A single photograph or frame containing vehicles to be counted
- **Detection**: The process of identifying and locating objects (vehicles) in an image
- **Bounding Box**: Rectangle coordinates [x1, y1, x2, y2] defining object location in the image
- **Confidence Score**: The model's confidence level (0-1) that a detection is correct
- **Class ID**: The COCO dataset class identifier (e.g., 2=car, 3=motorcycle, 5=bus, 7=truck)
- **Vehicle Classes**: The set of object classes considered as vehicles (car, motorcycle, bus, truck)
- **NMS (Non-Maximum Suppression)**: Algorithm to eliminate duplicate detections of the same object
- **IoU (Intersection over Union)**: Metric measuring overlap between two bounding boxes

## Requirements

### Requirement 1: Image Upload and Processing

**User Story:** As a user, I want to upload an image file, so that I can count vehicles in a static photograph.

#### Acceptance Criteria

1. WHEN a user uploads an image file THEN the system SHALL accept common image formats (JPG, JPEG, PNG)
2. WHEN an image is uploaded THEN the system SHALL display the image dimensions and file information
3. WHEN an image is processed THEN the system SHALL load the image into memory for detection
4. WHEN an image fails to load THEN the system SHALL display an error message to the user
5. WHEN processing completes THEN the system SHALL clean up temporary files

### Requirement 2: Vehicle Detection in Images

**User Story:** As a traffic analyst, I want the system to detect all vehicles in an image, so that I can get accurate vehicle counts.

#### Acceptance Criteria

1. WHEN an image is processed THEN the system SHALL run YOLO detection on the entire image
2. WHEN detections are made THEN the system SHALL filter for vehicle classes only (car, motorcycle, bus, truck)
3. WHEN multiple detections overlap THEN the system SHALL apply NMS to eliminate duplicates
4. WHEN a vehicle is partially visible THEN the system SHALL detect it if confidence exceeds threshold
5. WHEN detection completes THEN the system SHALL return all detected vehicles with bounding boxes and confidence scores

### Requirement 3: Accurate Vehicle Counting

**User Story:** As a user, I want an accurate count of all vehicles in the image, so that I can analyze traffic density.

#### Acceptance Criteria

1. WHEN vehicles are detected THEN the system SHALL count each unique detection exactly once
2. WHEN counting vehicles THEN the system SHALL NOT use counting lines or regions
3. WHEN counting vehicles THEN the system SHALL count all vehicles visible in the entire image
4. WHEN multiple vehicles of the same class are present THEN the system SHALL count each one separately
5. WHEN a vehicle is detected with low confidence THEN the system SHALL exclude it from the count if below threshold

### Requirement 4: Class-Specific Counting

**User Story:** As a traffic analyst, I want counts broken down by vehicle type, so that I can understand the composition of traffic.

#### Acceptance Criteria

1. WHEN counting completes THEN the system SHALL provide total count across all vehicle classes
2. WHEN counting completes THEN the system SHALL provide individual counts for cars
3. WHEN counting completes THEN the system SHALL provide individual counts for motorcycles
4. WHEN counting completes THEN the system SHALL provide individual counts for trucks
5. WHEN counting completes THEN the system SHALL provide individual counts for buses

### Requirement 5: Visual Feedback

**User Story:** As a user, I want to see which vehicles were detected, so that I can verify the counting accuracy.

#### Acceptance Criteria

1. WHEN processing completes THEN the system SHALL display the image with bounding boxes around detected vehicles
2. WHEN displaying detections THEN the system SHALL show the class label for each vehicle
3. WHEN displaying detections THEN the system SHALL show the confidence score for each vehicle
4. WHEN displaying detections THEN the system SHALL use different colors for different vehicle classes
5. WHEN displaying results THEN the system SHALL show count metrics prominently (total, cars, motorcycles, trucks, buses)

### Requirement 6: Inspector Panel

**User Story:** As a user, I want to see detailed information about detected vehicles, so that I can inspect individual detections.

#### Acceptance Criteria

1. WHEN vehicles are detected THEN the system SHALL display cropped images of detected vehicles in the inspector panel
2. WHEN displaying in inspector THEN the system SHALL show the vehicle class name
3. WHEN displaying in inspector THEN the system SHALL show the confidence score
4. WHEN multiple vehicles are detected THEN the system SHALL show the top 3 detections in the inspector
5. WHEN no vehicles are detected THEN the system SHALL display a message indicating no vehicles found

### Requirement 7: Configuration and Thresholds

**User Story:** As a user, I want to adjust detection parameters, so that I can optimize counting for different image conditions.

#### Acceptance Criteria

1. WHEN processing an image THEN the system SHALL use the configured confidence threshold
2. WHEN processing an image THEN the system SHALL use the configured IoU threshold for NMS
3. WHEN a user adjusts thresholds THEN the system SHALL apply the new values to subsequent processing
4. WHEN thresholds are too low THEN the system SHALL detect more vehicles but may include false positives
5. WHEN thresholds are too high THEN the system SHALL detect fewer vehicles but with higher confidence

### Requirement 8: Performance and Efficiency

**User Story:** As a user, I want fast image processing, so that I can quickly analyze multiple images.

#### Acceptance Criteria

1. WHEN processing a standard image (1920x1080) THEN the system SHALL complete detection within 5 seconds
2. WHEN processing a high-resolution image (4K) THEN the system SHALL complete detection within 10 seconds
3. WHEN processing completes THEN the system SHALL display processing time to the user
4. WHEN memory usage exceeds limits THEN the system SHALL handle the error gracefully
5. WHEN processing large images THEN the system SHALL resize if necessary to maintain performance

</content>
</invoke>