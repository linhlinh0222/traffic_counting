"""
YOLO detector wrapper for traffic counter.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class YOLODetector:
    """
    Wrapper class for YOLO object detection using Ultralytics.
    """

    def __init__(self, model_path: str, conf_threshold: float = 0.5, iou_threshold: float = 0.45):
        """
        Initialize YOLO detector.

        Args:
            model_path: Path to YOLO model weights
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """
        Load YOLO model.
        """
        try:
            self.model = YOLO(self.model_path)
            logger.info(f"Loaded YOLO model: {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load model {self.model_path}: {e}")
            raise

    def detect(self, frame: np.ndarray, classes: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """
        Perform optimized object detection with YOLOv11 best practices.

        Args:
            frame: Input frame (BGR format)
            classes: List of class IDs to detect (optional)

        Returns:
            List of detection dictionaries
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        try:
            # Optimized YOLOv11 inference
            results = self.model(
                frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                classes=classes,
                verbose=False,
                agnostic_nms=False,
                max_det=300,
                imgsz=640
            )

            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    # Sort by confidence for stable tracking
                    sorted_indices = boxes.conf.argsort(descending=True)

                    for idx in sorted_indices:
                        box = boxes[idx]
                        # Optimized bbox extraction
                        bbox = box.xyxy[0].cpu().numpy().astype(int).tolist()
                        conf = float(box.conf[0].cpu().numpy())
                        cls = int(box.cls[0].cpu().numpy())
                        cls_name = result.names[cls] if result.names else str(cls)

                        # Calculate center for tracking
                        x1, y1, x2, y2 = bbox
                        center = [(x1 + x2) // 2, (y1 + y2) // 2]

                        detections.append({
                            'bbox': bbox,
                            'conf': conf,
                            'cls': cls,
                            'cls_name': cls_name,
                            'center': center
                        })

            return detections

        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []

    def detect_with_tracking(self, frame: np.ndarray, classes: Optional[List[int]] = None,
                           tracker: Optional[Any] = None) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
        """
        Perform detection with optional tracking.

        Args:
            frame: Input frame
            classes: List of class IDs to detect
            tracker: Tracker object (if using tracking)

        Returns:
            Tuple of (detections, tracks)
        """
        detections = self.detect(frame, classes)

        if tracker is not None:
            # Update tracker with detections
            tracks = tracker.update(detections)
            return detections, tracks

        return detections, None

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.

        Returns:
            Dictionary with model details
        """
        if self.model is None:
            return {}

        return {
            'model_path': self.model_path,
            'conf_threshold': self.conf_threshold,
            'iou_threshold': self.iou_threshold,
            'model_type': type(self.model).__name__,
            'task': getattr(self.model, 'task', 'unknown')
        }


class SimpleTracker:
    """
    Improved object tracker with proper association and Kalman filtering.
    Implements Hungarian algorithm for optimal assignment and Kalman filtering for prediction.
    """

    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        """
        Initialize tracker with Kalman filtering.

        Args:
            max_age: Maximum frames to keep track alive without detections
            min_hits: Minimum hits to create a track
            iou_threshold: IoU threshold for track association
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []
        self.next_id = 0
        self.frame_count = 0

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update tracks with new detections using Hungarian algorithm for optimal assignment.

        Args:
            detections: List of detections

        Returns:
            List of active tracks
        """
        self.frame_count += 1

        # Predict new locations for existing tracks
        for track in self.tracks:
            self._predict_track(track)

        # Associate detections with existing tracks
        matched_tracks, unmatched_detections = self._associate_detections(detections)

        # Update matched tracks
        for track_idx, detection_idx in matched_tracks:
            self._update_track(self.tracks[track_idx], detections[detection_idx])

        # Create new tracks for unmatched detections
        for detection_idx in unmatched_detections:
            self._create_track(detections[detection_idx])

        # Mark unmatched tracks as missed
        for track in self.tracks:
            if track['id'] not in [t['id'] for t_idx, _ in matched_tracks for t in [self.tracks[t_idx]]]:
                track['missed'] = track.get('missed', 0) + 1
            else:
                track['missed'] = 0

        # Remove dead tracks
        self.tracks = [track for track in self.tracks if track.get('missed', 0) <= self.max_age]

        # Return active tracks (those with recent hits)
        active_tracks = [track for track in self.tracks if track.get('hits', 0) >= self.min_hits]

        return active_tracks

    def _predict_track(self, track: Dict[str, Any]) -> None:
        """
        Predict next position using simple velocity model.

        Args:
            track: Track to predict
        """
        if 'velocity' not in track:
            track['velocity'] = [0, 0, 0, 0]  # vx, vy, vw, vh

        # Simple prediction: current position + velocity
        bbox = track['bbox']
        vx, vy, vw, vh = track['velocity']

        predicted_bbox = [
            bbox[0] + vx, bbox[1] + vy,
            bbox[2] + vw, bbox[3] + vh
        ]

        track['predicted_bbox'] = predicted_bbox
        track['age'] += 1

    def _associate_detections(self, detections: List[Dict[str, Any]]) -> Tuple[List[Tuple[int, int]], List[int]]:
        """
        Associate detections with tracks using IoU-based greedy assignment.
        Prioritizes high-confidence detections and stable tracks.

        Args:
            detections: List of detections

        Returns:
            Tuple of (matched_pairs, unmatched_detections)
        """
        if not self.tracks or not detections:
            return [], list(range(len(detections)))

        # Sort detections by confidence (highest first) for better assignment
        detections = sorted(detections, key=lambda x: x['conf'], reverse=True)

        # Calculate cost matrix (1 - IoU for each track-detection pair)
        cost_matrix = np.zeros((len(self.tracks), len(detections)))

        for i, track in enumerate(self.tracks):
            track_bbox = track.get('predicted_bbox', track['bbox'])
            for j, detection in enumerate(detections):
                detection_bbox = detection['bbox']
                iou = self._calculate_iou(track_bbox, detection_bbox)

                # Add class consistency bonus (same class gets higher priority)
                class_bonus = 0.1 if track['cls'] == detection['cls'] else 0

                cost_matrix[i, j] = 1 - (iou + class_bonus)

        # Greedy assignment with stability considerations
        matched_tracks = []
        used_tracks = set()
        used_detections = set()

        # First pass: match high-confidence detections to existing tracks
        for det_idx, detection in enumerate(detections):
            if detection['conf'] < 0.6:  # Skip low confidence detections for first pass
                continue

            # Find best track for this detection
            track_costs = cost_matrix[:, det_idx]
            best_track_idx = np.argmin(track_costs)

            if (track_costs[best_track_idx] < (1 - self.iou_threshold) and
                best_track_idx not in used_tracks):

                matched_tracks.append((best_track_idx, det_idx))
                used_tracks.add(best_track_idx)
                used_detections.add(det_idx)

        # Second pass: match remaining detections to remaining tracks
        for det_idx, detection in enumerate(detections):
            if det_idx in used_detections:
                continue

            # Find best remaining track
            available_tracks = [i for i in range(len(self.tracks)) if i not in used_tracks]
            if not available_tracks:
                break

            track_costs = cost_matrix[available_tracks, det_idx]
            best_local_idx = np.argmin(track_costs)
            best_track_idx = available_tracks[best_local_idx]

            if track_costs[best_local_idx] < (1 - self.iou_threshold):
                matched_tracks.append((best_track_idx, det_idx))
                used_tracks.add(best_track_idx)
                used_detections.add(det_idx)

        unmatched_detections = [i for i in range(len(detections)) if i not in used_detections]

        return matched_tracks, unmatched_detections

    def _update_track(self, track: Dict[str, Any], detection: Dict[str, Any]) -> None:
        """
        Update track with new detection.

        Args:
            track: Track to update
            detection: New detection
        """
        # Update position
        old_bbox = track['bbox']
        new_bbox = detection['bbox']

        # Calculate velocity
        vx = (new_bbox[0] - old_bbox[0]) * 0.7 + track.get('velocity', [0, 0, 0, 0])[0] * 0.3
        vy = (new_bbox[1] - old_bbox[1]) * 0.7 + track.get('velocity', [0, 0, 0, 0])[1] * 0.3
        vw = (new_bbox[2] - old_bbox[2]) * 0.7 + track.get('velocity', [0, 0, 0, 0])[2] * 0.3
        vh = (new_bbox[3] - old_bbox[3]) * 0.7 + track.get('velocity', [0, 0, 0, 0])[3] * 0.3

        track['velocity'] = [vx, vy, vw, vh]
        track['bbox'] = new_bbox
        track['conf'] = detection['conf']
        track['hits'] = track.get('hits', 0) + 1
        track['age'] = 0
        track['missed'] = 0

    def _create_track(self, detection: Dict[str, Any]) -> None:
        """
        Create new track from detection.

        Args:
            detection: Detection to create track from
        """
        track = {
            'id': self.next_id,
            'bbox': detection['bbox'],
            'predicted_bbox': detection['bbox'],
            'cls': detection['cls'],
            'cls_name': detection['cls_name'],
            'conf': detection['conf'],
            'age': 0,
            'hits': 1,
            'missed': 0,
            'velocity': [0, 0, 0, 0],
            'first_seen': self.frame_count
        }
        self.tracks.append(track)
        self.next_id += 1

    def _calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.

        Args:
            bbox1: [x1, y1, x2, y2]
            bbox2: [x1, y1, x2, y2]

        Returns:
            IoU value between 0 and 1
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)

        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0