"""
Visualization utilities for traffic counter - LARGE FONT VERSION for 4K video
"""

import logging
from typing import Dict, Any, List, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class TrafficVisualizer:
    """
    Handles visualization of detections, tracks, and counts with LARGE fonts.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize visualizer.

        Args:
            config: Visualization configuration
        """
        self.config = config
        self.colors = self._get_class_colors()

    def _get_class_colors(self) -> Dict[str, Tuple[int, int, int]]:
        """
        Get colors for different classes.

        Returns:
            Dictionary mapping class names to BGR colors
        """
        default_colors = {
            'car': (0, 255, 0),
            'motorcycle': (255, 0, 0),
            'bus': (0, 0, 255),
            'truck': (255, 255, 0),
            'person': (255, 0, 255),
            'bicycle': (0, 255, 255)
        }

        # Override with config colors if available
        if 'colors' in self.config:
            for cls, color in self.config['colors'].items():
                if isinstance(color, list) and len(color) == 3:
                    default_colors[cls] = tuple(color)

        return default_colors

    def _get_scale(self, frame: np.ndarray) -> float:
        """
        Calculate scale factor based on frame resolution.
        Reference is 4K (height=2160).
        """
        h, w = frame.shape[:2]
        # Use height as reference, but clamp for extremely small/large videos
        # 2160p -> 1.0
        # 1080p -> 0.5
        scale = h / 2160.0
        return max(0.4, scale)  # Minimum scale to ensure readability

    def draw_detections(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """Draw bounding boxes and labels with dynamic scaling."""
        if not self.config.get('show_boxes', True):
            return frame

        scale = self._get_scale(frame)
        font_scale = 1.5 * scale
        thickness = max(1, int(4 * scale))
        
        for detection in detections:
            bbox = detection['bbox']
            cls_name = detection['cls_name']
            conf = detection['conf']

            # Get color
            color = self.colors.get(cls_name.lower(), (255, 255, 255))

            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            if self.config.get('show_labels', True):
                label = f"{cls_name}"
                if self.config.get('show_conf', True):
                    label += f" {conf:.2f}"

                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )

                text_x, text_y = x1, y1 - baseline - 5
                
                # Ensure label doesn't go off-screen
                if text_y < 0:
                    text_y = y1 + text_height + 10

                cv2.rectangle(frame, (text_x, text_y - text_height - 5),
                            (text_x + text_width + 10, text_y + baseline), color, -1)

                cv2.putText(frame, label, (text_x + 5, text_y),
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

        return frame

    def draw_tracks(self, frame: np.ndarray, tracks: List[Dict[str, Any]]) -> np.ndarray:
        """Draw tracking info with dynamic scaling."""
        if not self.config.get('show_tracks', True):
            return frame

        scale = self._get_scale(frame)
        font_scale = 1.2 * scale
        thickness = max(1, int(3 * scale))

        for track in tracks:
            bbox = track['bbox']
            track_id = track['id']
            cls_name = track['cls_name']

            color = self.colors.get(cls_name.lower(), (255, 255, 255))
            label = f"ID:{track_id}"

            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )

            text_x = int(bbox[0])
            text_y = int(bbox[1]) - 10
            
             # Ensure label doesn't go off-screen
            if text_y < 0:
                text_y = int(bbox[1]) + text_height + 10

            cv2.rectangle(
                frame,
                (text_x, text_y - text_height - baseline - 5),
                (text_x + text_width + 10, text_y),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                label,
                (text_x + 5, text_y - baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness
            )

        return frame

    def draw_regions(self, frame: np.ndarray, regions: List[Dict[str, Any]]) -> np.ndarray:
        """Draw regions with dynamic scaling."""
        scale = self._get_scale(frame)
        font_scale = 1.5 * scale
        thickness = max(1, int(4 * scale))
        line_thickness = max(2, int(8 * scale)) # 8 pixels at 4K -> 2 at 540p

        for region in regions:
            points = np.array(region['points'], np.int32)
            region_type = region['type']
            color = region.get('color', [0, 255, 0])
            name = region.get('name', '')

            if region_type == 'line':
                # Clamp points to frame dimensions to avoid errors
                h, w = frame.shape[:2]
                points[:, 0] = np.clip(points[:, 0], 0, w)
                points[:, 1] = np.clip(points[:, 1], 0, h)
                
                cv2.line(frame, tuple(points[0]), tuple(points[1]), color, line_thickness)
                
                if name:
                    text_pos = ((points[0][0] + points[1][0]) // 2, (points[0][1] + points[1][1]) // 2 - 20)
                    (text_width, text_height), baseline = cv2.getTextSize(
                        name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                    )
                    cv2.rectangle(frame, 
                                (text_pos[0] - 10, text_pos[1] - text_height - 10),
                                (text_pos[0] + text_width + 10, text_pos[1] + 10),
                                (0, 0, 0), -1)
                    cv2.putText(frame, name, text_pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
                    
            elif region_type == 'polygon':
                cv2.polylines(frame, [points], True, color, line_thickness)
                if name:
                    centroid_x = int(np.mean(points[:, 0]))
                    centroid_y = int(np.mean(points[:, 1]))
                    cv2.putText(frame, name, (centroid_x, centroid_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

        return frame

    def draw_counts(self, frame: np.ndarray, counts: Dict[str, Any],
                   position: Tuple[int, int] = (30, 80)) -> np.ndarray:
        """Draw counts with dynamic scaling."""
        if not self.config.get('show_count', True):
            return frame

        scale = self._get_scale(frame)
        font_scale = 1.8 * scale
        thickness = max(2, int(5 * scale))
        line_height = int(70 * scale)
        
        # Adjust position based on scale
        x, y = int(position[0] * scale), int(position[1] * scale)
        if x < 10: x = 10
        if y < 30: y = 30

        overlay = frame.copy()
        
        num_lines = 1
        if 'total' in counts:
            num_lines += len(counts['total'])
        
        bg_height = num_lines * line_height + 20
        bg_width = int(600 * scale)
        
        cv2.rectangle(overlay, (x - 10, y - int(60*scale)), (x + bg_width, y + bg_height - int(60*scale)), 
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        if 'total' in counts:
            cv2.putText(frame, "Total Counts:", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 
                       font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
            y += line_height

            for cls_name, count in counts['total'].items():
                color = self.colors.get(cls_name.lower(), (255, 255, 255))
                cv2.putText(frame, f"{cls_name}: {count}", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                           font_scale, color, thickness, cv2.LINE_AA)
                y += line_height

        return frame

    def draw_fps(self, frame: np.ndarray, fps: float, position: Tuple[int, int] = (30, 30)) -> np.ndarray:
        """Draw FPS with dynamic scaling."""
        scale = self._get_scale(frame)
        font_scale = 1.2 * scale
        thickness = max(1, int(3 * scale))
        
        # Adjust position
        x, y = int(position[0] * scale), int(position[1] * scale)
        if x < 10: x = 10
        if y < 20: y = 20
        
        text = f"FPS: {fps:.1f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        
        cv2.rectangle(frame, 
                     (x - 10, y - text_height - 10),
                     (x + text_width + 10, y + 10),
                     (0, 0, 0), -1)
        
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                   font_scale, (0, 255, 0), thickness, cv2.LINE_AA)
        return frame

    def visualize_frame(self, frame: np.ndarray, detections: List[Dict[str, Any]] = None,
                       tracks: List[Dict[str, Any]] = None, regions: List[Dict[str, Any]] = None,
                       counts: Dict[str, Any] = None, fps: float = None) -> np.ndarray:
        """Complete visualization pipeline."""
        vis_frame = frame.copy()
        if regions: vis_frame = self.draw_regions(vis_frame, regions)
        if detections: vis_frame = self.draw_detections(vis_frame, detections)
        if tracks: vis_frame = self.draw_tracks(vis_frame, tracks)
        if counts: vis_frame = self.draw_counts(vis_frame, counts)
        if fps is not None: vis_frame = self.draw_fps(vis_frame, fps)
        return vis_frame