"""
Simple counter for vehicles in static images.
Unlike video processing which requires tracking, image counting just counts all detected vehicles.
"""

import logging
from typing import Dict, List, Any
from collections import defaultdict

logger = logging.getLogger(__name__)

# Đảm bảo các class id đúng (ví dụ: COCO dataset)
VEHICLE_CLASSES = {
    'car': 2,
    'motorcycle': 3,
    'bus': 5,
    'truck': 7
}


class ImageVehicleCounter:
    """
    Simple counter for vehicles in static images.
    
    Counts all detected vehicles by class without requiring tracking or crossing detection.
    """

    def __init__(self, classes: List[int], class_names: Dict[int, str] = None):
        """
        Initialize image vehicle counter.

        Args:
            classes: List of class IDs to count (e.g., [2, 7] for car and motorcycle in YOLOv11)
            class_names: Optional mapping of class IDs to class names
        """
        self.classes = classes
        self.class_names = class_names or {}
        self.reset()

    def reset(self) -> None:
        """Reset all counts."""
        self.counts = defaultdict(int)
        self.total = 0

    def count_vehicles(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Count vehicles by class from detections.

        Args:
            detections: List of detection dictionaries with keys:
                - bbox: [x1, y1, x2, y2]
                - conf: confidence score
                - cls: class ID
                - cls_name: class name
                - center: [x, y] center point

        Returns:
            Dictionary with counts by class:
            {
                'total': int,
                'car': int,
                'motorcycle': int,
                'truck': int,
                'bus': int,
                'detections': List[Dict] - list of all detections with class info
            }
        """
        self.reset()

        for detection in detections:
            cls = detection.get('cls')
            cls_name = detection.get('cls_name', str(cls))

            # Only count if class is in our filter list
            if cls in self.classes:
                self.counts[cls_name] += 1
                self.total += 1

        # Format result
        result = {
            'total': self.total,
            'car': self.counts.get('car', 0),
            'motorcycle': self.counts.get('motorcycle', 0),
            'truck': self.counts.get('truck', 0),
            'bus': self.counts.get('bus', 0),
            'detections': detections  # Include all detections for visualization
        }

        logger.debug(f"Counted {self.total} vehicles: {dict(self.counts)}")

        return result

    def count_vehicles_in_region(self, detections: List[Dict[str, Any]], 
                                 regions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Count vehicles that intersect with defined regions.

        Args:
            detections: List of detection dictionaries
            regions: List of region dictionaries with keys:
                - type: 'line' or 'polygon'
                - points: list of [x, y] coordinates

        Returns:
            Same format as count_vehicles but only for vehicles in regions
        """
        from utils import is_crossing_line, point_in_polygon

        filtered_detections = []

        for detection in detections:
            bbox = detection['bbox']
            center_x = (bbox[0] + bbox[2]) // 2
            center_y = (bbox[1] + bbox[3]) // 2
            center = (center_x, center_y)

            # Check if detection intersects any region
            for region in regions:
                region_type = region.get('type', 'line')

                if region_type == 'line':
                    # For line regions, check if center is close to line
                    points = region.get('points', [])
                    if len(points) >= 2:
                        # Calculate distance from center to line
                        x1, y1 = points[0]
                        x2, y2 = points[1]

                        # Point-to-line distance formula
                        if (x2 - x1) ** 2 + (y2 - y1) ** 2 > 0:
                            A = y2 - y1
                            B = x1 - x2
                            C = x2 * y1 - x1 * y2
                            distance = abs(A * center_x + B * center_y + C) / (A**2 + B**2)**0.5

                            if distance < 50:  # Threshold in pixels
                                filtered_detections.append(detection)
                                break

                elif region_type == 'polygon':
                    # For polygon regions, check if center is inside
                    points = region.get('points', [])
                    if len(points) >= 3:
                        if point_in_polygon(center, points):
                            filtered_detections.append(detection)
                            break

        # Count filtered detections
        return self.count_vehicles(filtered_detections)

    def get_statistics(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get detailed statistics about detections.

        Args:
            detections: List of detection dictionaries

        Returns:
            Dictionary with statistics:
            {
                'total': total count,
                'by_class': {class_name: count},
                'confidence': {class_name: [scores]},
                'avg_confidence': {class_name: float}
            }
        """
        stats = {
            'total': len(detections),
            'by_class': defaultdict(int),
            'confidence': defaultdict(list),
            'avg_confidence': defaultdict(float)
        }

        for detection in detections:
            cls_name = detection.get('cls_name', 'unknown')
            conf = detection.get('conf', 0.0)

            stats['by_class'][cls_name] += 1
            stats['confidence'][cls_name].append(conf)

        # Calculate averages
        for cls_name in stats['confidence']:
            scores = stats['confidence'][cls_name]
            stats['avg_confidence'][cls_name] = sum(scores) / len(scores) if scores else 0.0

        return stats
