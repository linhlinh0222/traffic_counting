"""
Utility functions for traffic counter project.
"""

import logging
import os
import yaml
from typing import Dict, Any, List, Tuple
import numpy as np
import cv2


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to the configuration file

    Returns:
        Dictionary containing configuration parameters
    """
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def setup_logging(log_level: str = 'INFO', log_file: str = None) -> None:
    """
    Setup logging configuration.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file (optional)
    """
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')

    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )


def calculate_fps(start_time: float, frame_count: int) -> float:
    """
    Calculate frames per second.

    Args:
        start_time: Start time of processing
        frame_count: Number of frames processed

    Returns:
        FPS value
    """
    import time
    elapsed_time = time.time() - start_time
    return frame_count / elapsed_time if elapsed_time > 0 else 0


def point_in_polygon(point: Tuple[int, int], polygon: List[Tuple[int, int]]) -> bool:
    """
    Check if a point is inside a polygon using ray casting algorithm.

    Args:
        point: (x, y) coordinates of the point
        polygon: List of (x, y) coordinates defining the polygon

    Returns:
        True if point is inside polygon, False otherwise
    """
    x, y = point
    n = len(polygon)
    inside = False

    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y

    return inside


def line_side(point: Tuple[int, int], line: List[Tuple[int, int]]) -> int:
    """
    Determine which side of a line a point is on.

    Args:
        point: (x, y) coordinates of the point
        line: [(x1, y1), (x2, y2)] defining the line

    Returns:
        1 if point is above/left of line, -1 if below/right, 0 if on line
    """
    x, y = point
    x1, y1 = line[0]
    x2, y2 = line[1]

    # Calculate cross product to determine side
    cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)

    if cross > 0:
        return 1  # Above/left
    elif cross < 0:
        return -1  # Below/right
    else:
        return 0  # On line


def is_crossing_line(prev_center: Tuple[int, int], curr_center: Tuple[int, int],
                     line: List[Tuple[int, int]]) -> bool:
    """
    Check if an object is crossing a line between two positions.

    Args:
        prev_center: Previous center position (x, y)
        curr_center: Current center position (x, y)
        line: [(x1, y1), (x2, y2)] defining the line

    Returns:
        True if crossing occurred, False otherwise
    """
    prev_side = line_side(prev_center, line)
    curr_side = line_side(curr_center, line)
    return prev_side != curr_side and prev_side != 0 and curr_side != 0


def get_bbox_center(bbox: List[float]) -> Tuple[int, int]:
    """
    Calculate center point of a bounding box.

    Args:
        bbox: [x1, y1, x2, y2] bounding box coordinates

    Returns:
        (x, y) center coordinates
    """
    x1, y1, x2, y2 = bbox
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    return (center_x, center_y)


def draw_region(frame: np.ndarray, region: Dict[str, Any], color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    Draw counting region on frame.

    Args:
        frame: Input frame
        region: Region configuration dictionary
        color: Color for drawing (BGR)

    Returns:
        Frame with region drawn
    """
    points = np.array(region['points'], np.int32)

    if region['type'] == 'line':
        cv2.line(frame, tuple(points[0]), tuple(points[1]), color, 2)
    elif region['type'] == 'polygon':
        cv2.polylines(frame, [points], True, color, 2)

    return frame


def ensure_dir(dir_path: str) -> None:
    """
    Ensure directory exists, create if it doesn't.

    Args:
        dir_path: Directory path to ensure
    """
    os.makedirs(dir_path, exist_ok=True)


def get_video_info(video_path: str) -> Dict[str, Any]:
    """
    Get video information.

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    info = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    }

    cap.release()
    return info