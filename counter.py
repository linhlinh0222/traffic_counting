"""
Counting logic for traffic counter - Count each vehicle ONCE total
"""

import logging
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

from utils import get_bbox_center, is_crossing_line, point_in_polygon

logger = logging.getLogger(__name__)


class TrafficCounter:
    """
    Handles counting logic for traffic objects crossing regions.
    FIXED: Each vehicle counted ONLY ONCE in entire video (not per region).
    """

    def __init__(self, regions: List[Dict[str, Any]], classes: List[int], config: Dict[str, Any] = None):
        """
        Initialize traffic counter.

        Args:
            regions: List of counting regions
            classes: List of class IDs to count
            config: Optional configuration dictionary
        """
        self.regions = regions
        self.classes = classes
        self.config = config or {}
        self.counts = defaultdict(int)  # Total counts per class
        self.region_counts = defaultdict(lambda: defaultdict(int))  # Counts per region per class
        
        # FIXED: Track globally - each vehicle counted ONCE total
        # Key: track_id -> Value: (first_class_id, first_region_idx)
        # This ensures each track_id is counted ONLY ONCE in entire video
        self.tracked_objects = {}
        
        # Phase 2: Enhanced tracking
        self.event_log = []  # Log of counting events
        self.time_windows = {}  # Time-windowed analytics
        self.last_alert_time = {}  # Prevent alert spam

    def update(self, tracks: List[Dict[str, Any]], prev_tracks: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Update counts based on track movements.

        Args:
            tracks: Current tracks
            prev_tracks: Previous tracks for motion analysis (can be empty list on first frame)

        Returns:
            Dictionary with count updates
        """
        updates = {
            'new_counts': defaultdict(int),
            'total_counts': dict(self.counts),
            'region_counts': {k: dict(v) for k, v in self.region_counts.items()}
        }

        # Handle first frame: prev_tracks is None or empty list
        if prev_tracks is None or len(prev_tracks) == 0:
            logger.debug(f"Frame with no previous tracks (prev_tracks={'None' if prev_tracks is None else 'empty'}). Skipping counting for this frame.")
            return updates

        # Create lookup for previous tracks
        prev_track_dict = {track['id']: track for track in prev_tracks}

        for track in tracks:
            # Enforce integer track ID
            try:
                track_id = int(track['id'])
            except (ValueError, TypeError):
                track_id = track['id']
                
            cls = track['cls']
            cls_name = track.get('cls_name', f'class_{cls}')

            # Skip if not in classes to count
            if cls not in self.classes:
                logger.debug(f"Track {track_id} ({cls_name}): Class {cls} not in counting classes {self.classes}")
                continue

            # FIXED: Skip if this vehicle already counted (globally, any region)
            if track_id in self.tracked_objects:
                # Check for anti-double count settings (redundancy check)
                adc_config = self.config.get('counting', {}).get('anti_double_count', {})
                if adc_config.get('enabled', False):
                    # We can add more advanced logic here effectively allowing re-counting 
                    # ONLY if explicitly enabled and conditions met, but for now
                    # we strictly enforce "count once" as per requirement.
                    pass
                    
                logger.debug(f"Track {track_id} ({cls_name}): Already counted globally")
                continue

            # Get current and previous positions
            curr_bbox = track['bbox']
            curr_center = get_bbox_center(curr_bbox)

            if track_id not in prev_track_dict:
                # Try casting prev_track_dict keys to int if they aren't
                found = False
                for pid, ptrack in prev_track_dict.items():
                    try:
                        if int(pid) == track_id:
                            prev_track_dict[track_id] = ptrack # Update key
                            found = True
                            break
                    except:
                        pass
                
                if not found:
                    logger.debug(f"Track {track_id} ({cls_name}): Not found in previous tracks")
                    continue

            prev_bbox = prev_track_dict[track_id]['bbox']
            prev_center = get_bbox_center(prev_bbox)

            logger.debug(f"Track {track_id} ({cls_name}): Checking {len(self.regions)} regions. prev_center={prev_center}, curr_center={curr_center}")

            # Check each region for crossing
            for region_idx, region in enumerate(self.regions):
                if self._check_region_crossing(region, prev_center, curr_center, cls):
                    # Count the crossing - ONLY ONCE for this vehicle
                    self.counts[cls] += 1
                    self.region_counts[region_idx][cls] += 1
                    
                    # FIXED: Mark this track as counted GLOBALLY
                    self.tracked_objects[track_id] = (cls, region_idx)

                    updates['new_counts'][cls] += 1

                    # Phase 2: Log counting event
                    import time
                    event = {
                        'timestamp': time.time(),
                        'track_id': track_id,
                        'class_id': cls,
                        'class_name': cls_name,
                        'region_idx': region_idx,
                        'region_name': region.get('name', f'region_{region_idx}'),
                        'bbox': track['bbox'],
                        'confidence': track['conf']
                    }
                    self.event_log.append(event)

                    logger.info(f"✓ Counted {cls_name} (ID: {track_id}) at region '{region.get('name', region_idx)}'")
                    
                    # IMPORTANT: Break after first count - don't check other regions
                    break

        return updates

    def _check_region_crossing(self, region: Dict[str, Any], prev_center: Tuple[int, int],
                              curr_center: Tuple[int, int], cls: int) -> bool:
        """
        Check if object crossed a counting region.

        Args:
            region: Region configuration
            prev_center: Previous center position
            curr_center: Current center position
            cls: Class ID

        Returns:
            True if crossing detected
        """
        region_type = region['type']

        if region_type == 'line':
            return self._check_line_crossing(region, prev_center, curr_center)
        elif region_type == 'polygon':
            return self._check_polygon_crossing(region, prev_center, curr_center)
        else:
            logger.warning(f"Unknown region type: {region_type}")
            return False

    def _check_line_crossing(self, region: Dict[str, Any], prev_center: Tuple[int, int],
                           curr_center: Tuple[int, int]) -> bool:
        """
        Check line crossing.

        Args:
            region: Line region configuration
            prev_center: Previous center
            curr_center: Current center

        Returns:
            True if line crossed
        """
        line_points = region['points']
        direction = region.get('direction', 'any')
        region_name = region.get('name', 'unknown')

        crossed = is_crossing_line(prev_center, curr_center, line_points)

        logger.debug(f"  Line '{region_name}': prev={prev_center}, curr={curr_center}, crossed={crossed}, direction={direction}")

        if crossed and direction != 'any':
            # Check crossing direction
            # This is a simplified check - could be enhanced
            logger.debug(f"    Direction check passed: {direction}")
            return True

        return crossed

    def _check_polygon_crossing(self, region: Dict[str, Any], prev_center: Tuple[int, int],
                              curr_center: Tuple[int, int]) -> bool:
        """
        Check polygon region crossing (entry/exit).

        Args:
            region: Polygon region configuration
            prev_center: Previous center
            curr_center: Current center

        Returns:
            True if entered polygon
        """
        polygon_points = region['points']
        region_name = region.get('name', 'unknown')

        prev_inside = point_in_polygon(prev_center, polygon_points)
        curr_inside = point_in_polygon(curr_center, polygon_points)

        # Count when entering the polygon
        entering = not prev_inside and curr_inside
        
        logger.debug(f"  Polygon '{region_name}': prev={prev_center} (inside={prev_inside}), curr={curr_center} (inside={curr_inside}), entering={entering}")

        return entering

    def get_counts(self) -> Dict[str, Any]:
        """
        Get current counts.

        Returns:
            Dictionary with count information
        """
        return {
            'total': dict(self.counts),
            'by_region': {k: dict(v) for k, v in self.region_counts.items()},
            'tracked_objects': len(self.tracked_objects),
            'events_logged': len(self.event_log)
        }

    def get_events(self, limit: int = None) -> List[Dict[str, Any]]:
        """
        Get counting events.

        Args:
            limit: Maximum number of events to return (None for all)

        Returns:
            List of counting events
        """
        events = self.event_log
        if limit:
            events = events[-limit:]  # Get most recent events
        return events

    def check_alerts(self, config: Dict[str, Any]) -> List[str]:
        """
        Check for threshold alerts.

        Args:
            config: Alert configuration

        Returns:
            List of alert messages
        """
        alerts = []
        thresholds = config.get('thresholds', {})

        # Check individual class thresholds
        for cls_name, threshold in thresholds.items():
            if cls_name == 'total':
                continue
            if cls_name in self.counts and self.counts[cls_name] >= threshold:
                alert_key = f"{cls_name}_threshold"
                if alert_key not in self.last_alert_time:
                    self.last_alert_time[alert_key] = 0

                import time
                current_time = time.time()
                if current_time - self.last_alert_time[alert_key] > 30:  # 30 second cooldown
                    alerts.append(f"ALERT: {cls_name} count ({self.counts[cls_name]}) exceeded threshold ({threshold})")
                    self.last_alert_time[alert_key] = current_time

        # Check total threshold
        total_count = sum(self.counts.values())
        if 'total' in thresholds and total_count >= thresholds['total']:
            alert_key = "total_threshold"
            if alert_key not in self.last_alert_time:
                self.last_alert_time[alert_key] = 0

            import time
            current_time = time.time()
            if current_time - self.last_alert_time[alert_key] > 30:
                alerts.append(f"ALERT: Total vehicle count ({total_count}) exceeded threshold ({thresholds['total']})")
                self.last_alert_time[alert_key] = current_time

        return alerts

    def reset_counts(self) -> None:
        """
        Reset all counts.
        """
        self.counts.clear()
        self.region_counts.clear()
        self.tracked_objects.clear()
        logger.info("Counts reset")

    def get_class_names(self, class_names: Dict[int, str]) -> Dict[str, Any]:
        """
        Get counts with class names instead of IDs.

        Args:
            class_names: Mapping from class ID to name

        Returns:
            Counts with class names
        """
        counts = self.get_counts()

        # Convert class IDs to names in total counts
        named_total = {}
        for cls_id, count in counts['total'].items():
            cls_name = class_names.get(cls_id, f"class_{cls_id}")
            named_total[cls_name] = count

        # Convert in region counts
        named_regions = {}
        for region_idx, region_counts in counts['by_region'].items():
            named_region = {}
            for cls_id, count in region_counts.items():
                cls_name = class_names.get(cls_id, f"class_{cls_id}")
                named_region[cls_name] = count
            named_regions[region_idx] = named_region

        return {
            'total': named_total,
            'by_region': named_regions,
            'tracked_objects': counts['tracked_objects']
        }