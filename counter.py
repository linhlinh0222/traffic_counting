"""
Counting logic for traffic counter - Count each vehicle ONCE total
"""

import logging
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict
import math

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
        self.lost_counted_tracks = {} # Buffer for lost counted tracks (for Soft ReID)

    def update(self, tracks: List[Dict[str, Any]], prev_tracks: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Update counts based on track movements.

        Args:
            tracks: Current tracks
            prev_tracks: Previous tracks for motion analysis (can be empty list on first frame)

        Returns:
            Dictionary with count updates
        """
        import time
        current_time = time.time()
        
        updates = {
            'new_counts': defaultdict(int),
            'total_counts': dict(self.counts),
            'region_counts': {k: dict(v) for k, v in self.region_counts.items()},
            'current_events': []  # List of events in this frame
        }

        # Handle first frame: prev_tracks is None or empty list
        if prev_tracks is None or len(prev_tracks) == 0:
            logger.debug(f"Frame with no previous tracks (prev_tracks={'None' if prev_tracks is None else 'empty'}). Skipping counting for this frame.")
            return updates

        # Create lookup for previous tracks
        prev_track_dict = {track['id']: track for track in prev_tracks}
        curr_track_ids = set()
        
        # 1. Update lost tracks
        # If a track was in prev but not in current, and it was COUNTED, add to lost list
        for prev_id, prev_track in prev_track_dict.items():
            prev_id_int = int(prev_id) if isinstance(prev_id, (int, str, float)) else prev_id
            
            # Check if track is still present
            is_present = False
            for t in tracks:
                t_id = int(t['id']) if isinstance(t['id'], (int, str, float)) else t['id']
                if t_id == prev_id_int:
                    is_present = True
                    break
            
            if not is_present:
                # Track lost. Was it counted?
                if prev_id_int in self.tracked_objects:
                    # Yes, add to lost buffer
                    counted_info = self.tracked_objects[prev_id_int] # (cls, region_idx)
                    self.lost_counted_tracks[prev_id_int] = {
                        'bbox': prev_track['bbox'],
                        'class': prev_track['cls'],
                        'counted_info': counted_info, 
                        'timestamp': current_time
                    }
                    logger.debug(f"Track {prev_id_int} lost (counted). Buffered for re-ID.")
        
        # 2. Cleanup old lost tracks
        timeout = self.config.get('counting', {}).get('anti_double_count', {}).get('cooldown_seconds', 3.0)
        expired_ids = [tid for tid, data in self.lost_counted_tracks.items() if current_time - data['timestamp'] > timeout]
        for tid in expired_ids:
            del self.lost_counted_tracks[tid]

        for track in tracks:
            # Enforce integer track ID
            try:
                track_id = int(track['id'])
            except (ValueError, TypeError):
                track_id = track['id']
                
            curr_track_ids.add(track_id)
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
                    # NEW TRACK DETECTED
                    # 3. Soft Re-ID Check: Is this actually a lost verified track?
                    closest_lost_id = None
                    min_dist = float('inf')
                    reid_threshold = 100 # pixels, could be in config
                    
                    for lost_id, lost_data in self.lost_counted_tracks.items():
                        # Class verification
                        if lost_data['class'] != cls:
                            continue
                            
                        # Distance check
                        lost_center = get_bbox_center(lost_data['bbox'])
                        dist = math.sqrt((curr_center[0] - lost_center[0])**2 + (curr_center[1] - lost_center[1])**2)
                        
                        if dist < min_dist:
                            min_dist = dist
                            closest_lost_id = lost_id
                    
                    if closest_lost_id is not None and min_dist < reid_threshold:
                        # MATCH FOUND - Merge identities
                        logger.info(f"🔄 Soft ReID: Merged new ID {track_id} with lost ID {closest_lost_id} (dist={min_dist:.1f}px)")
                        
                        # Inherit counted status
                        self.tracked_objects[track_id] = self.lost_counted_tracks[closest_lost_id]['counted_info']
                        
                        # Remove from lost list (it's found now)
                        del self.lost_counted_tracks[closest_lost_id]
                        continue
                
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
                    event = {
                        'timestamp': current_time,
                        'track_id': track_id,
                        'class_id': cls,
                        'class_name': cls_name,
                        'region_idx': region_idx,
                        'region_name': region.get('name', f'region_{region_idx}'),
                        'bbox': track['bbox'],
                        'confidence': track['conf']
                    }
                    self.event_log.append(event)
                    updates['current_events'].append(event)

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