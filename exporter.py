"""
Data export utilities for traffic counter.
"""

import csv
import json
import os
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path

from utils import ensure_dir


class DataExporter:
    """
    Handles exporting counting data to various formats.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize data exporter.

        Args:
            config: Export configuration
        """
        self.config = config
        self.output_dir = config.get('output_dir', 'data/results/')
        ensure_dir(self.output_dir)

    def export_counts_csv(self, counts: Dict[str, Any], timestamp: float = None) -> str:
        """
        Export counts to CSV format.

        Args:
            counts: Count data
            timestamp: Export timestamp

        Returns:
            Path to exported file
        """
        if timestamp is None:
            import time
            timestamp = time.time()

        dt = datetime.fromtimestamp(timestamp)
        filename = f"traffic_counts_{dt.strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)

            # Write header
            writer.writerow(['Timestamp', 'Region', 'Class', 'Count'])

            # Write total counts
            for class_name, count in counts.get('total', {}).items():
                writer.writerow([dt.isoformat(), 'TOTAL', class_name, count])

            # Write region counts
            for region_name, region_counts in counts.get('by_region', {}).items():
                for class_name, count in region_counts.items():
                    writer.writerow([dt.isoformat(), region_name, class_name, count])

        return filepath

    def export_counts_json(self, counts: Dict[str, Any], timestamp: float = None) -> str:
        """
        Export counts to JSON format.

        Args:
            counts: Count data
            timestamp: Export timestamp

        Returns:
            Path to exported file
        """
        if timestamp is None:
            import time
            timestamp = time.time()

        dt = datetime.fromtimestamp(timestamp)
        filename = f"traffic_counts_{dt.strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.output_dir, filename)

        # Prepare JSON data
        json_data = {
            'timestamp': dt.isoformat(),
            'timestamp_unix': timestamp,
            'counts': counts
        }

        with open(filepath, 'w', encoding='utf-8') as jsonfile:
            json.dump(json_data, jsonfile, indent=2, ensure_ascii=False)

        return filepath

    def export_events_csv(self, events: List[Dict[str, Any]]) -> str:
        """
        Export counting events to CSV.

        Args:
            events: List of counting events

        Returns:
            Path to exported file
        """
        if not events:
            return None

        dt = datetime.fromtimestamp(events[0]['timestamp'])
        filename = f"traffic_events_{dt.strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)

            # Write header
            writer.writerow([
                'Timestamp', 'Track_ID', 'Class_ID', 'Class_Name',
                'Region_Name', 'Confidence', 'Bbox_X1', 'Bbox_Y1', 'Bbox_X2', 'Bbox_Y2'
            ])

            # Write events
            for event in events:
                dt_event = datetime.fromtimestamp(event['timestamp'])
                bbox = event['bbox']
                writer.writerow([
                    dt_event.isoformat(),
                    event['track_id'],
                    event['class_id'],
                    event['class_name'],
                    event['region_name'],
                    event['confidence'],
                    bbox[0], bbox[1], bbox[2], bbox[3]
                ])

        return filepath

    def export_events_json(self, events: List[Dict[str, Any]]) -> str:
        """
        Export counting events to JSON.

        Args:
            events: List of counting events

        Returns:
            Path to exported file
        """
        if not events:
            return None

        dt = datetime.fromtimestamp(events[0]['timestamp'])
        filename = f"traffic_events_{dt.strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.output_dir, filename)

        json_data = {
            'export_timestamp': datetime.now().isoformat(),
            'events': events
        }

        with open(filepath, 'w', encoding='utf-8') as jsonfile:
            json.dump(json_data, jsonfile, indent=2, ensure_ascii=False, default=str)

        return filepath

    def export_data(self, counts: Dict[str, Any], events: List[Dict[str, Any]] = None,
                   timestamp: float = None) -> Dict[str, str]:
        """
        Export both counts and events data.

        Args:
            counts: Count data
            events: Event data
            timestamp: Export timestamp

        Returns:
            Dictionary with exported file paths
        """
        exported_files = {}

        # Export counts
        if self.config.get('enabled', True):
            format_type = self.config.get('format', 'csv').lower()

            if format_type == 'csv':
                filepath = self.export_counts_csv(counts, timestamp)
                exported_files['counts_csv'] = filepath
            elif format_type == 'json':
                filepath = self.export_counts_json(counts, timestamp)
                exported_files['counts_json'] = filepath

        # Export events if available
        if events and self.config.get('enabled', True):
            format_type = self.config.get('format', 'csv').lower()

            if format_type == 'csv':
                filepath = self.export_events_csv(events)
                if filepath:
                    exported_files['events_csv'] = filepath
            elif format_type == 'json':
                filepath = self.export_events_json(events)
                if filepath:
                    exported_files['events_json'] = filepath

        return exported_files