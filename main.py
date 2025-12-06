"""
Main entry point for traffic counter application.
"""

import logging
import time
import argparse
import sys
from pathlib import Path
import copy

import cv2

from utils import load_config, setup_logging, calculate_fps, ensure_dir, get_video_info
from detector import YOLODetector, SimpleTracker
from counter import TrafficCounter
from visualizer import TrafficVisualizer
from exporter import DataExporter


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Traffic Counter using YOLO')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--video', type=str, help='Path to input video (overrides config)')
    parser.add_argument('--output', type=str, help='Path to output video (overrides config)')
    parser.add_argument('--display', action='store_true', help='Display video during processing')
    return parser.parse_args()


def process_video(config: dict, args: argparse.Namespace) -> None:
    """
    Process video for traffic counting.

    Args:
        config: Configuration dictionary
        args: Command line arguments
    """
    logger = logging.getLogger(__name__)

    # Override config with command line args
    if args.video:
        config['video']['input_path'] = args.video
    if args.output:
        config['video']['output_path'] = args.output
    if args.display:
        config['video']['display'] = True

    video_path = config['video']['input_path']
    output_path = config['video'].get('output_path')

    # Check if video exists
    if not Path(video_path).exists():
        logger.error(f"Video file not found: {video_path}")
        return

    # Get video info
    try:
        video_info = get_video_info(video_path)
        logger.info(f"Video info: {video_info}")
    except Exception as e:
        logger.error(f"Failed to get video info: {e}")
        return

    # Initialize components
    detector = YOLODetector(
        model_path=config['model']['name'],
        conf_threshold=config['model']['conf'],
        iou_threshold=config['model']['iou']
    )

    tracker = SimpleTracker(
        max_age=config['tracking']['max_age'],
        min_hits=config['tracking']['min_hits'],
        iou_threshold=config['tracking']['iou_threshold']
    )

    counter = TrafficCounter(
        regions=config['counting']['regions'],
        classes=config['counting']['classes']
    )

    visualizer = TrafficVisualizer(config['visualization'])

    # Phase 2: Initialize data exporter
    exporter = DataExporter(config.get('counting', {}).get('export', {}))

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return

    # Setup video writer if output specified
    writer = None
    if output_path:
        ensure_dir(Path(output_path).parent)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            video_info['fps'],
            (int(video_info['width']), int(video_info['height']))
        )
        logger.info(f"Output video will be saved to: {output_path}")

    # Initialize processing
    frame_count = 0
    prev_tracks = []
    processing_start = time.time()
    fps_values = []

    logger.info("Starting video processing...")
    logger.info(f"Video: {video_info['width']}x{video_info['height']}, {video_info['fps']:.1f} FPS, {video_info['frame_count']} frames")
    logger.info(f"Counting regions: {len(config['counting']['regions'])}")
    logger.info(f"Classes to count: {config['counting']['classes']}")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            frame_start_time = time.time()

            # Core processing pipeline
            detections, tracks = detector.detect_with_tracking(frame, config['counting']['classes'], tracker)
            
            # Log frame transition for debugging
            if frame_count == 1:
                logger.debug(f"Frame 1: Initializing with empty prev_tracks (length: {len(prev_tracks)})")
            elif frame_count <= 3:
                logger.debug(f"Frame {frame_count}: prev_tracks length: {len(prev_tracks)}, current tracks: {len(tracks)}")
            
            counter.update(tracks, prev_tracks)

            # Check alerts
            alerts = counter.check_alerts(config.get('counting', {}).get('alerts', {}))
            for alert in alerts:
                logger.warning(alert)

            # Generate visualization
            if writer:
                vis_frame = visualizer.visualize_frame(
                    frame=frame, detections=detections, tracks=tracks,
                    regions=config['counting']['regions'],
                    counts=counter.get_class_names(detector.model.names if detector.model else {}),
                    fps=calculate_fps(processing_start, frame_count)
                )
                writer.write(vis_frame)

            # Display if enabled
            if config['video']['display']:
                display_frame = vis_frame if writer else visualizer.visualize_frame(
                    frame=frame, detections=detections, tracks=tracks,
                    regions=config['counting']['regions'],
                    counts=counter.get_class_names(detector.model.names if detector.model else {}),
                    fps=calculate_fps(processing_start, frame_count)
                )
                cv2.imshow('Traffic Counter', display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Performance tracking
            frame_time = time.time() - frame_start_time
            fps_values.append(1.0 / frame_time if frame_time > 0 else 0)
            prev_tracks = copy.deepcopy(tracks)

            # Progress update
            if frame_count % 50 == 0:
                elapsed = time.time() - processing_start
                eta = (elapsed / frame_count) * (video_info['frame_count'] - frame_count)
                logger.info(f"Processed {frame_count}/{video_info['frame_count']} frames "
                          f"({elapsed:.1f}s elapsed, ETA: {eta:.1f}s)")

    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        raise
    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        # Final statistics
        total_time = time.time() - processing_start
        avg_fps = frame_count / total_time if total_time > 0 else 0
        avg_inference_fps = sum(fps_values) / len(fps_values) if fps_values else 0

        final_counts = counter.get_counts()
        logger.info("=" * 60)
        logger.info("PROCESSING COMPLETED!")
        logger.info("=" * 60)
        logger.info(f"Total frames processed: {frame_count}")
        logger.info(f"Total processing time: {total_time:.2f} seconds")
        logger.info(f"Average processing FPS: {avg_fps:.2f}")
        logger.info(f"Average inference FPS: {avg_inference_fps:.2f}")
        logger.info(f"Processing efficiency: {(avg_fps/video_info['fps'])*100:.1f}% of original video FPS")
        logger.info(f"Events logged: {final_counts.get('events_logged', 0)}")
        logger.info("")
        logger.info("FINAL COUNTS:")
        for class_name, count in final_counts.get('total', {}).items():
            logger.info(f"   {class_name}: {count}")
        logger.info("")
        logger.info("COUNTS BY REGION:")
        for region_name, region_counts in final_counts.get('by_region', {}).items():
            logger.info(f"   {region_name}:")
            for class_name, count in region_counts.items():
                logger.info(f"     {class_name}: {count}")

        # Phase 2: Export final data
        if config.get('counting', {}).get('export', {}).get('enabled', False):
            logger.info("")
            logger.info("Exporting data...")
            exported_files = exporter.export_data(final_counts, counter.get_events())
            logger.info("Data exported successfully!")
            for file_type, filepath in exported_files.items():
                logger.info(f"   {file_type.upper()}: {filepath}")


def main():
    """Main function."""
    args = parse_arguments()

    # Load configuration
    try:
        config = load_config(args.config)
    except Exception as e:
        print(f"Failed to load config: {e}")
        sys.exit(1)

    # Setup logging
    log_config = config.get('logging', {})
    setup_logging(
        log_level=log_config.get('level', 'INFO'),
        log_file=log_config.get('file')
    )

    logger = logging.getLogger(__name__)
    logger.info("Traffic Counter started")
    logger.info(f"Configuration loaded from: {args.config}")

    # Process video
    process_video(config, args)


if __name__ == "__main__":
    main()