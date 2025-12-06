"""
Quick script to count vehicles in 1.mp4 and display results clearly
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sys
import logging
from pathlib import Path

# Import project modules
from utils import load_config, setup_logging, get_video_info
from detector import YOLODetector, SimpleTracker
from counter import TrafficCounter
import cv2
import copy

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def main():
    # Load config
    config = load_config('config.yaml')
    
    # Video info
    video_path = 'data/videos/1.mp4'
    video_info = get_video_info(video_path)
    
    logger.info("="*60)
    logger.info("🚗 TRAFFIC COUNTER - Video 1.mp4")
    logger.info("="*60)
    logger.info(f"Video: {video_info['width']}x{video_info['height']}, {video_info['fps']:.1f} FPS")
    logger.info(f"Total frames: {video_info['frame_count']}")
    logger.info(f"Duration: {video_info['duration']:.1f} seconds")
    logger.info("")
    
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
        classes=config['counting']['classes'],
        config=config
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    prev_tracks = []
    
    logger.info("Processing video...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Detect and track
        detections, tracks = detector.detect_with_tracking(frame, config['counting']['classes'], tracker)
        
        # Update counter
        counter.update(tracks, prev_tracks)
        prev_tracks = copy.deepcopy(tracks)
        
        # Progress update
        if frame_count % 100 == 0:
            logger.info(f"Processed {frame_count}/{video_info['frame_count']} frames...")
    
    cap.release()
    
    # Get final results
    final_counts = counter.get_counts()
    
    logger.info("")
    logger.info("="*60)
    logger.info("📊 KẾT QUẢ ĐẾM XE (FINAL RESULTS)")
    logger.info("="*60)
    logger.info(f"Total frames processed: {frame_count}")
    logger.info("")
    
    # Get class names from model if available, otherwise use default
    if hasattr(detector, 'model') and hasattr(detector.model, 'names'):
        class_names = detector.model.names
    else:
        # Fallback to COCO default
        class_names = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
    
    # Display total counts
    logger.info("TỔNG SỐ LƯỢNG XE (TOTAL VEHICLE COUNTS):")
    logger.info("-" * 60)
    total_vehicles = 0
    
    if 'total' in final_counts and final_counts['total']:
        for class_id, count in final_counts['total'].items():
            class_name = class_names.get(class_id, f'class_{class_id}')
            logger.info(f"  {class_name.upper()}: {count}")
            total_vehicles += count
    else:
        logger.info("  No vehicles detected!")
    
    logger.info("-" * 60)
    logger.info(f"TỔNG CỘNG (TOTAL): {total_vehicles} xe")
    logger.info("")
    
    # Display counts by region
    if 'by_region' in final_counts and final_counts['by_region']:
        logger.info("ĐẾM THEO VÙNG (COUNTS BY REGION):")
        logger.info("-" * 60)
        for region_name, region_counts in final_counts['by_region'].items():
            logger.info(f"  {region_name}:")
            for class_id, count in region_counts.items():
                class_name = class_names.get(class_id, f'class_{class_id}')
                logger.info(f"    - {class_name}: {count}")
    
    logger.info("="*60)

if __name__ == "__main__":
    main()
