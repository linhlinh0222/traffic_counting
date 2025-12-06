"""
Create visualization video with vehicles, bounding boxes, and counting lines
"""
import cv2
import logging
from pathlib import Path
import copy
import time

from utils import load_config, get_video_info
from detector import YOLODetector, SimpleTracker
from counter import TrafficCounter
from visualizer import TrafficVisualizer

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def main():
    # Configuration
    config = load_config('config.yaml')
    
    # Paths from config
    video_path = config.get('video', {}).get('input_path', 'data/videos/1.mp4')
    output_path = config.get('video', {}).get('output_path', 'data/videos/1_with_visualization.mp4')
    
    # Ensure directory exists for output
    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Video info
    video_info = get_video_info(video_path)
    
    logger.info("="*80)
    logger.info("CREATING VISUALIZATION VIDEO")
    logger.info("="*80)
    logger.info(f"Input: {video_path}")
    logger.info(f"Output: {output_path}")
    logger.info(f"Resolution: {video_info['width']}x{video_info['height']}")
    logger.info(f"Total frames: {video_info['frame_count']}")
    logger.info("")
    logger.info("Counting lines:")
    for i, region in enumerate(config['counting']['regions']):
        logger.info(f"  {i+1}. {region['name']}: y={region['points'][0][1]}")
    logger.info("="*80)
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
        classes=config['counting']['classes']
    )
    
    visualizer = TrafficVisualizer(config['visualization'])
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        video_info['fps'],
        (int(video_info['width']), int(video_info['height']))
    )
    
    frame_count = 0
    prev_tracks = []
    start_time = time.time()
    
    logger.info("Processing frames...")
    logger.info("-"*80)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Detect and track
        detections, tracks = detector.detect_with_tracking(
            frame, 
            config['counting']['classes'], 
            tracker
        )
        
        # Update counter
        counter.update(tracks, prev_tracks)
        prev_tracks = copy.deepcopy(tracks)
        
        # Get class names
        class_names = detector.model.names if detector.model else {}
        counts = counter.get_class_names(class_names)
        
        # Create visualization
        vis_frame = visualizer.visualize_frame(
            frame=frame,
            detections=detections,
            tracks=tracks,
            regions=config['counting']['regions'],
            counts=counts,
            fps=frame_count / (time.time() - start_time)
        )
        
        # Write frame
        writer.write(vis_frame)
        
        # Progress
        if frame_count % 50 == 0:
            percent = (frame_count / video_info['frame_count']) * 100
            elapsed = time.time() - start_time
            eta = (elapsed / frame_count) * (video_info['frame_count'] - frame_count)
            logger.info(f"  {frame_count}/{video_info['frame_count']} ({percent:.1f}%) - ETA: {eta:.0f}s")
    
    cap.release()
    writer.release()
    
    # Final stats
    processing_time = time.time() - start_time
    final_counts = counter.get_counts()
    
    logger.info("-"*80)
    logger.info(f"Processing completed in {processing_time:.1f} seconds")
    logger.info(f"Average FPS: {frame_count/processing_time:.1f}")
    logger.info("")
    logger.info("Vehicle counts:")
    if 'total' in final_counts and final_counts['total']:
        for class_id, count in sorted(final_counts['total'].items()):
            class_name = class_names.get(class_id, f'class_{class_id}')
            logger.info(f"  {class_name}: {count}")
    logger.info("")
    logger.info("="*80)
    logger.info(f"VIDEO SAVED: {output_path}")
    logger.info("="*80)

if __name__ == "__main__":
    main()
