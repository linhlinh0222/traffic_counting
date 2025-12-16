import streamlit as st
import cv2
import tempfile
import os
import time
import numpy as np
from pathlib import Path
import logging

# Project imports
from utils import load_config, get_video_info, point_in_polygon
from detector import YOLODetector, SimpleTracker
from counter import TrafficCounter
from image_counter import ImageVehicleCounter
from visualizer import TrafficVisualizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Traffic Counter YOLOv11", layout="wide")


def process_single_image(image_path: str, detector: YOLODetector, config: dict, 
                        conf_threshold: float, iou_threshold: float) -> tuple:
    """
    Process a single image for vehicle counting.
    
    Args:
        image_path: Path to the image file
        detector: YOLODetector instance
        config: Configuration dictionary
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        
    Returns:
        Tuple of (image, detections, counts_result, stats)
    """
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Could not load image")
        
        h, w = img.shape[:2]
        logger.info(f"Processing image: {w}x{h}")
        
        # Ensure minimum width for detection
        if w < 1280:
            scale = 1280 / w
            img = cv2.resize(img, (1280, int(h * scale)))
            logger.info(f"Resized image to: {img.shape[1]}x{img.shape[0]}")
        
        # Update detector thresholds
        detector.conf_threshold = conf_threshold
        detector.iou_threshold = iou_threshold
        
        # Run detection on all classes first (we'll filter in counter)
        detections = detector.detect(img, classes=None)
        logger.info(f"Detected {len(detections)} objects")
        
        # Filter by vehicle classes
        vehicle_classes = config['counting']['classes']
        filtered_detections = [d for d in detections if d['cls'] in vehicle_classes]
        logger.info(f"Filtered to {len(filtered_detections)} vehicles")
        
        # Count vehicles
        counter = ImageVehicleCounter(classes=vehicle_classes)
        counts_result = counter.count_vehicles(filtered_detections)
        stats = counter.get_statistics(filtered_detections)
        
        return img, filtered_detections, counts_result, stats
        
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise


def save_uploaded_file(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

def save_uploaded_image(uploaded_image):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_image.name)[1]) as tmp_file:
            tmp_file.write(uploaded_image.getvalue())
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving image: {e}")
        return None

def get_video_files(directory='data/videos'):
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    files = []
    if os.path.exists(directory):
        for f in os.listdir(directory):
            if any(f.lower().endswith(ext) for ext in video_extensions):
                files.append(os.path.join(directory, f))
    return files

def main():
    st.title("🚗 Traffic Counter System")
    st.markdown("Interactive dashboard for vehicle counting and classification using YOLOv11. Supports both video and image processing.")

    # Sidebar Configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Load default config
    try:
        config = load_config('config.yaml')
    except Exception as e:
        st.error(f"Could not load config.yaml: {e}")
        return

    # Model Config - Default to config.yaml values
    default_conf = config['model'].get('conf', 0.5)
    default_iou = config['model'].get('iou', 0.45)
    
    with st.sidebar:
        st.subheader("🎯 Detection Parameters")
        conf_threshold = st.slider(
            "Confidence Threshold",
            0.0, 1.0, default_conf, 0.01,
            help="Only detections with confidence above this threshold will be considered"
        )
        iou_threshold = st.slider(
            "IoU Threshold (NMS)",
            0.0, 1.0, default_iou, 0.05,
            help="Lower values remove more overlapping detections, higher values keep more"
        )
    
    # Source Selection
    st.header("1. Select Source")
    source_type = st.radio("Source Type", ["Sample Videos", "Upload Video", "Upload Image"], horizontal=True)

    video_path = None
    image_path = None

    if source_type == "Sample Videos":
        video_files = get_video_files()
        if video_files:
            selected_file = st.selectbox("Choose a video", video_files)
            video_path = selected_file
        else:
            st.warning("No videos found in data/videos/")
    elif source_type == "Upload Video":
        uploaded_file = st.file_uploader("Upload a video", type=['mp4', 'avi', 'mov'])
        if uploaded_file:
            video_path = save_uploaded_file(uploaded_file)
    elif source_type == "Upload Image":
        uploaded_image = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png'])
        if uploaded_image:
            image_path = save_uploaded_image(uploaded_image)

    if not video_path and not image_path:
        st.info("Please select or upload a video/image to proceed.")
        return

    # Display media info
    if video_path:
        try:
            video_info = get_video_info(video_path)
            col1, col2, col3 = st.columns(3)
            col1.metric("Resolution", f"{video_info['width']}x{video_info['height']}")
            col2.metric("FPS", f"{video_info['fps']:.1f}")
            col3.metric("Duration", f"{video_info['duration']:.1f}s")
        except Exception as e:
            st.error(f"Error reading video info: {e}")
            return
    elif image_path:
        # Load image to get dimensions
        img = cv2.imread(image_path)
        if img is not None:
            height, width = img.shape[:2]
            col1, col2 = st.columns(2)
            col1.metric("Width", f"{width}px")
            col2.metric("Height", f"{height}px")
        else:
            st.error("Could not load image")
            return

    # Region Configuration
    st.header("2. Configure Counting Regions")

    if source_type == "Upload Image":
        st.info("📸 **Image Mode**: All vehicles will be detected and counted. Regions are optional and can be used to filter results.")
    
    with st.expander("Region Settings", expanded=False):
        if video_path:
            col_r1, col_r2, col_r3 = st.columns(3)

            # Default values from config or safe defaults
            h = video_info['height']

            with col_r1:
                st.subheader("Upper Third")
                y_upper = st.slider("Y Position", 0, h, int(h*0.33), key="y_upper")

            with col_r2:
                st.subheader("Middle Line")
                y_middle = st.slider("Y Position", 0, h, int(h*0.5), key="y_middle")

            with col_r3:
                st.subheader("Lower Third")
                y_lower = st.slider("Y Position", 0, h, int(h*0.66), key="y_lower")

            # Update config with new regions
            regions = [
                {
                    'name': 'Upper Third',
                    'type': 'line',
                    'points': [[0, y_upper], [video_info['width'], y_upper]],
                    'color': [0, 255, 0],
                    'direction': 'any'
                },
                {
                    'name': 'Middle Line',
                    'type': 'line',
                    'points': [[0, y_middle], [video_info['width'], y_middle]],
                    'color': [255, 0, 0],
                    'direction': 'any'
                },
                {
                    'name': 'Lower Third',
                    'type': 'line',
                    'points': [[0, y_lower], [video_info['width'], y_lower]],
                    'color': [0, 0, 255],
                    'direction': 'any'
                }
            ]
        elif image_path:
            # For images, we'll use the default config regions, or allow minimal configuration
            st.info("Using default regions from config for image detection")
            # Use default regions from config
            regions = config.get('counting', {}).get('regions', [])

    # If no regions were defined (which shouldn't happen), use a default
    if 'regions' not in locals():
        regions = config.get('counting', {}).get('regions', [])

    # Processing Controls
    st.header("3. Process Media")
    
    if source_type == "Upload Image":
        col_btn1, col_btn2 = st.columns([2, 1])
        with col_btn1:
            process_btn = st.button("🔍 Detect & Count Vehicles", type="primary", use_container_width=True)
        with col_btn2:
            st.info("⏱️ Fast: Image processing is much faster than video")
        start_btn = process_btn
        stop_btn = None
    else:
        col1, col2 = st.columns([1, 1])
        with col1:
            start_btn = st.button("▶️ Start Counting", type="primary", use_container_width=True)
        with col2:
            stop_btn = st.button("⏹️ Stop", use_container_width=True)

    # Initialize session state for event history
    if 'event_history' not in st.session_state:
        st.session_state.event_history = []

    # Layout: Split 2/3 for video, 1/3 for inspection
    col_media, col_scan = st.columns([2, 1])

    with col_media:
        st.subheader("Media" if image_path else "Live Feed")
        st_frame = st.empty()

    with col_scan:
        st.subheader("👁️ Inspector")
        st.caption("Objects Detected")
        # Initialize placeholders for single-element updates
        inspector_placeholder = st.empty()
        confidence_placeholder = st.empty()

    st_metrics = st.empty()

    if start_btn:
        st.session_state.event_history = [] # Reset history on start

        # Initialize components
        status_text = st.empty()
        status_text.text("Initializing model...")

        try:
            detector = YOLODetector(
                model_path=config['model']['name'],
                conf_threshold=0.3,  # Giảm threshold từ 0.5 xuống 0.3
                iou_threshold=iou_threshold
            )

            # IMAGE PROCESSING PIPELINE
            if image_path:
                status_text.text("Processing image...")

                try:
                    # Process image using simplified pipeline (no tracking needed)
                    img, detections, counts_result, stats = process_single_image(
                        image_path=image_path,
                        detector=detector,
                        config=config,
                        conf_threshold=conf_threshold,
                        iou_threshold=iou_threshold
                    )

                    # Create visualization
                    visualizer = TrafficVisualizer(config['visualization'])

                    # Visualize detections on image
                    vis_img = visualizer.visualize_frame(
                        frame=img,
                        detections=detections,
                        tracks=[],
                        regions=regions,
                        counts={'total': {k: v for k, v in counts_result.items() if k != 'detections'}},
                        fps=0
                    )

                    # Convert BGR to RGB for display
                    vis_img = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)
                    st_frame.image(vis_img, channels="RGB", use_container_width=True)

                    # Update metrics display
                    col_m1, col_m2, col_m3, col_m4, col_m5 = st_metrics.columns(5)
                    col_m1.metric("Total Vehicles", counts_result['total'])
                    col_m2.metric("🚗 Cars", counts_result['car'])
                    col_m3.metric("🏍️ Motorcycles", counts_result['motorcycle'])
                    col_m4.metric("🚚 Trucks", counts_result['truck'])
                    col_m5.metric("🚌 Buses", counts_result['bus'])

                    # INSPECTOR PANEL - Display all detected vehicles
                    st.subheader("📋 Detected Vehicles")
                    
                    if detections:
                        # Create tabs for each vehicle
                        vehicle_tabs = st.tabs([f"{d['cls_name'].upper()} #{i+1}" for i, d in enumerate(detections[:12])])
                        
                        for tab_idx, tab in enumerate(vehicle_tabs):
                            if tab_idx < len(detections):
                                detection = detections[tab_idx]
                                bbox = detection['bbox']
                                x1, y1, x2, y2 = bbox

                                # Clamp to frame
                                h_frame, w_frame = img.shape[:2]
                                x1, y1 = max(0, x1), max(0, y1)
                                x2, y2 = min(w_frame, x2), min(h_frame, y2)

                                if x2 > x1 and y2 > y1:
                                    crop_img = img[y1:y2, x1:x2].copy()
                                    crop_img_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)

                                    with tab:
                                        col_i1, col_i2 = st.columns([2, 1])
                                        with col_i1:
                                            st.image(crop_img_rgb, use_container_width=True)
                                        with col_i2:
                                            st.metric("Class", detection['cls_name'])
                                            st.metric("Confidence", f"{detection['conf']:.3f}")
                                            st.metric("BBox X1", int(bbox[0]))
                                            st.metric("BBox Y1", int(bbox[1]))
                                            st.metric("BBox X2", int(bbox[2]))
                                            st.metric("BBox Y2", int(bbox[3]))
                    else:
                        st.info("No vehicles detected in this image")

                    status_text.success("Image processing complete!")

                    # Clean up temp file
                    if source_type == "Upload Image" and image_path:
                        try:
                            os.remove(image_path)
                        except:
                            pass

                except Exception as e:
                    st.error(f"Error processing image: {e}")
                    logger.error(f"Image processing error: {e}", exc_info=True)
                    if source_type == "Upload Image" and image_path and os.path.exists(image_path):
                        os.remove(image_path)

            else:  # Video processing
                tracker = SimpleTracker(
                    max_age=config['tracking']['max_age'],
                    min_hits=config['tracking']['min_hits'],
                    iou_threshold=config['tracking']['iou_threshold']
                )

                # Pass full config to counter for robust counting
                counter = TrafficCounter(
                    regions=regions,
                    classes=config['counting']['classes'],
                    config=config
                )

                visualizer = TrafficVisualizer(config['visualization'])

                cap = cv2.VideoCapture(video_path)
                frame_count = 0
                prev_tracks = []
                start_time = time.time()

                status_text.text("Processing...")

                while cap.isOpened():
                    if stop_btn:
                        break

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
                    updates = counter.update(tracks, prev_tracks)
                    import copy
                    prev_tracks = copy.deepcopy(tracks)

                    # Handle Counting Events for Inspector
                    if 'current_events' in updates and updates['current_events']:
                        for event in updates['current_events']:
                            # Crop image
                            bbox = event['bbox']
                            x1, y1, x2, y2 = bbox

                            # Clamp to frame
                            h_frame, w_frame = frame.shape[:2]
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(w_frame, x2), min(h_frame, y2)

                            if x2 > x1 and y2 > y1:
                                crop_img = frame[y1:y2, x1:x2].copy()
                                # Convert to RGB
                                crop_img = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)

                                st.session_state.event_history.insert(0, {
                                    'img': crop_img,
                                    'id': event['track_id'],
                                    'class': event['class_name'],
                                    'region': event['region_name'],
                                    'conf': event['confidence']
                                })

                                # Keep only last 3
                                if len(st.session_state.event_history) > 3:
                                    st.session_state.event_history.pop()

                    # Get stats
                    class_names = detector.model.names if detector.model else {}
                    counts = counter.get_class_names(class_names)

                    # Visualize Frame
                    # Only draw every 2nd frame to save performance in Streamlit
                    if frame_count % 2 == 0:
                        vis_frame = visualizer.visualize_frame(
                            frame=frame,
                            detections=detections,
                            tracks=tracks,
                            regions=regions,
                            counts=counts,
                            fps=frame_count / (time.time() - start_time) if frame_count > 0 else 0
                        )

                        # Convert BGR to RGB
                        vis_frame = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)

                        # Display logic
                        h, w = vis_frame.shape[:2]
                        st_frame.image(vis_frame, channels="RGB", use_container_width=True)

                        # Update Inspector Pane
                        # Update Inspector Pane
                        if st.session_state.event_history:
                             # Show ONLY the latest event
                            last_event = st.session_state.event_history[0]

                            inspector_placeholder.image(last_event['img'], caption=f"{last_event['class'].upper()} #{last_event['id']} - {last_event['region']}", use_container_width=True)
                            confidence_placeholder.metric("Confidence", f"{last_event['conf']:.2f}")

                        # Update metrics
                        total = sum(counts['total'].values()) if 'total' in counts else 0
                        cars = counts['total'].get('car', 0) if 'total' in counts else 0
                        motorcycles = counts['total'].get('motorcycle', 0) if 'total' in counts else 0
                        trucks = counts['total'].get('truck', 0) if 'total' in counts else 0
                        buses = counts['total'].get('bus', 0) if 'total' in counts else 0

                        col_m1, col_m2, col_m3, col_m4, col_m5 = st_metrics.columns(5)
                        col_m1.metric("Total Vehicles", total)
                        col_m2.metric("Cars", cars)
                        col_m3.metric("Motorcycles", motorcycles)
                        col_m4.metric("Trucks", trucks)
                        col_m5.metric("Buses", buses)

                cap.release()
                status_text.text("Processing Complete!")

                # Clean up temp file if needed
                if source_type == "Upload Video" and video_path:
                    os.remove(video_path)

        except Exception as e:
            st.error(f"An error occurred during processing: {e}")
            logger.error(f"Processing error: {e}", exc_info=True)

if __name__ == "__main__":
    main()
