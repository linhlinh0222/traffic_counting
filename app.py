import streamlit as st
import cv2
import tempfile
import os
import time
import yaml
from pathlib import Path
import logging

# Project imports
from utils import load_config, get_video_info
from detector import YOLODetector, SimpleTracker
from counter import TrafficCounter
from visualizer import TrafficVisualizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Traffic Counter YOLOv11", layout="wide")

def save_uploaded_file(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving file: {e}")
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
    st.markdown("Interactive dashboard for vehicle counting and classification using YOLOv11.")

    # Sidebar Configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Model Config
    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    iou_threshold = st.sidebar.slider("IoU Threshold (NMS)", 0.0, 1.0, 0.45, 0.05)
    
    # Load default config
    try:
        config = load_config('config.yaml')
    except Exception as e:
        st.error(f"Could not load config.yaml: {e}")
        return

    # Video Source Selection
    st.header("1. Select Video Source")
    source_type = st.radio("Source", ["Sample Videos", "Upload Video"], horizontal=True)
    
    video_path = None
    if source_type == "Sample Videos":
        video_files = get_video_files()
        if video_files:
            selected_file = st.selectbox("Choose a video", video_files)
            video_path = selected_file
        else:
            st.warning("No videos found in data/videos/")
    else:
        uploaded_file = st.file_uploader("Upload a video", type=['mp4', 'avi', 'mov'])
        if uploaded_file:
            video_path = save_uploaded_file(uploaded_file)

    if not video_path:
        st.info("Please select or upload a video to proceed.")
        return

    # Display Video Info
    try:
        video_info = get_video_info(video_path)
        col1, col2, col3 = st.columns(3)
        col1.metric("Resolution", f"{video_info['width']}x{video_info['height']}")
        col2.metric("FPS", f"{video_info['fps']:.1f}")
        col3.metric("Duration", f"{video_info['duration']:.1f}s")
    except Exception as e:
        st.error(f"Error reading video info: {e}")
        return

    # Region Configuration
    st.header("2. Configure Counting Regions")
    st.markdown("Adjust the Y-coordinate for the counting lines.")
    
    with st.expander("Region Settings", expanded=True):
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

    # Processing Controls
    st.header("3. Run Processing")
    run_btn = st.button("Start Counting", type="primary")
    stop_btn = st.button("Stop")
    
    st_frame = st.empty()
    st_metrics = st.empty()
    
    if run_btn:
        # Initialize components
        status_text = st.empty()
        status_text.text("Initializing model...")
        
        try:
            detector = YOLODetector(
                model_path=config['model']['name'],
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold
            )
            
            tracker = SimpleTracker(
                max_age=config['tracking']['max_age'],
                min_hits=config['tracking']['min_hits'],
                iou_threshold=config['tracking']['iou_threshold']
            )
            
            counter = TrafficCounter(
                regions=regions,
                classes=config['counting']['classes']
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
                counter.update(tracks, prev_tracks)
                import copy
                prev_tracks = copy.deepcopy(tracks)
                
                # Get stats
                class_names = detector.model.names if detector.model else {}
                counts = counter.get_class_names(class_names)
                
                # Visualize
                # Only draw every Nth frame to save performance in Streamlit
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
                    
                    # Display logic based on aspect ratio
                    h, w = vis_frame.shape[:2]
                    if h > w: # Vertical video
                        # Limit width to avoid excessive scrolling
                        st_frame.image(vis_frame, channels="RGB", width=700)
                    else:
                        st_frame.image(vis_frame, channels="RGB", use_container_width=True)
                    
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
