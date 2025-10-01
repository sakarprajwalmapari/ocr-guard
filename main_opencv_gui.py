#!/usr/bin/env python3
"""
ANPR Live Feed System with OpenCV GUI
Uses OpenCV's built-in GUI instead of Tkinter to avoid segmentation faults
"""

import cv2
import os
import re
import numpy as np
import time
import socket
import threading
from datetime import datetime
from collections import defaultdict, deque

try:
    import easyocr
    from ultralytics import YOLO
    print("✅ All dependencies loaded successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    exit(1)

# -----------------------------
# CONFIG
# -----------------------------
USE_IP_CAMERA = True
VIDEO_PATH = "bikes.mp4"
MODEL_PATH = "best.pt"
DEBUG_DIR = "debug_crops_live"
AUTHORIZED_PLATES_FILE = "authorized_plates.txt"

# Performance optimization settings
YOLO_DETECTION_INTERVAL = 5  # Process YOLO every 5th frame (was 3)
OCR_PROCESSING_INTERVAL = 30  # OCR every 30th frame (was 10)
FRAME_SKIP_COUNT = 2  # Skip frames for display to maintain smooth video
MAX_DETECTIONS_PER_FRAME = 3  # Limit detections to process
RESIZE_FACTOR = 0.5  # Resize frames for faster processing

# Create directories
os.makedirs(DEBUG_DIR, exist_ok=True)

# IP Camera Configuration
def get_jetson_ip():
    """Get Jetson device IP address"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except:
        return "192.168.1.100"

jetson_ip = get_jetson_ip()

# IP Camera URLs
IP_CAMERA_URLS = [
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/101",
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/102", 
    "rtsp://admin:Sakar%24%4012@localhost:8554/Streaming/Channels/101",
    "http://admin:Sakar%24%4012@localhost:8080/video.mjpg",
    "http://localhost:8080/video.mjpg",
    "rtsp://192.168.1.45:554/stream"
]

# Global variables
AUTHORIZED_PLATES = set()
TRACKED_PLATES = {}
NEXT_TRACK_ID = 0
stats = {
    'total_frames': 0,
    'total_detections': 0,
    'authorized_count': 0,
    'unauthorized_count': 0,
    'current_fps': 0.0
}

# Message log for display
message_log = deque(maxlen=10)

# -----------------------------
# TRACKING FUNCTIONS
# -----------------------------
def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0.0

def match_detections_to_tracks(detections, frame_count, iou_threshold=0.3):
    """Match new detections to existing tracks"""
    global NEXT_TRACK_ID
    
    # Remove stale tracks
    stale_tracks = [tid for tid, info in TRACKED_PLATES.items() 
                    if frame_count - info['last_seen'] > 30]
    for tid in stale_tracks:
        del TRACKED_PLATES[tid]
    
    matched_tracks = {}
    unmatched_detections = []
    used_track_ids = set()
    
    for det_bbox in detections:
        best_match_id = None
        best_iou = iou_threshold
        
        for track_id, track_info in TRACKED_PLATES.items():
            if track_id in used_track_ids:
                continue
                
            iou = calculate_iou(det_bbox, track_info['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_match_id = track_id
        
        if best_match_id is not None:
            TRACKED_PLATES[best_match_id]['bbox'] = det_bbox
            TRACKED_PLATES[best_match_id]['last_seen'] = frame_count
            matched_tracks[best_match_id] = det_bbox
            used_track_ids.add(best_match_id)
        else:
            unmatched_detections.append(det_bbox)
    
    # Create new tracks
    for det_bbox in unmatched_detections:
        track_id = NEXT_TRACK_ID
        NEXT_TRACK_ID += 1
        TRACKED_PLATES[track_id] = {
            'bbox': det_bbox,
            'plate_number': None,
            'status': 'DETECTING',
            'last_seen': frame_count,
            'ocr_attempts': 0
        }
        matched_tracks[track_id] = det_bbox
    
    return matched_tracks

# -----------------------------
# CAMERA FUNCTIONS
# -----------------------------
def test_camera_connection(url, timeout=3):
    """Test camera connection"""
    try:
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if url.startswith(('rtsp://', 'http://')):
            try:
                cap.set(cv2.CAP_PROP_TIMEOUT, timeout * 1000)
            except:
                pass
        
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            return True, frame.shape[:2]
        return False, None
    except:
        return False, None

def connect_to_camera():
    """Connect to the first working camera"""
    if USE_IP_CAMERA:
        add_message("🌐 Searching for IP cameras...")
        for i, url in enumerate(IP_CAMERA_URLS[:3]):
            add_message(f"Testing camera {i+1}...")
            success, resolution = test_camera_connection(url, timeout=2)
            if success:
                add_message(f"✅ Connected to camera {i+1}")
                return url
            time.sleep(0.5)
        
        add_message("❌ No IP cameras found, using video file")
        return VIDEO_PATH
    else:
        add_message("📁 Using video file")
        return VIDEO_PATH

def setup_video_capture(source):
    """Setup video capture with performance optimizations"""
    cap = cv2.VideoCapture(source)
    
    if source.startswith(('rtsp://', 'http://')):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for low latency
        cap.set(cv2.CAP_PROP_FPS, 30)  # Request 30 FPS
        try:
            cap.set(cv2.CAP_PROP_TIMEOUT, 3000)  # Shorter timeout
        except:
            pass
    
    if not cap.isOpened():
        raise Exception(f"Failed to open: {source}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps <= 0 or fps > 60:
        fps = 30  # Target 30 FPS
    
    # Optimize resolution for performance
    if width > 1280:
        new_width = 1280
        new_height = int(height * (1280 / width))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, new_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, new_height)
        width, height = new_width, new_height
    
    return cap, fps, width, height

# -----------------------------
# AUTHORIZATION
# -----------------------------
def load_authorized_plates():
    """Load authorized plates"""
    global AUTHORIZED_PLATES
    try:
        if os.path.exists(AUTHORIZED_PLATES_FILE):
            with open(AUTHORIZED_PLATES_FILE, 'r') as f:
                AUTHORIZED_PLATES = {line.strip().upper() for line in f if line.strip()}
            add_message(f"✅ Loaded {len(AUTHORIZED_PLATES)} authorized plates")
        else:
            sample_plates = ["MH12AB1234", "MH14CD5678", "DL08EF9012", "KA01AB1234", "TN09XY5678"]
            with open(AUTHORIZED_PLATES_FILE, 'w') as f:
                f.write('\n'.join(sample_plates))
            AUTHORIZED_PLATES = set(sample_plates)
            add_message(f"ℹ️ Created sample file with {len(sample_plates)} plates")
    except Exception as e:
        add_message(f"⚠️ Error loading plates: {e}")
        AUTHORIZED_PLATES = set()

# -----------------------------
# MESSAGE LOGGING
# -----------------------------
def add_message(message):
    """Add message to log with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    message_log.append(f"[{timestamp}] {message}")
    print(message)  # Also print to console

# -----------------------------
# OCR PROCESSING (Optimized)
# -----------------------------
def extract_plate_text(cropped_image):
    """Extract text from plate image - optimized version"""
    try:
        # Initialize OCR reader once
        if not hasattr(extract_plate_text, 'reader'):
            extract_plate_text.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        
        # Skip very small images
        if cropped_image.shape[0] < 20 or cropped_image.shape[1] < 50:
            return ""
        
        # Resize if too small for better OCR
        if cropped_image.shape[1] < 120:
            scale = 120 / cropped_image.shape[1]
            new_width = int(cropped_image.shape[1] * scale)
            new_height = int(cropped_image.shape[0] * scale)
            cropped_image = cv2.resize(cropped_image, (new_width, new_height))
        
        # Simple preprocessing - grayscale only for speed
        gray = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
        
        # OCR with optimized settings
        results = extract_plate_text.reader.readtext(gray, detail=0, 
                                                   width_ths=0.8,  # Faster settings
                                                   height_ths=0.8)
        if results:
            text = ''.join(results).upper()
            # Basic cleaning
            text = re.sub(r'[^A-Z0-9]', '', text)
            return text
        return ""
    except:
        return ""

# -----------------------------
# DRAWING FUNCTIONS
# -----------------------------
def draw_tracked_plate(frame, track_id, track_info):
    """Draw tracked plate on frame"""
    x1, y1, x2, y2 = track_info['bbox']
    status = track_info['status']
    plate_number = track_info['plate_number']
    
    # Color based on status
    if status == "AUTHORIZED":
        color = (0, 255, 0)  # Green
    elif status == "UNAUTHORIZED":
        color = (0, 0, 255)  # Red
    else:
        color = (0, 255, 255)  # Yellow for detecting
    
    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    
    # Display text
    if plate_number:
        display_text = f"ID:{track_id} {plate_number} - {status}"
    else:
        display_text = f"ID:{track_id} DETECTING..."
    
    # Background for text
    text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    cv2.rectangle(frame, (x1, y1-30), (x1 + text_size[0] + 10, y1), color, -1)
    cv2.putText(frame, display_text, (x1+5, y1-8), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

def draw_control_panel(frame, width, height):
    """Draw optimized control panel overlay"""
    panel_height = 180  # Reduced height
    panel_y = height - panel_height
    
    # Simplified semi-transparent background
    cv2.rectangle(frame, (10, panel_y), (width-10, height-10), (0, 0, 0), -1)
    
    # Title - smaller font
    cv2.putText(frame, "ANPR Control Panel", (20, panel_y + 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Statistics - optimized layout
    y_pos = panel_y + 45
    stats_text = [
        f"Frames: {stats['total_frames']}",
        f"FPS: {stats['current_fps']:.1f}",
        f"Detections: {stats['total_detections']}",
        f"Auth: {stats['authorized_count']}",
        f"Unauth: {stats['unauthorized_count']}"
    ]
    
    for i, text in enumerate(stats_text):
        cv2.putText(frame, text, (20 + (i * 140), y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    # Recent messages - only last 3
    y_pos += 25
    cv2.putText(frame, "Recent:", (20, y_pos), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    for i, msg in enumerate(list(message_log)[-3:]):  # Show last 3 messages only
        y_pos += 15
        cv2.putText(frame, msg[:70], (20, y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    # Controls - smaller font
    cv2.putText(frame, "Q=Quit | S=Save | R=Reconnect | P=Panel", 
                (20, height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

# -----------------------------
# MAIN PROCESSING
# -----------------------------
def main():
    print("🚗 ANPR Live Feed System with OpenCV GUI")
    print("="*55)
    print(f"IP Camera Mode: {'ENABLED' if USE_IP_CAMERA else 'DISABLED'}")
    print(f"Camera URLs: {len(IP_CAMERA_URLS)}")
    print("="*55)
    
    try:
        # Load model and plates
        add_message("🤖 Loading YOLO model...")
        model = YOLO(MODEL_PATH)
        model.overrides['verbose'] = False  # Reduce YOLO verbosity
        load_authorized_plates()
        
        # Connect to camera
        video_source = connect_to_camera()
        cap, fps, width, height = setup_video_capture(video_source)
        
        add_message("🎬 Starting optimized live feed...")
        
        frame_count = 0
        display_frame_count = 0
        start_time = time.time()
        fps_counter = 0
        fps_start_time = time.time()
        show_panel = True
        last_detection_time = 0
        
        # Create window
        cv2.namedWindow('ANPR Live Feed System', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('ANPR Live Feed System', 1000, 700)  # Smaller window
        
        add_message("✅ System optimized - 30+ FPS target...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                if video_source.startswith(('rtsp://', 'http://')):
                    add_message("⚠️ Stream lost, reconnecting...")
                    cap.release()
                    time.sleep(0.5)  # Shorter wait
                    try:
                        cap, fps, width, height = setup_video_capture(video_source)
                        continue
                    except:
                        add_message("❌ Reconnection failed")
                        break
                else:
                    add_message("📹 End of video")
                    break
            
            frame_count += 1
            stats['total_frames'] = frame_count
            
            # Skip frames for display to maintain smooth video
            if frame_count % FRAME_SKIP_COUNT != 0:
                continue
                
            display_frame_count += 1
            
            # Resize frame for faster processing
            if RESIZE_FACTOR < 1.0:
                processing_frame = cv2.resize(frame, None, fx=RESIZE_FACTOR, fy=RESIZE_FACTOR)
                scale_back = 1.0 / RESIZE_FACTOR
            else:
                processing_frame = frame
                scale_back = 1.0
            
            # YOLO detection with reduced frequency
            detections = []
            current_time = time.time()
            
            if (frame_count % YOLO_DETECTION_INTERVAL == 0 and 
                current_time - last_detection_time > 0.1):  # Minimum 100ms between detections
                
                try:
                    results = model(processing_frame, verbose=False, imgsz=640)  # Smaller image size
                    last_detection_time = current_time
                    
                    detection_count = 0
                    for result in results:
                        if result.boxes is None:
                            continue
                            
                        for box in result.boxes:
                            if detection_count >= MAX_DETECTIONS_PER_FRAME:
                                break
                                
                            confidence = box.conf[0].item()
                            if confidence > 0.7:  # Higher threshold for better quality
                                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                                
                                # Scale back to original size if needed
                                if scale_back != 1.0:
                                    x1, y1, x2, y2 = [int(coord * scale_back) for coord in [x1, y1, x2, y2]]
                                
                                x1, y1, x2, y2 = max(0,x1), max(0,y1), min(width,x2), min(height,y2)
                                
                                # Size and aspect ratio filters
                                w, h = x2-x1, y2-y1
                                if w > 60 and h > 25 and w/h > 1.5 and w/h < 6:
                                    detections.append([x1, y1, x2, y2])
                                    detection_count += 1
                    
                    stats['total_detections'] += len(detections)
                    
                    # Track detections
                    if detections:
                        matched_tracks = match_detections_to_tracks(detections, frame_count)
                        
                        # OCR processing with even lower frequency
                        for track_id, bbox in matched_tracks.items():
                            track_info = TRACKED_PLATES[track_id]
                            
                            if (track_info['ocr_attempts'] < 2 and 
                                frame_count % OCR_PROCESSING_INTERVAL == 0 and
                                track_info['status'] == 'DETECTING'):
                                
                                track_info['ocr_attempts'] += 1
                                x1, y1, x2, y2 = bbox
                                
                                # Extract and process plate
                                cropped = frame[y1:y2, x1:x2]
                                if cropped.size > 0:
                                    plate_text = extract_plate_text(cropped)
                                    
                                    if plate_text and len(plate_text) >= 6:
                                        track_info['plate_number'] = plate_text
                                        
                                        if plate_text in AUTHORIZED_PLATES:
                                            track_info['status'] = 'AUTHORIZED'
                                            stats['authorized_count'] += 1
                                            add_message(f"✅ AUTH: {plate_text}")
                                        else:
                                            track_info['status'] = 'UNAUTHORIZED'
                                            stats['unauthorized_count'] += 1
                                            add_message(f"❌ UNAUTH: {plate_text}")
                
                except Exception as e:
                    add_message(f"⚠️ Detection error: {str(e)[:30]}")
            
            # Draw tracked plates (always show current tracks)
            for track_id, track_info in TRACKED_PLATES.items():
                draw_tracked_plate(frame, track_id, track_info)
            
            # Minimal info overlay
            cv2.putText(frame, f"Frame: {frame_count}", (10, 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Calculate and display FPS every 15 frames
            fps_counter += 1
            if fps_counter >= 15:
                elapsed = time.time() - fps_start_time
                stats['current_fps'] = fps_counter / elapsed if elapsed > 0 else 0
                fps_counter = 0
                fps_start_time = time.time()
            
            # Draw control panel (less frequently)
            if show_panel and display_frame_count % 3 == 0:  # Update panel every 3rd display frame
                draw_control_panel(frame, width, height)
            
            # Show frame
            cv2.imshow('ANPR Live Feed System', frame)
            
            # Handle keys with minimal processing
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                add_message("🛑 User quit")
                break
            elif key == ord('s'):
                save_name = f"anpr_{frame_count}.jpg"
                cv2.imwrite(save_name, frame)
                add_message(f"💾 Saved: {save_name}")
            elif key == ord('r'):
                add_message("🔄 Reconnecting...")
                cap.release()
                time.sleep(0.5)
                video_source = connect_to_camera()
                cap, fps, width, height = setup_video_capture(video_source)
            elif key == ord('p'):
                show_panel = not show_panel
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final summary
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\n📊 FINAL SESSION SUMMARY")
        print("="*40)
        print(f"Total frames processed: {frame_count}")
        print(f"Total detections: {stats['total_detections']}")
        print(f"Authorized vehicles: {stats['authorized_count']}")
        print(f"Unauthorized vehicles: {stats['unauthorized_count']}")
        print(f"Average FPS: {avg_fps:.1f}")
        print(f"Total runtime: {total_time:.1f}s")
        print(f"Unique tracks: {len(TRACKED_PLATES)}")
        
        # Show final plate results
        if TRACKED_PLATES:
            print(f"\n🎯 DETECTED PLATES:")
            print("-" * 40)
            for track_id, info in TRACKED_PLATES.items():
                if info['plate_number']:
                    status_icon = "✅" if info['status'] == 'AUTHORIZED' else "❌"
                    print(f"   {status_icon} Track {track_id}: {info['plate_number']} ({info['status']})")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✅ ANPR System shutdown complete!")
    print("="*55)

if __name__ == "__main__":
    main()