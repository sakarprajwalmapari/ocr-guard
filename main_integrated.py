#!/usr/bin/env python3
"""
ANPR Live Feed System - High Performance with Full Features
Integrates test.py functionality with main_max_fps.py optimizations
"""

import cv2
import os
import re
import numpy as np
# import pandas as pd  # Commented out to avoid compatibility issues
import time
import socket
import threading
import queue
import json
import csv
from datetime import datetime
from collections import deque, defaultdict
from difflib import get_close_matches

try:
    import easyocr
    from ultralytics import YOLO
    print("✅ All dependencies loaded successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    exit(1)

# -----------------------------
# HIGH PERFORMANCE CONFIG
# -----------------------------
USE_IP_CAMERA = True
VIDEO_PATH = "bikes.mp4"
MODEL_PATH = "best.pt"
OUTPUT_VIDEO_PATH = "output_anpr_video_live_optimized.webm"
CSV_OUTPUT_PATH = "valid_plates_live_optimized.csv"
DEBUG_DIR = "debug_crops_live_optimized"
AUTHORIZED_PLATES_FILE = "authorized_plates.txt"

# Performance settings (optimized for detection AND speed)
YOLO_DETECTION_INTERVAL = 5  # Process YOLO more frequently for better detection
OCR_PROCESSING_INTERVAL = 15  # OCR more frequently too
DISPLAY_INTERVAL = 1  # Show every frame for smooth video
PROCESSING_SIZE = (640, 360)  # Larger processing resolution for better detection
DISPLAY_SIZE = (800, 450)  # Display size
MAX_DETECTIONS = 5  # Allow more detections per frame
USE_THREADING = True  # Enable background processing
FRAME_BUFFER_SIZE = 2  # Smaller buffer
DETECTION_CONFIDENCE_THRESHOLD = 0.3  # Lower confidence threshold
DEBUG_DETECTIONS = True  # Enable detection debugging

# Create directories
os.makedirs(DEBUG_DIR, exist_ok=True)

# OCR setup (CPU optimized)
reader = None  # Initialize lazily for better startup time

# Valid state codes (from test.py)
VALID_STATE_CODES = {
    "AP","AR","AS","BR","CH","CG","DN","DD","DL","GA","GJ","HR","HP","JK","JH",
    "KA","KL","LD","MP","MH","MN","ML","MZ","NL","OD","PB","PY","RJ","SK","TN",
    "TS","TR","UP","UK","WB","AN"
}

OCR_CORRECTIONS = {"HH": "MH", "NH": "MH", "HK": "HR", "WK": "WB", "PH": "PB", "MK": "MH"}
PLATE_PATTERN = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$')

# Authorization and tracking (from test.py)
AUTHORIZED_PLATES = set()
TRACKED_PLATES = {}  # track_id -> {plate_number, status, bbox, last_seen, all_predictions}
NEXT_TRACK_ID = 0

# Performance tracking
stats = {'frames': 0, 'fps': 0.0, 'detections': 0, 'authorized': 0, 'unauthorized': 0}
fps_history = deque(maxlen=10)
valid_plates_data = []
predictions_log = []  # Store all predictions for JSON logging

# Threading components
frame_queue = queue.Queue(maxsize=FRAME_BUFFER_SIZE) if USE_THREADING else None
detection_results = {}
ocr_results = {}  # Store OCR results from background processing
ocr_queue = queue.Queue(maxsize=10) if USE_THREADING else None

# -----------------------------
# CAMERA SETUP (Optimized)
# -----------------------------
def get_jetson_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except:
        return "192.168.1.100"

jetson_ip = get_jetson_ip()

IP_CAMERA_URLS = [
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/102",  # Sub stream first for speed
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/101",
    "rtsp://admin:Sakar%24%4012@localhost:8554/Streaming/Channels/101",
    "http://admin:Sakar%24%4012@localhost:8080/video.mjpg"
]

def connect_to_camera():
    """Quick camera connection"""
    if USE_IP_CAMERA:
        print("🌐 Connecting to optimized IP camera...")
        for i, url in enumerate(IP_CAMERA_URLS[:2]):
            try:
                cap = cv2.VideoCapture(url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, _ = cap.read()
                if ret:
                    print(f"✅ Connected to camera {i+1}")
                    cap.release()
                    return url
                cap.release()
            except:
                continue
        print("❌ Using video file")
        return VIDEO_PATH
    return VIDEO_PATH

def setup_video_capture(source):
    """Optimized video capture setup"""
    cap = cv2.VideoCapture(source)
    
    # Performance optimizations
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if source.startswith(('rtsp://', 'http://')):
        # Optimize for IP cameras
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        raise Exception(f"Failed to open: {source}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📊 Video: {width}x{height} @ {fps:.1f} FPS")
    return cap, fps, width, height

# -----------------------------
# JSON LOGGING FUNCTIONS
# -----------------------------
def save_predictions_to_json():
    """Save all predictions to a JSON file with current date"""
    try:
        # Generate filename with current date
        current_date = datetime.now().strftime("%Y-%m-%d")
        json_filename = f"{current_date}.json"
        
        # Prepare comprehensive data structure
        json_data = {
            'session_info': {
                'date': current_date,
                'timestamp': datetime.now().isoformat(),
                'total_predictions': len(predictions_log),
                'total_tracks': len(TRACKED_PLATES),
                'session_stats': stats.copy()
            },
            'predictions': predictions_log,
            'final_track_states': {}
        }
        
        # Add final state of all tracks
        for track_id, track_info in TRACKED_PLATES.items():
            json_data['final_track_states'][str(track_id)] = {
                'final_plate_number': track_info.get('plate_number'),
                'final_status': track_info.get('status'),
                'all_predictions': track_info.get('all_predictions', []),
                'frames_tracked': track_info.get('frames_tracked', 0),
                'ocr_attempts': track_info.get('ocr_attempts', 0),
                'bbox': track_info.get('bbox')
            }
        
        # Save to JSON file
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"📝 Predictions saved to {json_filename}")
        print(f"   Total predictions logged: {len(predictions_log)}")
        return json_filename
        
    except Exception as e:
        print(f"❌ Error saving JSON log: {e}")
        import traceback
        traceback.print_exc()
        return None

def save_periodic_json(force=False):
    """Save JSON periodically to prevent data loss"""
    global predictions_log
    try:
        # Save every 100 predictions or when forced
        if force or len(predictions_log) % 100 == 0:
            current_date = datetime.now().strftime("%Y-%m-%d")
            json_filename = f"{current_date}_backup.json"
            
            json_data = {
                'backup_info': {
                    'timestamp': datetime.now().isoformat(),
                    'predictions_count': len(predictions_log),
                    'stats': stats.copy()
                },
                'predictions': predictions_log[-100:] if not force else predictions_log  # Last 100 or all if forced
            }
            
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            if force:
                print(f"💾 Emergency backup saved to {json_filename}")
    except Exception as e:
        print(f"❌ Backup save error: {e}")

# -----------------------------
# TRACKING FUNCTIONS (from test.py)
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
    """Match new detections to existing tracks - optimized for performance"""
    global NEXT_TRACK_ID
    
    matched_tracks = {}
    unmatched_detections = []
    
    # Remove stale tracks (performance optimized)
    stale_tracks = [tid for tid, info in TRACKED_PLATES.items() 
                    if frame_count - info['last_seen'] > 45]  # Shorter timeout for better performance
    for tid in stale_tracks:
        del TRACKED_PLATES[tid]
    
    # Match detections to existing tracks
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
            TRACKED_PLATES[best_match_id]['frames_tracked'] += 1
            matched_tracks[best_match_id] = det_bbox
            used_track_ids.add(best_match_id)
        else:
            unmatched_detections.append(det_bbox)
    
    # Create new tracks for unmatched detections
    new_tracks = {}
    for det_bbox in unmatched_detections:
        track_id = NEXT_TRACK_ID
        NEXT_TRACK_ID += 1
        TRACKED_PLATES[track_id] = {
            'bbox': det_bbox,
            'plate_number': None,
            'status': None,
            'last_seen': frame_count,
            'frames_tracked': 1,
            'ocr_attempts': 0,
            'all_predictions': []
        }
        new_tracks[track_id] = det_bbox
    
    return matched_tracks, new_tracks

# -----------------------------
# AUTHORIZATION (from test.py)
# -----------------------------
def load_authorized_plates():
    """Load authorized plate numbers from file"""
    global AUTHORIZED_PLATES
    if os.path.exists(AUTHORIZED_PLATES_FILE):
        with open(AUTHORIZED_PLATES_FILE, 'r') as f:
            AUTHORIZED_PLATES = set(line.strip().upper() for line in f if line.strip())
        print(f"✅ Loaded {len(AUTHORIZED_PLATES)} authorized plates")
    else:
        sample_plates = ["MH12AB1234", "MH14CD5678", "DL08EF9012", "KA01AB1234", "TN09XY5678"]
        with open(AUTHORIZED_PLATES_FILE, 'w') as f:
            f.write('\n'.join(sample_plates))
        AUTHORIZED_PLATES = set(sample_plates)
        print(f"ℹ️ Created sample file with {len(sample_plates)} plates")

def update_track_authorization(track_id, plate_number):
    """Update track with new prediction - can upgrade from UNAUTHORIZED to AUTHORIZED"""
    global predictions_log
    track_info = TRACKED_PLATES[track_id]
    
    # Add to predictions history
    if plate_number not in track_info['all_predictions']:
        track_info['all_predictions'].append(plate_number)
    
    # Log this prediction to JSON log
    prediction_entry = {
        'timestamp': datetime.now().isoformat(),
        'track_id': track_id,
        'plate_number': plate_number,
        'bbox': track_info['bbox'],
        'frame_count': track_info.get('last_seen', 0),
        'is_authorized': plate_number in AUTHORIZED_PLATES,
        'all_predictions': track_info['all_predictions'].copy()
    }
    
    # Check if this prediction is authorized
    if plate_number in AUTHORIZED_PLATES:
        if track_info['status'] != "AUTHORIZED":
            old_status = track_info['status'] or "PENDING"
            track_info['plate_number'] = plate_number  # Set the plate number
            track_info['status'] = "AUTHORIZED"
            stats['authorized'] += 1
            prediction_entry['status_change'] = f"{old_status} -> AUTHORIZED"
            print(f"✅ AUTHORIZED: {plate_number} (Track {track_id})")
        else:
            prediction_entry['status_change'] = "Already AUTHORIZED"
        prediction_entry['final_status'] = "AUTHORIZED"
        predictions_log.append(prediction_entry)
        
        # Periodic save
        save_periodic_json()
        return "AUTHORIZED"
    else:
        if track_info['status'] is None:
            track_info['plate_number'] = plate_number  # Set the plate number
            track_info['status'] = "UNAUTHORIZED"
            stats['unauthorized'] += 1
            prediction_entry['status_change'] = "PENDING -> UNAUTHORIZED"
            print(f"⚠️ UNAUTHORIZED: {plate_number} (Track {track_id})")
        else:
            prediction_entry['status_change'] = "Still UNAUTHORIZED"
        prediction_entry['final_status'] = track_info['status']
        predictions_log.append(prediction_entry)
        
        # Periodic save
        save_periodic_json()
        return track_info['status']

# -----------------------------
# OCR PROCESSING (from test.py, optimized)
# -----------------------------
def rotate_image(image, angle):
    """Rotate image by given angle"""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def get_plate_angle_and_correct(image):
    """Get plate angle and correct rotation - simplified for performance"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edges = cv2.Canny(binary, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=50)  # Lower threshold for speed
        
        if lines is None:
            return 0.0, image
        
        angles = []
        for rho, theta in lines[:5, 0]:  # Limit to first 5 lines for speed
            angle = (theta - np.pi/2) * 180/np.pi
            if abs(angle) <= 30:  # Smaller angle range
                angles.append(angle)
        
        if not angles:
            return 0.0, image
        
        median_angle = np.median(angles)
        corrected = rotate_image(image, median_angle)
        return median_angle, corrected
    except:
        return 0.0, image

def preprocess_plate_image(image):
    """Simplified preprocessing for speed"""
    if image is None or image.size == 0:
        return None
    
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        
        # Simplified preprocessing for speed
        norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))  # Smaller grid for speed
        contrast = clahe.apply(norm)
        _, thresh = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Simple morphology
        kernel = np.ones((2, 2), np.uint8)
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Resize if too small
        if morph.shape[0] < 40 or morph.shape[1] < 120:
            morph = cv2.resize(morph, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        
        return morph
    except:
        return None

def extract_text_from_crop(cropped_image, debug_name=None, frame_count=0):
    """Extract text from cropped plate image - optimized version"""
    global reader
    
    try:
        # Initialize OCR reader lazily
        if reader is None:
            reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        
        # Skip very small images
        if cropped_image.shape[0] < 25 or cropped_image.shape[1] < 60:
            return "", ""
        
        # Angle correction (simplified)
        angle, corrected = get_plate_angle_and_correct(cropped_image)
        if debug_name and frame_count % 50 == 0:  # Save debug images less frequently
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_deskewed.jpg"), corrected)
        
        # Preprocessing
        preprocessed = preprocess_plate_image(corrected)
        if preprocessed is None:
            return "", ""
        
        if debug_name and frame_count % 50 == 0:  # Save debug images less frequently
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_preprocessed.jpg"), preprocessed)
        
        # OCR with optimized settings
        results = reader.readtext(preprocessed, detail=0,
                                contrast_ths=0.6, adjust_contrast=0.5,
                                text_threshold=0.5, width_ths=0.8)  # Faster settings
        raw_text = " ".join(results).strip()
        cleaned_text = clean_plate_text(raw_text)
        return raw_text, cleaned_text
        
    except Exception as e:
        if debug_name:
            print(f"OCR Error for {debug_name}: {e}")
        return "", ""

def clean_plate_text(text):
    """Clean OCR text"""
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    return text.replace('O', '0').replace('I', '1').replace('S', '5')

def correct_state_code(code):
    """Correct state code using known corrections"""
    if code in OCR_CORRECTIONS:
        return OCR_CORRECTIONS[code]
    if code not in VALID_STATE_CODES:
        match = get_close_matches(code, VALID_STATE_CODES, n=1, cutoff=0.7)
        if match:
            return match[0]
    return code

def validate_and_correct_plate(plate_text):
    """Validate and correct plate text"""
    if not plate_text or len(plate_text) < 6:
        return plate_text, False
    if not PLATE_PATTERN.match(plate_text):
        return plate_text, False
    state_code = plate_text[:2]
    corrected_state = correct_state_code(state_code)
    corrected_plate = corrected_state + plate_text[2:]
    return corrected_plate, corrected_state in VALID_STATE_CODES

# -----------------------------
# THREADING WORKERS
# -----------------------------
def detection_worker(model):
    """Background detection processing with improved detection"""
    global detection_results
    frame_count = 0
    
    while True:
        try:
            if frame_queue.empty():
                time.sleep(0.001)
                continue
            
            frame_data = frame_queue.get(timeout=0.1)
            if frame_data is None:  # Shutdown signal
                break
            
            frame_id, small_frame, original_frame = frame_data
            frame_count += 1
            
            # Process detection more frequently
            if frame_count % YOLO_DETECTION_INTERVAL != 0:
                continue
            
            # YOLO detection with better settings
            results = model(small_frame, verbose=False, imgsz=640, conf=DETECTION_CONFIDENCE_THRESHOLD)
            
            detections = []
            if DEBUG_DETECTIONS:
                print(f"Frame {frame_id}: Processing detections...")
            
            for result in results:
                if result.boxes is None:
                    continue
                    
                detection_count = 0
                for box in result.boxes:
                    if detection_count >= MAX_DETECTIONS:
                        break
                        
                    conf = box.conf[0].item()
                    if DEBUG_DETECTIONS:
                        print(f"  Detection confidence: {conf:.3f}")
                    
                    if conf > DETECTION_CONFIDENCE_THRESHOLD:
                        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                        
                        # Validate detection size and aspect ratio
                        w, h = x2-x1, y2-y1
                        aspect_ratio = w/h if h > 0 else 0
                        
                        if DEBUG_DETECTIONS:
                            print(f"  Detection box: ({x1},{y1},{x2},{y2}) size: {w}x{h} ratio: {aspect_ratio:.2f}")
                        
                        # More lenient size and ratio constraints
                        if w > 20 and h > 10 and 1.0 < aspect_ratio < 8.0:
                            detections.append([x1, y1, x2, y2, conf])
                            detection_count += 1
                            if DEBUG_DETECTIONS:
                                print(f"  ✅ Valid detection added: conf={conf:.3f}")
                        elif DEBUG_DETECTIONS:
                            print(f"  ❌ Detection rejected: size or ratio constraints")
            
            if DEBUG_DETECTIONS:
                print(f"Frame {frame_id}: Found {len(detections)} valid detections")
            
            # Store results
            detection_results[frame_id] = detections
            
            # Add OCR tasks to queue if we have detections
            if detections and not ocr_queue.full():
                scale_x = original_frame.shape[1] / small_frame.shape[1]
                scale_y = original_frame.shape[0] / small_frame.shape[0]
                ocr_queue.put((frame_id, detections, original_frame, scale_x, scale_y))
            
            # Cleanup old results
            if len(detection_results) > 20:
                oldest_key = min(detection_results.keys())
                del detection_results[oldest_key]
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Detection thread error: {e}")
            import traceback
            traceback.print_exc()

def ocr_worker():
    """Background OCR processing with result storage"""
    global ocr_results, stats
    while True:
        try:
            ocr_data = ocr_queue.get(timeout=1.0)
            if ocr_data is None:  # Shutdown signal
                break
            
            frame_id, detections, original_frame, scale_x, scale_y = ocr_data
            
            # Process OCR for detections
            for i, (x1, y1, x2, y2, conf) in enumerate(detections):
                # Scale back to original frame size
                x1_orig = int(x1 * scale_x)
                y1_orig = int(y1 * scale_y)
                x2_orig = int(x2 * scale_x)
                y2_orig = int(y2 * scale_y)
                
                # Extract crop
                cropped = original_frame[y1_orig:y2_orig, x1_orig:x2_orig]
                if cropped.size > 0:
                    debug_name = f"frame{frame_id}_det{i}"
                    raw_text, cleaned_text = extract_text_from_crop(cropped, debug_name, frame_id)
                    
                    if cleaned_text and len(cleaned_text) >= 6:
                        corrected_text, is_valid = validate_and_correct_plate(cleaned_text)
                        if is_valid:
                            # Store result for main thread
                            ocr_result = {
                                'frame_id': frame_id,
                                'bbox': [x1_orig, y1_orig, x2_orig, y2_orig],
                                'confidence': conf,
                                'raw_text': raw_text,
                                'cleaned_text': cleaned_text,
                                'corrected_text': corrected_text,
                                'debug_name': debug_name,
                                'timestamp': time.time()
                            }
                            # Store in global results
                            if frame_id not in ocr_results:
                                ocr_results[frame_id] = []
                            ocr_results[frame_id].append(ocr_result)
                            
                            if DEBUG_DETECTIONS:
                                print(f"🔍 OCR Result: {corrected_text} (conf={conf:.3f}) in frame {frame_id}")
                            
        except queue.Empty:
            continue
        except Exception as e:
            print(f"OCR thread error: {e}")

# -----------------------------
# DRAWING FUNCTIONS
# -----------------------------
def draw_tracked_plate(frame, track_id, track_info):
    """Draw tracked plate with status (from test.py)"""
    x1, y1, x2, y2 = track_info['bbox']
    status = track_info['status']
    plate_number = track_info['plate_number']
    
    # Color based on status
    if status == "AUTHORIZED":
        color = (0, 255, 0)  # Green
    elif status == "UNAUTHORIZED":
        color = (0, 0, 255)  # Red
    else:
        color = (0, 255, 255)  # Yellow for pending
    
    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Display text
    if plate_number and status:
        display_text = f"ID:{track_id} {plate_number} - {status}"
    else:
        display_text = f"ID:{track_id} Processing..."
    
    # Background for text
    text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    cv2.rectangle(frame, (x1, y1-25), (x1 + text_size[0] + 5, y1), color, -1)
    cv2.putText(frame, display_text, (x1+3, y1-5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

def draw_optimized_overlay(frame, frame_count, current_fps, width, height):
    """Ultra-optimized overlay drawing with detection info"""
    # Essential performance info
    cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Detection and tracking info
    cv2.putText(frame, f"Detections: {stats['detections']}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(frame, f"Tracks: {len(TRACKED_PLATES)}", (10, 80), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Status info
    if frame_count % 30 == 0:  # Update every 30th frame
        cv2.putText(frame, f"Frame: {frame_count}", (10, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, f"Auth: {stats['authorized']} | Unauth: {stats['unauthorized']}", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Show if detection debugging is on
    if DEBUG_DETECTIONS:
        cv2.putText(frame, "DEBUG MODE", (width-100, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

# -----------------------------
# MAIN HIGH PERFORMANCE LOOP
# -----------------------------
def main():
    print("🚗 ANPR High Performance with Full Features")
    print("="*55)
    print(f"Threading: {'ON' if USE_THREADING else 'OFF'}")
    print(f"Processing: {PROCESSING_SIZE} | Display: {DISPLAY_SIZE}")
    print(f"Detection Interval: {YOLO_DETECTION_INTERVAL}")
    print(f"JSON Logging: ENABLED (saves as {datetime.now().strftime('%Y-%m-%d')}.json)")
    print("="*55)
    
    # Initialize session log entry
    session_start = datetime.now()
    predictions_log.append({
        'session_start': session_start.isoformat(),
        'type': 'session_info',
        'config': {
            'threading': USE_THREADING,
            'processing_size': PROCESSING_SIZE,
            'display_size': DISPLAY_SIZE,
            'detection_interval': YOLO_DETECTION_INTERVAL,
            'ocr_interval': OCR_PROCESSING_INTERVAL,
            'debug_mode': DEBUG_DETECTIONS
        }
    })
    
    try:
        # Load model and data
        print("🤖 Loading YOLO model...")
        model = YOLO(MODEL_PATH)
        model.overrides.update({'verbose': False, 'save': False})
        load_authorized_plates()
        
        # Test JSON writing capability
        try:
            test_file = f"test_{datetime.now().strftime('%H%M%S')}.json"
            with open(test_file, 'w') as f:
                json.dump({"test": "JSON write capability OK"}, f)
            os.remove(test_file)
            print("✅ JSON writing capability verified")
        except Exception as e:
            print(f"⚠️ JSON write test failed: {e}")
            print("   Predictions may not be saved properly")
        
        # Setup camera
        video_source = connect_to_camera()
        cap, fps, orig_width, orig_height = setup_video_capture(video_source)
        
        # Setup video output (use MP4 instead of WebM for better compatibility)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        OUTPUT_VIDEO_PATH_MP4 = OUTPUT_VIDEO_PATH.replace('.webm', '.mp4')
        out = cv2.VideoWriter(OUTPUT_VIDEO_PATH_MP4, fourcc, 30, DISPLAY_SIZE)
        
        # Start worker threads
        detection_thread = None
        ocr_thread = None
        if USE_THREADING:
            detection_thread = threading.Thread(target=detection_worker, args=(model,), daemon=True)
            detection_thread.start()
            ocr_thread = threading.Thread(target=ocr_worker, daemon=True)
            ocr_thread.start()
            print("✅ Worker threads started")
        
        # Main loop variables
        frame_count = 0
        start_time = time.time()
        fps_counter = 0
        fps_timer = time.time()
        
        # Create window
        cv2.namedWindow('ANPR High Performance', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('ANPR High Performance', DISPLAY_SIZE[0], DISPLAY_SIZE[1])
        
        print("🚀 High performance ANPR started - targeting 30+ FPS...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("📹 Stream ended")
                break
            
            frame_count += 1
            stats['frames'] = frame_count
            
            # Resize frame for display
            display_frame = cv2.resize(frame, DISPLAY_SIZE)
            processing_frame = cv2.resize(frame, PROCESSING_SIZE)
            
            # Handle detections and tracking
            detections = []
            current_detections = []
            
            if USE_THREADING:
                # Add frame to processing queue
                if not frame_queue.full():
                    frame_queue.put((frame_count, processing_frame, frame), block=False)
                
                # Get detection results
                if frame_count in detection_results:
                    current_detections = detection_results[frame_count]
                    stats['detections'] += len(current_detections)
                
                # Process OCR results from background thread (check recent frames)
                frames_to_check = range(max(1, frame_count - 100), frame_count + 1)
                for check_frame in frames_to_check:
                    if check_frame in ocr_results:
                        for ocr_result in ocr_results[check_frame]:
                            bbox = ocr_result['bbox']
                            corrected_text = ocr_result['corrected_text']
                            
                            # Count this as a valid detection
                            if check_frame not in ocr_results:
                                stats['detections'] += 1
                            
                            # Find matching track or create new one
                            scaled_bbox = [
                                int(bbox[0] * DISPLAY_SIZE[0] / orig_width),
                                int(bbox[1] * DISPLAY_SIZE[1] / orig_height),  
                                int(bbox[2] * DISPLAY_SIZE[0] / orig_width),
                                int(bbox[3] * DISPLAY_SIZE[1] / orig_height)
                            ]
                            
                            # Try to match to existing tracks
                            matched_track_id = None
                            for track_id, track_info in TRACKED_PLATES.items():
                                if calculate_iou(scaled_bbox, track_info['bbox']) > 0.5:
                                    matched_track_id = track_id
                                    break
                            
                            # Create new track if no match
                            if matched_track_id is None:
                                global NEXT_TRACK_ID
                                matched_track_id = NEXT_TRACK_ID
                                NEXT_TRACK_ID += 1
                                TRACKED_PLATES[matched_track_id] = {
                                    'bbox': scaled_bbox,
                                    'last_seen': frame_count,
                                    'frames_tracked': 1,
                                    'all_predictions': [],
                                    'status': None,
                                    'plate_number': None,
                                    'ocr_attempts': 0
                                }
                            
                            # Update track with OCR result
                            track_info = TRACKED_PLATES[matched_track_id]
                            track_info['all_predictions'].append(corrected_text)
                            current_status = update_track_authorization(matched_track_id, corrected_text)
                            
                            # Update global statistics
                            if current_status == "AUTHORIZED" and track_info.get('counted_auth', False) != True:
                                track_info['counted_auth'] = True
                            elif current_status == "UNAUTHORIZED" and track_info.get('counted_unauth', False) != True:
                                track_info['counted_unauth'] = True
                                
                            if DEBUG_DETECTIONS:
                                print(f"📊 Track {matched_track_id}: {corrected_text} -> {current_status}")
                            
                            # Save to database
                            valid_plates_data.append({
                                'track_id': matched_track_id,
                                'frame_number': check_frame,
                                'timestamp': check_frame / fps,
                                'filename': f"{ocr_result['debug_name']}.jpg",
                                'raw_text': ocr_result['raw_text'],
                                'cleaned_text': ocr_result['cleaned_text'],
                                'corrected_text': corrected_text,
                                'bbox': f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
                                'status': current_status,
                                'ocr_attempt': track_info['ocr_attempts'],
                                'all_predictions': ','.join(track_info['all_predictions']),
                                'is_valid': True
                            })
                        
                        # Clean up processed OCR results
                        del ocr_results[check_frame]
            else:
                # Direct processing (fallback) with improved detection
                if frame_count % YOLO_DETECTION_INTERVAL == 0:
                    try:
                        results = model(processing_frame, verbose=False, imgsz=640, conf=DETECTION_CONFIDENCE_THRESHOLD)
                        count = 0
                        
                        if DEBUG_DETECTIONS:
                            print(f"Direct processing frame {frame_count}...")
                        
                        for result in results:
                            if result.boxes is None:
                                continue
                            for box in result.boxes:
                                if count >= MAX_DETECTIONS:
                                    break
                                conf = box.conf[0].item()
                                
                                if DEBUG_DETECTIONS:
                                    print(f"  Direct detection confidence: {conf:.3f}")
                                
                                if conf > DETECTION_CONFIDENCE_THRESHOLD:
                                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                                    w, h = x2-x1, y2-y1
                                    aspect_ratio = w/h if h > 0 else 0
                                    
                                    # More lenient constraints
                                    if w > 20 and h > 10 and 1.0 < aspect_ratio < 8.0:
                                        current_detections.append([x1, y1, x2, y2, conf])
                                        count += 1
                                        if DEBUG_DETECTIONS:
                                            print(f"  ✅ Direct detection added: conf={conf:.3f}")
                        
                        stats['detections'] += len(current_detections)
                        
                        if DEBUG_DETECTIONS and current_detections:
                            print(f"Direct processing found {len(current_detections)} detections")
                            
                    except Exception as e:
                        if DEBUG_DETECTIONS:
                            print(f"Direct detection error: {e}")
                        pass
            
            # Track detections and scale coordinates
            if current_detections:
                if DEBUG_DETECTIONS:
                    print(f"Frame {frame_count}: Processing {len(current_detections)} detections for tracking")
                
                scale_x = DISPLAY_SIZE[0] / PROCESSING_SIZE[0]
                scale_y = DISPLAY_SIZE[1] / PROCESSING_SIZE[1]
                
                scaled_detections = []
                for x1, y1, x2, y2, conf in current_detections:
                    scaled_x1 = int(x1 * scale_x)
                    scaled_y1 = int(y1 * scale_y) 
                    scaled_x2 = int(x2 * scale_x)
                    scaled_y2 = int(y2 * scale_y)
                    scaled_detections.append([scaled_x1, scaled_y1, scaled_x2, scaled_y2])
                    
                    if DEBUG_DETECTIONS:
                        print(f"  Scaled detection: ({scaled_x1},{scaled_y1},{scaled_x2},{scaled_y2}) conf={conf:.3f}")
                
                # Track detections
                matched_tracks, new_tracks = match_detections_to_tracks(scaled_detections, frame_count)
                all_active_tracks = {**matched_tracks, **new_tracks}
                
                if DEBUG_DETECTIONS:
                    print(f"  Tracking result: {len(matched_tracks)} matched, {len(new_tracks)} new tracks")
                
                # Process OCR for tracks (less frequently)
                if not USE_THREADING:  # Only if not using threading
                    for track_id, bbox in all_active_tracks.items():
                        track_info = TRACKED_PLATES[track_id]
                        
                        # OCR processing conditions
                        should_try_ocr = (
                            track_info['ocr_attempts'] == 0 or  # First attempt
                            (track_info['status'] != "AUTHORIZED" and track_info['frames_tracked'] % OCR_PROCESSING_INTERVAL == 0) or
                            (track_info['status'] is None and track_info['ocr_attempts'] < 3)
                        )
                        
                        if should_try_ocr:
                            track_info['ocr_attempts'] += 1
                            x1, y1, x2, y2 = bbox
                            
                            # Scale back to original frame
                            orig_scale_x = orig_width / DISPLAY_SIZE[0]
                            orig_scale_y = orig_height / DISPLAY_SIZE[1]
                            orig_x1 = int(x1 * orig_scale_x)
                            orig_y1 = int(y1 * orig_scale_y)
                            orig_x2 = int(x2 * orig_scale_x) 
                            orig_y2 = int(y2 * orig_scale_y)
                            
                            cropped = frame[orig_y1:orig_y2, orig_x1:orig_x2]
                            if cropped.size > 0:
                                debug_name = f"track{track_id}_frame{frame_count}_attempt{track_info['ocr_attempts']}"
                                cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}.jpg"), cropped)
                                
                                raw_text, cleaned_text = extract_text_from_crop(cropped, debug_name, frame_count)
                                
                                if cleaned_text:
                                    corrected_text, is_valid = validate_and_correct_plate(cleaned_text)
                                    
                                    if is_valid:
                                        current_status = update_track_authorization(track_id, corrected_text)
                                        
                                        # Save to database
                                        valid_plates_data.append({
                                            'track_id': track_id,
                                            'frame_number': frame_count,
                                            'timestamp': frame_count / fps,
                                            'filename': f"{debug_name}.jpg",
                                            'raw_text': raw_text,
                                            'cleaned_text': cleaned_text,
                                            'corrected_text': corrected_text,
                                            'bbox': f"{orig_x1},{orig_y1},{orig_x2},{orig_y2}",
                                            'status': current_status,
                                            'ocr_attempt': track_info['ocr_attempts'],
                                            'all_predictions': ','.join(track_info['all_predictions']),
                                            'is_valid': True
                                        })
            
            # Draw all tracked plates
            for track_id, track_info in TRACKED_PLATES.items():
                draw_tracked_plate(display_frame, track_id, track_info)
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 30:
                elapsed = time.time() - fps_timer
                current_fps = fps_counter / elapsed if elapsed > 0 else 0
                fps_history.append(current_fps)
                stats['fps'] = sum(fps_history) / len(fps_history)
                fps_counter = 0
                fps_timer = time.time()
            
            # Draw overlay
            draw_optimized_overlay(display_frame, frame_count, stats['fps'], 
                                 DISPLAY_SIZE[0], DISPLAY_SIZE[1])
            
            # Save and display frame
            out.write(display_frame)
            cv2.imshow('ANPR High Performance', display_frame)
            
            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f"anpr_capture_{frame_count}.jpg", display_frame)
                print(f"💾 Saved frame {frame_count}")
        
        # Cleanup
        print("\n🔄 Shutting down...")
        if USE_THREADING:
            if frame_queue: 
                try:
                    frame_queue.put(None)
                except:
                    pass
            if ocr_queue: 
                try:
                    ocr_queue.put(None)
                except:
                    pass
            if detection_thread: detection_thread.join(timeout=2)
            if ocr_thread: ocr_thread.join(timeout=2)
        
        try:
            cap.release()
            out.release()
            cv2.destroyAllWindows()
        except:
            pass
        
        # Save results to CSV (from test.py)
        # Save results to CSV (using csv module instead of pandas)
        if valid_plates_data:
            try:
                with open(CSV_OUTPUT_PATH, 'w', newline='', encoding='utf-8') as csvfile:
                    if valid_plates_data:
                        fieldnames = valid_plates_data[0].keys()
                        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(valid_plates_data)
                print(f"\n💾 Saved results to {CSV_OUTPUT_PATH}")
                
                # Calculate statistics manually
                unique_tracks = len(set(row['track_id'] for row in valid_plates_data))
                authorized_tracks = len(set(row['track_id'] for row in valid_plates_data if row.get('status') == 'AUTHORIZED'))
                unauthorized_tracks = len(set(row['track_id'] for row in valid_plates_data if row.get('status') == 'UNAUTHORIZED'))
                
                print(f"\n📋 TRACKING & AUTHORIZATION SUMMARY")
                print("="*50)
                print(f"Total unique tracks: {unique_tracks}")
                print(f"Tracks authorized: {authorized_tracks}")
                print(f"Tracks unauthorized: {unauthorized_tracks}")
                print(f"Total OCR attempts: {len(valid_plates_data)}")
            except Exception as e:
                print(f"❌ Error saving CSV: {e}")
        
        # Save predictions to JSON log
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        predictions_log.append({
            'type': 'session_end',
            'timestamp': datetime.now().isoformat(),
            'total_runtime_seconds': total_time,
            'final_stats': stats.copy(),
            'total_frames_processed': frame_count,
            'average_fps': avg_fps
        })
        json_filename = save_predictions_to_json()
        # Performance summary
        
        print(f"\n📊 PERFORMANCE SUMMARY")
        print("="*40)
        print(f"Total frames: {frame_count}")
        print(f"Average FPS: {avg_fps:.1f}")
        print(f"Peak FPS: {max(fps_history) if fps_history else 0:.1f}")
        print(f"Total detections: {stats['detections']}")
        print(f"Authorized: {stats['authorized']}")
        print(f"Unauthorized: {stats['unauthorized']}")
        print(f"Runtime: {total_time:.1f}s")
        
        if avg_fps >= 30:
            print("🎉 EXCELLENT: Achieved 30+ FPS target!")
        elif avg_fps >= 25:
            print("✅ VERY GOOD: Close to target")
        else:
            print("⚠️ GOOD: Performance achieved")
        
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
        print("💾 Saving emergency backup...")
        save_periodic_json(force=True)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("💾 Saving emergency backup...")
        save_periodic_json(force=True)
        import traceback
        traceback.print_exc()
    
    print("\n✅ High Performance ANPR Complete!")

if __name__ == "__main__":
    main()