import cv2
import os
import re
import numpy as np
import pandas as pd
from difflib import get_close_matches
import easyocr
from ultralytics import YOLO
from collections import defaultdict
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time
import socket
from datetime import datetime

# -----------------------------
# CONFIG
# -----------------------------
# Video source configuration - can be video file or IP camera
VIDEO_PATH = "bikes.mp4"  # Default video file
USE_IP_CAMERA = True  # Set to True to use IP camera, False for video file
CAMERA_INDEX = 0  # Which camera from the list to use (0 = first working camera)

MODEL_PATH = "best.pt"
OUTPUT_VIDEO_PATH = "output_anpr_video_live.webm"
CSV_OUTPUT_PATH = "valid_plates_live.csv"
DEBUG_DIR = "debug_crops_live"
AUTHORIZED_PLATES_FILE = "authorized_plates.txt"

# IP Camera Configuration
def get_jetson_ip():
    """Get Jetson device IP address"""
    try:
        # Connect to a remote server to determine local IP
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except:
        return "192.168.1.100"  # Fallback IP

jetson_ip = get_jetson_ip()

# IP Camera URLs (multiple options for reliability)
IP_CAMERA_URLS = [
    # Authenticated RTSP streams (Primary - Working!)
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/101",  # Main HD stream
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/102",  # Sub stream (lower quality)
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/1",    # Alternative channel 1
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/2",    # Alternative channel 2
    
    # SSH Tunnel RTSP (via tunnel to port 554)
    "rtsp://admin:Sakar%24%4012@localhost:8554/Streaming/Channels/101",     # Via SSH tunnel
    "rtsp://admin:Sakar%24%4012@localhost:8554/Streaming/Channels/102",     # Via SSH tunnel (sub)
    
    # HTTP authenticated streams via SSH tunnel
    "http://admin:Sakar%24%4012@localhost:8080/video.mjpg",        # Authenticated MJPEG
    "http://admin:Sakar%24%4012@localhost:8080/mjpeg",             # Authenticated MJPEG
    "http://admin:Sakar%24%4012@localhost:8080/cgi-bin/mjpeg",     # Authenticated CGI MJPEG
    
    # Fallback unauthenticated URLs (likely to fail but worth trying)
    "http://localhost:8080/video.mjpg",        # Common MJPEG endpoint
    "http://localhost:8080/mjpeg",             # MJPEG stream
    "http://localhost:8080/video",             # Video stream
    "http://localhost:8080/stream",            # Stream endpoint
    "http://localhost:8080/cgi-bin/mjpeg",     # CGI MJPEG
    "http://localhost:8080/snapshot.cgi",      # Snapshot endpoint
    
    # Direct camera URLs (requires direct network access)
    "http://admin:Sakar%24%4012@192.168.1.45/video.mjpg",         # Authenticated MJPEG
    "http://192.168.1.45/video.mjpg",         # MJPEG on port 80
    "rtsp://192.168.1.45:554/stream",         # Generic RTSP stream
    
    # Jetson proxy URLs (if available)
    f"http://{jetson_ip}:8080/video",          # Via Jetson proxy
    f"http://{jetson_ip}/camera/stream",       # Jetson camera service
]

# RTSP Transport Configuration
RTSP_TRANSPORT_TCP = True  # Use TCP transport for more reliable RTSP streaming

# Create directories
os.makedirs(DEBUG_DIR, exist_ok=True)

# OCR setup
reader = easyocr.Reader(['en'], gpu=True)

# Valid state codes
VALID_STATE_CODES = {
    "AP","AR","AS","BR","CH","CG","DN","DD","DL","GA","GJ","HR","HP","JK","JH",
    "KA","KL","LD","MP","MH","MN","ML","MZ","NL","OD","PB","PY","RJ","SK","TN",
    "TS","TR","UP","UK","WB","AN"
}

OCR_CORRECTIONS = {"HH": "MH", "NH": "MH", "HK": "HR", "WK": "WB", "PH": "PB", "MK": "MH"}
PLATE_PATTERN = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$')

# Authorization and tracking
AUTHORIZED_PLATES = set()
TRACKED_PLATES = {}  # track_id -> {plate_number, status, bbox, last_seen, all_predictions}
NEXT_TRACK_ID = 0

# -----------------------------
# CAMERA CONNECTION FUNCTIONS
# -----------------------------
def test_camera_connection(url, timeout=5):
    """Test if a camera URL is accessible"""
    print(f"🔍 Testing camera: {url}")
    try:
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize delay
        
        # Set timeout for network streams
        if url.startswith(('rtsp://', 'http://')):
            try:
                cap.set(cv2.CAP_PROP_TIMEOUT, timeout * 1000)  # Convert to milliseconds
            except:
                pass
        
        # Try to read a frame
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"✅ SUCCESS: {url} - Resolution: {w}x{h}")
            return True, (w, h)
        else:
            print(f"❌ FAILED: {url} - Could not read frame")
            return False, None
    except Exception as e:
        print(f"❌ ERROR: {url} - {str(e)}")
        return False, None

def connect_to_best_camera():
    """Connect to the first working camera from the list"""
    print("\n🔍 Searching for available IP cameras...")
    print(f"📡 RTSP TCP Transport: {'ENABLED' if RTSP_TRANSPORT_TCP else 'DISABLED'}")
    print("="*60)
    
    for i, url in enumerate(IP_CAMERA_URLS[:5]):  # Test first 5 cameras only for speed
        print(f"\n🎯 Testing camera {i+1}/5")
        success, resolution = test_camera_connection(url, timeout=3)  # Shorter timeout
        if success:
            print(f"\n✅ Connected to camera {i+1}: {url}")
            if resolution:
                print(f"📺 Resolution: {resolution[0]}x{resolution[1]}")
            return url, resolution
        
        # Small delay between attempts to avoid overwhelming the network
        time.sleep(0.5)
    
    print(f"\n❌ No IP cameras available, falling back to video file: {VIDEO_PATH}")
    return VIDEO_PATH, None

def setup_video_capture(source):
    """Setup video capture with optimal settings"""
    print(f"\n🎥 Setting up video capture: {source}")
    
    cap = cv2.VideoCapture(source)
    
    # Optimize settings for IP cameras
    if source.startswith(('rtsp://', 'http://')):
        print("🔧 Configuring IP camera settings...")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
        cap.set(cv2.CAP_PROP_FPS, 30)        # Set desired FPS
        
        # For RTSP streams, try to set TCP transport
        if source.startswith('rtsp://'):
            try:
                cap.set(cv2.CAP_PROP_TIMEOUT, 10000)  # 10 second timeout
            except:
                pass
    
    # Verify connection
    if not cap.isOpened():
        raise Exception(f"Failed to open video source: {source}")
    
    # Get properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # For IP cameras, FPS might be 0 or invalid
    if fps <= 0 or fps > 60:
        fps = 25  # Default to 25 FPS for IP cameras
        print(f"⚠️ Invalid FPS detected, using default: {fps}")
    
    print(f"📊 Video properties - FPS: {fps}, Resolution: {width}x{height}")
    return cap, fps, width, height

# -----------------------------
# TRACKING FUNCTIONS
# -----------------------------
def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Intersection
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

def match_detections_to_tracks(detections, frame_count, iou_threshold=0.2):
    """Match new detections to existing tracks using IOU - lower threshold for better matching"""
    global NEXT_TRACK_ID
    
    matched_tracks = {}
    unmatched_detections = []
    
    # Remove stale tracks (not seen for 60 frames - about 2 seconds)
    stale_tracks = [tid for tid, info in TRACKED_PLATES.items() 
                    if frame_count - info['last_seen'] > 60]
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
            # Update existing track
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
            'all_predictions': []  # Store all OCR predictions
        }
        new_tracks[track_id] = det_bbox
    
    return matched_tracks, new_tracks

# -----------------------------
# AUTHORIZATION FUNCTIONS
# -----------------------------
def load_authorized_plates():
    """Load authorized plate numbers from file"""
    global AUTHORIZED_PLATES
    if os.path.exists(AUTHORIZED_PLATES_FILE):
        with open(AUTHORIZED_PLATES_FILE, 'r') as f:
            AUTHORIZED_PLATES = set(line.strip().upper() for line in f if line.strip())
        print(f"✅ Loaded {len(AUTHORIZED_PLATES)} authorized plates from {AUTHORIZED_PLATES_FILE}")
    else:
        sample_plates = ["MH12AB1234", "MH14CD5678", "DL08EF9012"]
        with open(AUTHORIZED_PLATES_FILE, 'w') as f:
            f.write('\n'.join(sample_plates))
        AUTHORIZED_PLATES = set(sample_plates)
        print(f"ℹ️ Created sample {AUTHORIZED_PLATES_FILE} with {len(sample_plates)} plates")

def update_track_authorization(track_id, plate_number):
    """Update track with new prediction - can upgrade from UNAUTHORIZED to AUTHORIZED"""
    track_info = TRACKED_PLATES[track_id]
    
    # Add to predictions history
    if plate_number not in track_info['all_predictions']:
        track_info['all_predictions'].append(plate_number)
    
    # Check if this prediction is authorized
    if plate_number in AUTHORIZED_PLATES:
        # UPGRADE to AUTHORIZED (even if previously UNAUTHORIZED)
        if track_info['status'] != "AUTHORIZED":
            old_status = track_info['status'] or "PENDING"
            track_info['plate_number'] = plate_number
            track_info['status'] = "AUTHORIZED"
            print(f"\n✅ STATUS UPGRADED: {old_status} → AUTHORIZED for {plate_number} (Track ID: {track_id})")
        return "AUTHORIZED"
    else:
        # Only set to UNAUTHORIZED if no status yet
        if track_info['status'] is None:
            track_info['plate_number'] = plate_number
            track_info['status'] = "UNAUTHORIZED"
            print(f"\n⚠️ UNAUTHORIZED: {plate_number} (Track ID: {track_id}) - Will retry OCR")
        # If already AUTHORIZED, keep it (never downgrade)
        return track_info['status']

# -----------------------------
# ROTATION FUNCTIONS
# -----------------------------
def rotate_image(image, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def get_plate_angle_and_correct(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
    
    if lines is None:
        return 0.0, image
    
    angles = []
    for rho, theta in lines[:, 0]:
        angle = (theta - np.pi/2) * 180/np.pi
        if abs(angle) <= 45:
            angles.append(angle)
    
    if not angles:
        return 0.0, image
    
    median_angle = np.median(angles)
    corrected = rotate_image(image, median_angle)
    return median_angle, corrected

# -----------------------------
# PREPROCESSING
# -----------------------------
def preprocess_plate_image(image):
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    denoised = cv2.bilateralFilter(norm, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    _, otsu = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    thresh = otsu if np.sum(otsu == 255) > np.sum(adaptive == 255) else adaptive
    kernel = np.ones((2, 2), np.uint8)
    morph = cv2.morphologyEx(cv2.erode(cv2.dilate(thresh, kernel, 1), kernel, 1),
                             cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    sharp = cv2.filter2D(morph, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    if sharp.shape[0] < 50 or sharp.shape[1] < 150:
        sharp = cv2.resize(sharp, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    return cv2.medianBlur(sharp, 3)

def preprocess_ev_plate(image):
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.bitwise_not(binary)
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)))
    eroded = cv2.erode(clean, cv2.getStructuringElement(cv2.MORPH_RECT, (2,2)), 1)
    inverted = cv2.bitwise_not(eroded)
    dilated = cv2.dilate(inverted, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)), 2)
    final_result = cv2.bitwise_not(dilated)
    if final_result.shape[0] < 50 or final_result.shape[1] < 150:
        final_result = cv2.resize(final_result, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return final_result

def is_ev_plate(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    return (np.sum(mask > 0) / (mask.shape[0] * mask.shape[1])) > 0.2

# -----------------------------
# OCR
# -----------------------------
def extract_text_from_crop(cropped_image, debug_name=None):
    angle, corrected = get_plate_angle_and_correct(cropped_image)
    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_deskewed.jpg"), corrected)
    
    ev_mode = is_ev_plate(corrected)
    preprocessed = preprocess_ev_plate(corrected) if ev_mode else preprocess_plate_image(corrected)
    if preprocessed is None:
        return "", ""
    
    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_preprocessed.jpg"), preprocessed)
    
    try:
        results = reader.readtext(preprocessed, detail=0,
                                  contrast_ths=0.5, adjust_contrast=0.7,
                                  text_threshold=0.4, width_ths=0.7)
        raw_text = " ".join(results).strip()
        cleaned_text = clean_plate_text(raw_text)
        return raw_text, cleaned_text
    except Exception as e:
        print(f"OCR Error: {e}")
        return "", ""

def clean_plate_text(text):
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    return text.replace('O', '0').replace('I', '1').replace('S', '5')

# -----------------------------
# VALIDATION
# -----------------------------
def correct_state_code(code):
    if code in OCR_CORRECTIONS:
        return OCR_CORRECTIONS[code]
    if code not in VALID_STATE_CODES:
        match = get_close_matches(code, VALID_STATE_CODES, n=1, cutoff=0.7)
        if match:
            return match[0]
    return code

def validate_and_correct_plate(plate_text):
    if not plate_text or len(plate_text) < 6:
        return plate_text, False
    if not PLATE_PATTERN.match(plate_text):
        return plate_text, False
    state_code = plate_text[:2]
    corrected_state = correct_state_code(state_code)
    corrected_plate = corrected_state + plate_text[2:]
    return corrected_plate, corrected_state in VALID_STATE_CODES

# -----------------------------
# DISPLAY
# -----------------------------
def draw_tracked_plate(frame, track_id, track_info):
    x1, y1, x2, y2 = track_info['bbox']
    status = track_info['status']
    plate_number = track_info['plate_number']
    
    # Color based on status
    if status == "AUTHORIZED":
        color = (0, 255, 0)  # Green
    elif status == "UNAUTHORIZED":
        color = (0, 0, 255)  # Red
    else:
        color = (255, 255, 0)  # Yellow for pending
    
    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    
    # Display text
    if plate_number and status:
        display_text = f"ID:{track_id} {plate_number} - {status}"
    else:
        display_text = f"ID:{track_id} Processing..."
    
    text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    cv2.rectangle(frame, (x1, y1-30), (x1 + text_size[0] + 10, y1), color, -1)
    cv2.putText(frame, display_text, (x1+5, y1-8), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

# -----------------------------
# MAIN
# -----------------------------
def process_video_anpr():
    load_authorized_plates()
    
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps, width, height = int(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = cv2.VideoWriter_fourcc(*'VP80')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
    
    valid_plates_data = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        
        print(f"Processing frame {frame_count}/{total_frames}", end='\r')
        
        # YOLO detection
        results = model(frame, verbose=False)
        detections = []
        
        for result in results:
            for box in result.boxes:
                confidence = box.conf[0].item()
                if confidence < 0.5:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                x1, y1, x2, y2 = max(0,x1), max(0,y1), min(width,x2), min(height,y2)
                if x2 > x1 and y2 > y1:
                    detections.append([x1, y1, x2, y2])
        
        # Track detections
        matched_tracks, new_tracks = match_detections_to_tracks(detections, frame_count)
        all_active_tracks = {**matched_tracks, **new_tracks}
        
        # Process tracks
        for track_id, bbox in all_active_tracks.items():
            track_info = TRACKED_PLATES[track_id]
            
            # Perform OCR periodically or if not yet authorized
            # Try OCR: initially, and every 10 frames if not authorized, or if no valid reading yet
            should_try_ocr = (
                track_info['ocr_attempts'] == 0 or  # First attempt
                (track_info['status'] != "AUTHORIZED" and track_info['frames_tracked'] % 10 == 0) or  # Retry if not authorized
                (track_info['status'] is None and track_info['ocr_attempts'] < 5)  # Retry if no valid reading
            )
            
            if should_try_ocr:
                track_info['ocr_attempts'] += 1
                x1, y1, x2, y2 = bbox
                cropped = frame[y1:y2, x1:x2]
                
                if cropped.size > 0:
                    debug_name = f"track{track_id}_frame{frame_count}_attempt{track_info['ocr_attempts']}"
                    cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}.jpg"), cropped)
                    
                    raw_text, cleaned_text = extract_text_from_crop(cropped, debug_name=debug_name)
                    
                    if cleaned_text:
                        corrected_text, is_valid = validate_and_correct_plate(cleaned_text)
                        
                        if is_valid:
                            # Update authorization (can upgrade from UNAUTHORIZED to AUTHORIZED)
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
                                'bbox': f"{x1},{y1},{x2},{y2}",
                                'status': current_status,
                                'ocr_attempt': track_info['ocr_attempts'],
                                'all_predictions': ','.join(track_info['all_predictions']),
                                'is_valid': True
                            })
            
            # Draw tracked plate with current status
            draw_tracked_plate(frame, track_id, track_info)
        
        out.write(frame)
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Save results
    if valid_plates_data:
        df = pd.DataFrame(valid_plates_data)
        df.to_csv(CSV_OUTPUT_PATH, index=False)
        
        # Statistics
        unique_tracks = df['track_id'].nunique()
        authorized = df[df['status'] == 'AUTHORIZED']['track_id'].nunique()
        unauthorized = df[df['status'] == 'UNAUTHORIZED']['track_id'].nunique()
        total_ocr_attempts = df.shape[0]
        
        print(f"\n{'='*70}")
        print("TRACKING & AUTHORIZATION SUMMARY")
        print("="*70)
        print(f"Total unique tracks: {unique_tracks}")
        print(f"Total OCR attempts: {total_ocr_attempts}")
        print(f"Tracks authorized: {authorized}")
        print(f"Tracks unauthorized: {unauthorized}")
        print(f"Output: {CSV_OUTPUT_PATH}")
        
        # Show tracks with status upgrades
        upgrades = df[df['ocr_attempt'] > 1]
        if not upgrades.empty:
            print(f"\nTracks with multiple OCR attempts: {upgrades['track_id'].nunique()}")
        
        print("\n📋 UNIQUE PLATES BY STATUS:")
        print("-" * 70)
        
        # Get final status for each track
        final_status = df.groupby('track_id').last()
        
        auth_plates = final_status[final_status['status'] == 'AUTHORIZED']['corrected_text'].unique()
        if len(auth_plates) > 0:
            print("✅ AUTHORIZED:")
            for plate in auth_plates:
                track_ids = final_status[final_status['corrected_text'] == plate].index.tolist()
                predictions = df[df['track_id'].isin(track_ids)]['all_predictions'].iloc[-1]
                print(f"   {plate}")
                if predictions and ',' in predictions:
                    print(f"      └─ All predictions: {predictions}")
        
        unauth_plates = final_status[final_status['status'] == 'UNAUTHORIZED']['corrected_text'].unique()
        if len(unauth_plates) > 0:
            print("\n❌ UNAUTHORIZED:")
            for plate in unauth_plates:
                track_ids = final_status[final_status['corrected_text'] == plate].index.tolist()
                predictions = df[df['track_id'].isin(track_ids)]['all_predictions'].iloc[-1]
                print(f"   {plate}")
                if predictions and ',' in predictions:
                    print(f"      └─ All predictions: {predictions}")
    else:
        print("\n❌ No valid license plates detected")

# -----------------------------
# LIVE FEED GUI CLASS
# -----------------------------
class ANPRLiveFeedGUI:
    def __init__(self):
        """Initialize the ANPR Live Feed GUI"""
        self.root = tk.Tk()
        self.root.title("🚗 ANPR Live Feed System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2b2b2b')
        
        # Variables
        self.cap = None
        self.running = False
        self.model = None
        self.video_source = None
        self.frame_count = 0
        self.start_time = None
        
        # Statistics
        self.stats = {
            'total_detections': 0,
            'authorized_plates': 0,
            'unauthorized_plates': 0,
            'processing_fps': 0
        }
        
        self.setup_ui()
        self.load_model()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_frame = tk.Frame(self.root, bg='#2b2b2b')
        title_frame.pack(fill=tk.X, padx=10, pady=5)
        
        title_label = tk.Label(title_frame, text="🚗 ANPR Live Feed System", 
                              font=('Arial', 20, 'bold'), fg='white', bg='#2b2b2b')
        title_label.pack(side=tk.LEFT)
        
        # Status label
        self.status_label = tk.Label(title_frame, text="⚡ Initializing...", 
                                   font=('Arial', 12), fg='yellow', bg='#2b2b2b')
        self.status_label.pack(side=tk.RIGHT)
        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#2b2b2b')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Video frame (left side)
        video_frame = tk.Frame(main_frame, bg='#3b3b3b', relief=tk.RAISED, bd=2)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        video_title = tk.Label(video_frame, text="📹 Live Video Feed", 
                              font=('Arial', 14, 'bold'), fg='white', bg='#3b3b3b')
        video_title.pack(pady=5)
        
        # Video display
        self.video_label = tk.Label(video_frame, bg='black', text="🎥 Camera feed will appear here", 
                                   fg='white', font=('Arial', 16))
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Control panel (right side)
        control_frame = tk.Frame(main_frame, bg='#3b3b3b', relief=tk.RAISED, bd=2, width=300)
        control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        control_frame.pack_propagate(False)
        
        # Control title
        control_title = tk.Label(control_frame, text="🎛️ Control Panel", 
                                font=('Arial', 14, 'bold'), fg='white', bg='#3b3b3b')
        control_title.pack(pady=5)
        
        # Control buttons
        button_frame = tk.Frame(control_frame, bg='#3b3b3b')
        button_frame.pack(pady=10)
        
        self.start_button = tk.Button(button_frame, text="▶️ Start Live Feed", 
                                     command=self.start_live_feed, bg='#4CAF50', fg='white',
                                     font=('Arial', 12, 'bold'), width=15)
        self.start_button.pack(pady=5)
        
        self.stop_button = tk.Button(button_frame, text="⏹️ Stop Feed", 
                                    command=self.stop_live_feed, bg='#f44336', fg='white',
                                    font=('Arial', 12, 'bold'), width=15, state=tk.DISABLED)
        self.stop_button.pack(pady=5)
        
        self.reconnect_button = tk.Button(button_frame, text="🔄 Reconnect Camera", 
                                         command=self.reconnect_camera, bg='#ff9800', fg='white',
                                         font=('Arial', 12, 'bold'), width=15)
        self.reconnect_button.pack(pady=5)
        
        # Statistics panel
        stats_frame = tk.LabelFrame(control_frame, text="📊 Statistics", 
                                   font=('Arial', 12, 'bold'), fg='white', bg='#3b3b3b')
        stats_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.stats_labels = {}
        stats_items = [
            ('frames', 'Frames Processed'),
            ('fps', 'Processing FPS'),
            ('detections', 'Total Detections'),
            ('authorized', '✅ Authorized'),
            ('unauthorized', '❌ Unauthorized')
        ]
        
        for key, label in stats_items:
            frame = tk.Frame(stats_frame, bg='#3b3b3b')
            frame.pack(fill=tk.X, padx=5, pady=2)
            
            tk.Label(frame, text=f"{label}:", font=('Arial', 10), 
                    fg='white', bg='#3b3b3b').pack(side=tk.LEFT)
            
            self.stats_labels[key] = tk.Label(frame, text="0", font=('Arial', 10, 'bold'), 
                                            fg='cyan', bg='#3b3b3b')
            self.stats_labels[key].pack(side=tk.RIGHT)
        
        # Recent detections panel
        detections_frame = tk.LabelFrame(control_frame, text="🎯 Recent Detections", 
                                        font=('Arial', 12, 'bold'), fg='white', bg='#3b3b3b')
        detections_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Scrollable text for detections
        self.detections_text = tk.Text(detections_frame, height=8, font=('Courier', 9),
                                      bg='black', fg='white', wrap=tk.WORD)
        scrollbar = tk.Scrollbar(detections_frame, orient=tk.VERTICAL, command=self.detections_text.yview)
        self.detections_text.configure(yscrollcommand=scrollbar.set)
        
        self.detections_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Bottom status bar
        bottom_frame = tk.Frame(self.root, bg='#2b2b2b', height=30)
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        self.bottom_status = tk.Label(bottom_frame, text="📡 Ready to connect", 
                                     font=('Arial', 10), fg='white', bg='#2b2b2b')
        self.bottom_status.pack(side=tk.LEFT, padx=10)
        
        self.camera_info = tk.Label(bottom_frame, text="📹 No camera connected", 
                                   font=('Arial', 10), fg='gray', bg='#2b2b2b')
        self.camera_info.pack(side=tk.RIGHT, padx=10)
    
    def load_model(self):
        """Load the YOLO model"""
        try:
            self.status_label.config(text="🤖 Loading YOLO model...", fg='yellow')
            self.root.update()
            
            self.model = YOLO(MODEL_PATH)
            load_authorized_plates()
            
            self.status_label.config(text="✅ Model loaded successfully", fg='green')
            self.add_detection_log("✅ YOLO model loaded successfully")
            self.add_detection_log(f"📋 Loaded {len(AUTHORIZED_PLATES)} authorized plates")
            
        except Exception as e:
            self.status_label.config(text="❌ Model loading failed", fg='red')
            self.add_detection_log(f"❌ Model loading error: {str(e)}")
    
    def start_live_feed(self):
        """Start the live video feed"""
        if self.running:
            return
        
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        
        # Start video processing in a separate thread
        self.processing_thread = threading.Thread(target=self.video_processing_loop, daemon=True)
        self.processing_thread.start()
        
        self.add_detection_log("🚀 Starting live feed...")
    
    def stop_live_feed(self):
        """Stop the live video feed"""
        self.running = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        
        self.status_label.config(text="⏹️ Feed stopped", fg='orange')
        self.video_label.config(image='', text="🎥 Feed stopped - Click Start to resume")
        self.add_detection_log("⏹️ Live feed stopped")
    
    def reconnect_camera(self):
        """Reconnect to camera"""
        if self.running:
            self.stop_live_feed()
            time.sleep(1)
        
        self.add_detection_log("🔄 Reconnecting to camera...")
        self.start_live_feed()
    
    def video_processing_loop(self):
        """Main video processing loop"""
        try:
            # Connect to camera
            if USE_IP_CAMERA:
                self.add_detection_log("🌐 Connecting to IP camera...")
                self.video_source, resolution = connect_to_best_camera()
            else:
                self.add_detection_log("📁 Using video file...")
                self.video_source = VIDEO_PATH
                resolution = None
            
            # Setup video capture
            self.cap, fps, width, height = setup_video_capture(self.video_source)
            
            self.running = True
            self.frame_count = 0
            self.start_time = time.time()
            
            # Update UI
            self.status_label.config(text="🔴 LIVE", fg='red')
            source_type = "IP Camera" if self.video_source.startswith(('rtsp://', 'http://')) else "Video File"
            self.camera_info.config(text=f"📹 {source_type} | {width}x{height} | {fps:.1f} FPS")
            
            self.add_detection_log(f"✅ Connected: {width}x{height} @ {fps:.1f} FPS")
            
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    if self.video_source.startswith(('rtsp://', 'http://')):
                        self.add_detection_log("⚠️ Stream disconnected, attempting reconnection...")
                        try:
                            self.cap.release()
                            self.cap, fps, width, height = setup_video_capture(self.video_source)
                            continue
                        except:
                            self.add_detection_log("❌ Reconnection failed")
                            break
                    else:
                        self.add_detection_log("📹 End of video file reached")
                        break
                
                self.frame_count += 1
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Update display
                self.update_video_display(processed_frame)
                
                # Update statistics
                self.update_statistics()
                
                # Small delay to prevent overwhelming the GUI
                time.sleep(0.033)  # ~30 FPS limit for GUI updates
                
        except Exception as e:
            self.add_detection_log(f"❌ Processing error: {str(e)}")
            self.status_label.config(text="❌ Processing error", fg='red')
        
        finally:
            if self.cap:
                self.cap.release()
                self.cap = None
            self.running = False
            self.start_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
    
    def process_frame(self, frame):
        """Process a single frame for ANPR"""
        try:
            # YOLO detection
            results = self.model(frame, verbose=False)
            detections = []
            
            height, width = frame.shape[:2]
            
            for result in results:
                for box in result.boxes:
                    confidence = box.conf[0].item()
                    if confidence < 0.5:
                        continue
                    
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                    x1, y1, x2, y2 = max(0,x1), max(0,y1), min(width,x2), min(height,y2)
                    
                    if x2 > x1 and y2 > y1:
                        detections.append([x1, y1, x2, y2, confidence])
            
            # Draw detections on frame
            for detection in detections:
                x1, y1, x2, y2, conf = detection
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw confidence
                label = f"License Plate: {conf:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x1, y1-30), (x1 + label_size[0], y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Add frame info
            info_text = f"Frame: {self.frame_count} | Detections: {len(detections)}"
            cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, timestamp, (10, height-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Update detection count
            self.stats['total_detections'] += len(detections)
            
            # Log detections
            if len(detections) > 0:
                self.add_detection_log(f"🎯 Frame {self.frame_count}: {len(detections)} detection(s)")
            
            return frame
            
        except Exception as e:
            self.add_detection_log(f"❌ Frame processing error: {str(e)}")
            return frame
    
    def update_video_display(self, frame):
        """Update the video display in the GUI"""
        try:
            # Resize frame to fit display
            display_height = 480
            height, width = frame.shape[:2]
            aspect_ratio = width / height
            display_width = int(display_height * aspect_ratio)
            
            frame_resized = cv2.resize(frame, (display_width, display_height))
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image and then to PhotoImage
            pil_image = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update label
            self.video_label.config(image=photo, text='')
            self.video_label.image = photo  # Keep a reference
            
        except Exception as e:
            print(f"Display update error: {e}")
    
    def update_statistics(self):
        """Update the statistics display"""
        if self.start_time:
            elapsed_time = time.time() - self.start_time
            processing_fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
            
            self.stats_labels['frames'].config(text=str(self.frame_count))
            self.stats_labels['fps'].config(text=f"{processing_fps:.1f}")
            self.stats_labels['detections'].config(text=str(self.stats['total_detections']))
            self.stats_labels['authorized'].config(text=str(self.stats['authorized_plates']))
            self.stats_labels['unauthorized'].config(text=str(self.stats['unauthorized_plates']))
    
    def add_detection_log(self, message):
        """Add a message to the detection log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        
        self.detections_text.insert(tk.END, log_message)
        self.detections_text.see(tk.END)  # Auto-scroll to bottom
        
        # Keep only last 50 lines
        lines = self.detections_text.get("1.0", tk.END).split('\n')
        if len(lines) > 50:
            self.detections_text.delete("1.0", f"{len(lines)-50}.0")
        
        self.root.update_idletasks()
    
    def run(self):
        """Start the GUI application"""
        self.add_detection_log("🚗 ANPR Live Feed System Started")
        self.add_detection_log("📡 Ready to connect to camera")
        
        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Start the GUI main loop
        self.root.mainloop()
    
    def on_closing(self):
        """Handle window closing"""
        if self.running:
            self.stop_live_feed()
        
        self.add_detection_log("👋 Shutting down ANPR system...")
        time.sleep(0.5)
        self.root.destroy()

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    print("🚗 Starting ANPR Live Feed System with GUI...")
    print("="*60)
    print(f"📺 IP Camera Mode: {'ENABLED' if USE_IP_CAMERA else 'DISABLED'}")
    print(f"📡 RTSP TCP Transport: {'ENABLED' if RTSP_TRANSPORT_TCP else 'DISABLED'}")
    print(f"🎯 Camera URLs configured: {len(IP_CAMERA_URLS)}")
    print(f"🤖 Model: {MODEL_PATH}")
    print("="*60)
    
    try:
        # Create and run the GUI
        app = ANPRLiveFeedGUI()
        app.run()
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Application error: {e}")
    
    print("\n✅ ANPR System shutdown complete!")
    print("="*60)
