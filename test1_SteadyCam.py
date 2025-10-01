import cv2
import os
import re
import numpy as np
import pandas as pd
from difflib import get_close_matches
from ultralytics import YOLO
from collections import defaultdict
import easyocr

# -----------------------------
# CAMERA STABILITY DETECTION CLASS
# -----------------------------
class CameraStabilityDetector:
    def __init__(self, stability_threshold=0.01, feature_count=100):
        self.previous_frame = None
        self.previous_keypoints = None
        self.stability_threshold = stability_threshold
        self.feature_count = feature_count
        self.orb = cv2.ORB_create(nfeatures=feature_count)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def is_camera_steady(self, current_frame):
        """
        Check if the camera is steady by analyzing feature point movement
        between consecutive frames
        
        Args:
            current_frame: Current OpenCV frame
            
        Returns:
            bool: True if camera is steady, False if camera is moving/shaking
        """
        try:
            # Convert to grayscale for feature detection
            gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            
            # Detect ORB features
            keypoints_current, descriptors_current = self.orb.detectAndCompute(gray_current, None)
            
            # If this is the first frame, store it and assume camera is steady
            if self.previous_frame is None or self.previous_keypoints is None:
                self.previous_frame = gray_current
                self.previous_keypoints = keypoints_current
                self.previous_descriptors = descriptors_current
                return True
            
            # Need sufficient features in both frames
            if len(keypoints_current) < 10 or len(self.previous_keypoints) < 10:
                self.previous_frame = gray_current
                self.previous_keypoints = keypoints_current
                self.previous_descriptors = descriptors_current
                return True  # Assume steady if not enough features
            
            # Match features between frames
            if descriptors_current is not None and self.previous_descriptors is not None:
                matches = self.matcher.match(self.previous_descriptors, descriptors_current)
                matches = sorted(matches, key=lambda x: x.distance)
                
                # Use top matches for camera movement estimation
                good_matches = matches[:min(50, len(matches))]
                
                if len(good_matches) < 10:
                    self.previous_frame = gray_current
                    self.previous_keypoints = keypoints_current
                    self.previous_descriptors = descriptors_current
                    return True  # Assume steady if not enough good matches
                
                # Calculate average displacement of matched features
                total_displacement = 0
                for match in good_matches:
                    prev_pt = self.previous_keypoints[match.queryIdx].pt
                    curr_pt = keypoints_current[match.trainIdx].pt
                    displacement = ((curr_pt[0] - prev_pt[0])**2 + (curr_pt[1] - prev_pt[1])**2)**0.5
                    total_displacement += displacement
                
                avg_displacement = total_displacement / len(good_matches)
                
                # Normalize by image size for scale invariance
                frame_diagonal = (gray_current.shape[0]**2 + gray_current.shape[1]**2)**0.5
                normalized_displacement = avg_displacement / frame_diagonal
                
                # Update previous frame data
                self.previous_frame = gray_current
                self.previous_keypoints = keypoints_current
                self.previous_descriptors = descriptors_current
                
                # Camera is steady if displacement is below threshold
                is_steady = normalized_displacement < self.stability_threshold
                
                return is_steady
            else:
                # If descriptors are None, assume steady
                self.previous_frame = gray_current
                self.previous_keypoints = keypoints_current
                self.previous_descriptors = descriptors_current
                return True
                
        except Exception as e:
            print(f"Error in camera stability detection: {e}")
            return True  # Assume steady on error to be safe

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "bikes.mp4"
MODEL_PATH = "/home/sr0012/NishaPCTransfer/Nisha/Projects/NoPlateOCR/OCRCode/best_LicensePlate_yolo.pt"
OUTPUT_VIDEO_PATH = "output_anpr_video_bikes5.webm"
CSV_OUTPUT_PATH = "valid_plates_bikes5.csv"
DEBUG_DIR = "debug_crops_bikes5"
AUTHORIZED_PLATES_FILE = "authorized_plates.txt"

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
# Pre-create kernels for better performance
_KERNEL_2x2 = np.ones((2, 2), np.uint8)
_KERNEL_3x3 = np.ones((3, 3), np.uint8)
_KERNEL_RECT_3x3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
_KERNEL_RECT_2x2 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
_SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

def preprocess_plate_image(image):
    """Optimized preprocessing for license plate images"""
    if image is None or image.size == 0:
        return None
    
    # Convert to grayscale if needed
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    
    # Normalize and denoise in one step
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    denoised = cv2.bilateralFilter(norm, 11, 17, 17)
    
    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    
    # Thresholding - use cached result for better performance
    _, otsu = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    # Choose better threshold based on white pixel count
    thresh = otsu if np.sum(otsu == 255) > np.sum(adaptive == 255) else adaptive
    
    # Morphological operations with pre-created kernels
    dilated = cv2.dilate(thresh, _KERNEL_2x2, iterations=1)
    eroded = cv2.erode(dilated, _KERNEL_2x2, iterations=1)
    morph = cv2.morphologyEx(eroded, cv2.MORPH_CLOSE, _KERNEL_3x3)
    
    # Sharpening with pre-created kernel
    sharp = cv2.filter2D(morph, -1, _SHARPEN_KERNEL)
    
    # Resize if too small
    if sharp.shape[0] < 50 or sharp.shape[1] < 150:
        sharp = cv2.resize(sharp, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    
    return cv2.medianBlur(sharp, 3)

def preprocess_ev_plate(image):
    """Optimized preprocessing for electric vehicle plates"""
    if image is None or image.size == 0:
        return None
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.bitwise_not(binary)
    
    # Use pre-created kernels for better performance
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _KERNEL_RECT_3x3)
    eroded = cv2.erode(clean, _KERNEL_RECT_2x2, iterations=1)
    inverted = cv2.bitwise_not(eroded)
    dilated = cv2.dilate(inverted, _KERNEL_RECT_3x3, iterations=2)
    final_result = cv2.bitwise_not(dilated)
    
    # Resize if too small
    if final_result.shape[0] < 50 or final_result.shape[1] < 150:
        final_result = cv2.resize(final_result, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    
    return final_result

def is_ev_plate(image):
    """Optimized EV plate detection based on green color"""
    # Convert to HSV and create mask in one operation
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define green color range for EV plates
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Calculate green pixel ratio more efficiently
    green_ratio = np.count_nonzero(mask) / (mask.shape[0] * mask.shape[1])
    return green_ratio > 0.2

# -----------------------------
# OCR
# -----------------------------
def extract_text_from_crop(cropped_image, debug_name=None):
    """Extract text from cropped image using optimized OCR"""
    # Get angle correction
    angle, corrected = get_plate_angle_and_correct(cropped_image)
    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_deskewed.jpg"), corrected)
    
    # Determine plate type and preprocess
    ev_mode = is_ev_plate(corrected)
    preprocessed = preprocess_ev_plate(corrected) if ev_mode else preprocess_plate_image(corrected)
    if preprocessed is None:
        return "", ""
    
    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_preprocessed.jpg"), preprocessed)
    
    try:
        # Use simple OCR reader
        results = reader.readtext(preprocessed, detail=0,
                                  contrast_ths=0.5, adjust_contrast=0.7,
                                  text_threshold=0.4, width_ths=0.7,
                                  paragraph=False)
        
        raw_text = " ".join(results).strip()
        cleaned_text = clean_plate_text(raw_text)
        return raw_text, cleaned_text
    except Exception as e:
        print(f"OCR Error: {e}")
        return "", ""

# Pre-compile regex for text cleaning
_TEXT_CLEAN_REGEX = re.compile(r'[^A-Z0-9]')
# Create translation table for character corrections
_CHAR_CORRECTIONS = str.maketrans('OIS', '015')

def clean_plate_text(text):
    """Optimized text cleaning with pre-compiled regex and translation table"""
    # Remove non-alphanumeric characters and convert to uppercase
    text = _TEXT_CLEAN_REGEX.sub('', text.upper())
    # Apply character corrections using translation table
    return text.translate(_CHAR_CORRECTIONS)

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
    """Main ANPR processing function with improved error handling"""
    try:
        load_authorized_plates()
        
        # Validate input files
        if not os.path.exists(VIDEO_PATH):
            raise FileNotFoundError(f"Video file not found: {VIDEO_PATH}")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        
        model = YOLO(MODEL_PATH)
        cap = cv2.VideoCapture(VIDEO_PATH)
        
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {VIDEO_PATH}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Invalid video properties detected")
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'VP80')
        out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
        
        if not out.isOpened():
            raise RuntimeError(f"Failed to create output video: {OUTPUT_VIDEO_PATH}")
        
        valid_plates_data = []
        frame_count = 0
        
        # Initialize camera stability detector
        stability_detector = CameraStabilityDetector(stability_threshold=0.01, feature_count=100)
        
        print(f"Processing video: {total_frames} frames at {fps} FPS")
        print("Camera stability detection enabled - YOLO and OCR will only run when camera is steady")
        print("🖥️  Display window will show YOLO detections and OCR results")
        print("⌨️  Press 'q' in the display window to stop processing early")
        print("-" * 70)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            
            # Progress indicator
            if frame_count % 30 == 0:  # Update every 30 frames
                print(f"Processing frame {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%)", end='\r')
            
            # Check if camera is steady
            camera_is_steady = stability_detector.is_camera_steady(frame)
            
            # Only perform YOLO detection and OCR if camera is steady
            if camera_is_steady:
                # YOLO detection with optimized confidence threshold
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
                
                # Collect all detected text for this frame
                frame_detected_texts = []
                
                # Process tracks
                for track_id, bbox in all_active_tracks.items():
                    track_info = TRACKED_PLATES[track_id]
                    
                    # Perform OCR with optimized retry logic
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
                                    # Add to frame detected texts
                                    frame_detected_texts.append(corrected_text)
                                    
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
                
                # Draw tracked plates with current status
                for track_id, bbox in all_active_tracks.items():
                    track_info = TRACKED_PLATES[track_id]
                    draw_tracked_plate(frame, track_id, track_info)
                
                # Add camera status overlay on frame with detected text
                if frame_detected_texts:
                    detected_text_str = ", ".join(frame_detected_texts)
                    cv2.putText(frame, f"Camera Steady - Plates: {detected_text_str}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Camera Steady - License Plates Detected", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                # Camera is not steady - skip YOLO and OCR processing
                cv2.putText(frame, "Camera Unsteady - Processing Skipped", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Add frame counter overlay
            cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                       (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Display the frame with YOLO detections and OCR results
            cv2.imshow('ANPR - YOLO Detection & OCR Results', frame)
            
            # Check for 'q' key press to exit early
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"\n⚠️ Processing stopped by user at frame {frame_count}")
                break
            
            # Write frame to output
            out.write(frame)
    
    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        raise
    finally:
        # Ensure resources are cleaned up
        if 'cap' in locals():
            cap.release()
        if 'out' in locals():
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

if __name__ == "__main__":
    print("🚗 Starting ANPR System with Tracking & Authorization...")
    print("="*60)
    try:
        process_video_anpr()
        print("\n✅ Processing finished successfully!")
    except KeyboardInterrupt:
        print("\n⚠️ Processing interrupted by user")
    except Exception as e:
        print(f"\n❌ Processing failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("="*60)