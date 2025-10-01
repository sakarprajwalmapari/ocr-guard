import cv2
import os
import re
import numpy as np
import pandas as pd
from difflib import get_close_matches
from ultralytics import YOLO
from collections import defaultdict
# Import easyocr only when needed to save memory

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

# OCR setup - lazy initialization
reader = None

def get_ocr_reader():
    """Lazy initialization of OCR reader to save memory"""
    global reader
    if reader is None:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=True)
    return reader

# Valid state coif __name__ == "__mainif __name__ == "__main__":
    import sys
    
    # Check if motion test is requested
    if len(sys.argv) > 1 and sys.argv[1] == "--test-motion":
        test_camera_motion_detection()
    else:
        print("🚗 Starting ANPR System with Tracking & Authorization...")
        print("="*60)
        try:
            process_video_anpr()
            print("\\n✅ Processing finished successfully!")
        except KeyboardInterrupt:
            print("\\n⚠️ Processing interrupted by user")
        except Exception as e:
            print(f"\\n❌ Processing failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("="*60)
            print("\\n💡 Tip: Run with '--test-motion' to test camera motion detection only")t sys
    
    # Check if motion test is requested
    if len(sys.argv) > 1 and sys.argv[1] == "--test-motion":
        test_camera_motion_detection()
    else:
        print("🚗 Starting ANPR System with Tracking & Authorization...")
        print("="*60)
        try:
            process_video_anpr()
            print("\\n✅ Processing finished successfully!")
        except KeyboardInterrupt:
            print("\\n⚠️ Processing interrupted by user")
        except Exception as e:
            print(f"\\n❌ Processing failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("="*60)
            print("\\n💡 Tip: Run with '--test-motion' to test camera motion detection only")

# Valid state codes
VALID_STATE_CODES = {
    "AP","AR","AS","BR","CH","CG","DN","DD","DL","GA","GJ","HR","HP","JK","JH",
    "KA","KL","LD","MP","MH","MN","ML","MZ","NL","OD","PB","PY","RJ","SK","TN",
    "TS","TR","UP","UK","WB","AN"
}

OCR_CORRECTIONS = {"HH": "MH", "NH": "MH", "HK": "HR", "WK": "WB", "PH": "PB", "MK": "MH"}
PLATE_PATTERN = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$')

# Tracking constants
TRACK_STALE_FRAMES = 60  # frames before removing stale tracks
OCR_RETRY_INTERVAL = 10  # frames between OCR retries
MAX_OCR_ATTEMPTS = 5  # maximum OCR attempts per track
MIN_DETECTION_CONFIDENCE = 0.5  # minimum YOLO confidence
IOU_THRESHOLD = 0.2  # IoU threshold for track matching

# Camera motion detection constants
MOTION_THRESHOLD = 2.0  # minimum pixel movement to consider as motion
FEATURE_THRESHOLD = 0.01  # quality threshold for corner detection
MAX_FEATURES = 500  # maximum number of features to track
MOTION_DETECTION_ENABLED = True  # enable/disable motion detection

# Authorization and tracking
AUTHORIZED_PLATES = set()
TRACKED_PLATES = {}  # track_id -> {plate_number, status, bbox, last_seen, all_predictions}
NEXT_TRACK_ID = 0

# -----------------------------
# TRACKING FUNCTIONS
# -----------------------------
def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes - optimized version"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Calculate intersection using numpy for better performance
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    # Early return if no intersection
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0.0

def match_detections_to_tracks(detections, frame_count, iou_threshold=IOU_THRESHOLD):
    """Match new detections to existing tracks using IOU - lower threshold for better matching"""
    global NEXT_TRACK_ID
    
    matched_tracks = {}
    unmatched_detections = []
    
    # Remove stale tracks less frequently for better performance
    if frame_count % 30 == 0:  # Check every 30 frames instead of every frame
        stale_tracks = [tid for tid, info in TRACKED_PLATES.items() 
                        if frame_count - info['last_seen'] > TRACK_STALE_FRAMES]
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
# CAMERA MOTION DETECTION
# -----------------------------
class CameraMotionDetector:
    """Detects camera movement between frames using optical flow and feature matching"""
    
    def __init__(self, motion_threshold=2.0, feature_threshold=0.01, max_features=500):
        """
        Initialize camera motion detector
        
        Args:
            motion_threshold: Minimum pixel movement to consider as motion
            feature_threshold: Quality threshold for corner detection (0.01-0.1)
            max_features: Maximum number of features to track
        """
        self.motion_threshold = motion_threshold
        self.feature_threshold = feature_threshold
        self.max_features = max_features
        self.prev_gray = None
        self.motion_history = []
        self.history_size = 10  # Number of frames to keep in history
        
        # Lucas-Kanade optical flow parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Feature detection parameters
        self.feature_params = dict(
            maxCorners=max_features,
            qualityLevel=feature_threshold,
            minDistance=10,
            blockSize=7
        )
    
    def detect_motion(self, frame):
        """
        Detect camera motion in the current frame
        
        Args:
            frame: Current video frame (BGR format)
            
        Returns:
            dict: Motion information containing:
                - is_moving: Boolean indicating if camera is moving
                - motion_magnitude: Average pixel displacement
                - motion_direction: Average motion vector (x, y)
                - confidence: Motion detection confidence (0-1)
                - feature_count: Number of tracked features
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Initialize result structure
        motion_info = {
            'is_moving': False,
            'motion_magnitude': 0.0,
            'motion_direction': (0.0, 0.0),
            'confidence': 0.0,
            'feature_count': 0,
            'method': 'optical_flow'
        }
        
        # First frame - just store it
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            return motion_info
        
        # Detect good features to track
        corners = cv2.goodFeaturesToTrack(self.prev_gray, **self.feature_params)
        
        if corners is None or len(corners) < 10:
            # Not enough features - fallback to frame difference
            motion_info = self._detect_motion_frame_diff(gray)
            self.prev_gray = gray.copy()
            return motion_info
        
        # Calculate optical flow
        new_corners, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, corners, None, **self.lk_params
        )
        
        # Filter good points
        if new_corners is not None and status is not None:
            good_old = corners[status == 1]
            good_new = new_corners[status == 1]
            
            if len(good_old) > 5:  # Need minimum points for reliable detection
                # Calculate motion vectors
                motion_vectors = good_new - good_old
                
                # Calculate motion statistics
                motion_magnitudes = np.sqrt(motion_vectors[:, 0]**2 + motion_vectors[:, 1]**2)
                avg_magnitude = np.mean(motion_magnitudes)
                avg_direction = np.mean(motion_vectors, axis=0)
                
                # Calculate confidence based on consistency of motion
                std_magnitude = np.std(motion_magnitudes)
                confidence = max(0, 1 - (std_magnitude / (avg_magnitude + 1e-6)))
                confidence = min(confidence, 1.0)
                
                # Determine if camera is moving
                is_moving = avg_magnitude > self.motion_threshold and confidence > 0.3
                
                motion_info.update({
                    'is_moving': is_moving,
                    'motion_magnitude': float(avg_magnitude),
                    'motion_direction': (float(avg_direction[0]), float(avg_direction[1])),
                    'confidence': float(confidence),
                    'feature_count': len(good_old)
                })
        
        # Update motion history
        self.motion_history.append(motion_info['motion_magnitude'])
        if len(self.motion_history) > self.history_size:
            self.motion_history.pop(0)
        
        # Store current frame for next iteration
        self.prev_gray = gray.copy()
        
        return motion_info
    
    def _detect_motion_frame_diff(self, gray):
        """Fallback motion detection using frame difference"""
        if self.prev_gray is None:
            return {
                'is_moving': False,
                'motion_magnitude': 0.0,
                'motion_direction': (0.0, 0.0),
                'confidence': 0.0,
                'feature_count': 0,
                'method': 'frame_difference'
            }
        
        # Calculate frame difference
        diff = cv2.absdiff(self.prev_gray, gray)
        
        # Apply threshold
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        
        # Calculate motion percentage
        motion_pixels = np.sum(thresh > 0)
        total_pixels = thresh.shape[0] * thresh.shape[1]
        motion_percentage = motion_pixels / total_pixels
        
        # Simple motion detection based on percentage of changed pixels
        is_moving = motion_percentage > 0.05  # 5% of pixels changed
        confidence = min(motion_percentage * 10, 1.0)  # Scale to 0-1
        
        return {
            'is_moving': is_moving,
            'motion_magnitude': float(motion_percentage * 100),
            'motion_direction': (0.0, 0.0),
            'confidence': float(confidence),
            'feature_count': 0,
            'method': 'frame_difference'
        }
    
    def get_motion_trend(self):
        """
        Analyze motion trend over recent frames
        
        Returns:
            str: 'steady', 'increasing', 'decreasing', or 'variable'
        """
        if len(self.motion_history) < 5:
            return 'insufficient_data'
        
        # Calculate trend using linear regression
        x = np.arange(len(self.motion_history))
        y = np.array(self.motion_history)
        
        # Simple slope calculation
        slope = np.polyfit(x, y, 1)[0]
        
        if abs(slope) < 0.1:
            return 'steady'
        elif slope > 0.1:
            return 'increasing'
        elif slope < -0.1:
            return 'decreasing'
        else:
            return 'variable'
    
    def reset(self):
        """Reset the motion detector state"""
        self.prev_gray = None
        self.motion_history = []

def is_camera_moving(frame, detector=None):
    """
    Simple wrapper function to check if camera is moving
    
    Args:
        frame: Current video frame
        detector: Optional CameraMotionDetector instance (will create if None)
        
    Returns:
        bool: True if camera is moving, False if steady
    """
    if detector is None:
        # Create a global detector instance
        if not hasattr(is_camera_moving, 'detector'):
            is_camera_moving.detector = CameraMotionDetector()
        detector = is_camera_moving.detector
    
    motion_info = detector.detect_motion(frame)
    return motion_info['is_moving']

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
        # Use lazy-loaded OCR reader with optimized parameters
        ocr_reader = get_ocr_reader()
        results = ocr_reader.readtext(preprocessed, detail=0,
                                      contrast_ths=0.5, adjust_contrast=0.7,
                                      text_threshold=0.4, width_ths=0.7,
                                      paragraph=False)  # Disable paragraph mode for better performance
        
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
        
        # Initialize camera motion detector if enabled
        motion_detector = None
        if MOTION_DETECTION_ENABLED:
            motion_detector = CameraMotionDetector(
                motion_threshold=MOTION_THRESHOLD,
                feature_threshold=FEATURE_THRESHOLD,
                max_features=MAX_FEATURES
            )
            print("Camera motion detection enabled")
        
        print(f"Processing video: {total_frames} frames at {fps} FPS")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            
            # Camera motion detection
            motion_info = None
            if MOTION_DETECTION_ENABLED and motion_detector is not None:
                motion_info = motion_detector.detect_motion(frame)
                
                # Display motion information periodically
                if frame_count % 30 == 0:
                    motion_status = "MOVING" if motion_info['is_moving'] else "STEADY"
                    print(f"\nFrame {frame_count}: Camera {motion_status} | "
                          f"Motion: {motion_info['motion_magnitude']:.1f}px | "
                          f"Confidence: {motion_info['confidence']:.2f} | "
                          f"Features: {motion_info['feature_count']} | "
                          f"Method: {motion_info['method']}")
                    
                    # Show motion trend
                    trend = motion_detector.get_motion_trend()
                    if trend != 'insufficient_data':
                        print(f"Motion trend: {trend}")
            
            # Progress indicator
            if frame_count % 30 == 0:  # Update every 30 frames
                print(f"Processing frame {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%)", end='\r')
        
        # YOLO detection with optimized confidence threshold
        results = model(frame, verbose=False)
        detections = []
        
        for result in results:
            for box in result.boxes:
                confidence = box.conf[0].item()
                if confidence < MIN_DETECTION_CONFIDENCE:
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
            
            # Perform OCR with optimized retry logic
            should_try_ocr = (
                track_info['ocr_attempts'] == 0 or  # First attempt
                (track_info['status'] != "AUTHORIZED" and track_info['frames_tracked'] % OCR_RETRY_INTERVAL == 0) or  # Retry if not authorized
                (track_info['status'] is None and track_info['ocr_attempts'] < MAX_OCR_ATTEMPTS)  # Retry if no valid reading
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
                            
                            # Save to database with motion information
                            plate_record = {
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
                            }
                            
                            # Add motion information if available
                            if motion_info is not None:
                                plate_record.update({
                                    'camera_moving': motion_info['is_moving'],
                                    'motion_magnitude': motion_info['motion_magnitude'],
                                    'motion_confidence': motion_info['confidence'],
                                    'motion_direction_x': motion_info['motion_direction'][0],
                                    'motion_direction_y': motion_info['motion_direction'][1],
                                    'detection_method': motion_info['method']
                                })
                            
                            valid_plates_data.append(plate_record)
            
            # Draw tracked plate with current status
            draw_tracked_plate(frame, track_id, track_info)
        
        # Add camera motion indicator to the frame
        if MOTION_DETECTION_ENABLED and motion_info is not None:
            motion_status = "MOVING" if motion_info['is_moving'] else "STEADY"
            motion_color = (0, 0, 255) if motion_info['is_moving'] else (0, 255, 0)  # Red for moving, Green for steady
            
            # Draw motion status in top-right corner
            text = f"Camera: {motion_status}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = width - text_size[0] - 10
            text_y = 30
            
            # Draw background rectangle
            cv2.rectangle(frame, (text_x - 5, text_y - 25), (text_x + text_size[0] + 5, text_y + 5), (0, 0, 0), -1)
            # Draw text
            cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, motion_color, 2)
            
            # Draw motion magnitude bar
            if motion_info['motion_magnitude'] > 0:
                bar_width = int(min(motion_info['motion_magnitude'] * 10, 200))  # Scale magnitude to pixels
                cv2.rectangle(frame, (text_x, text_y + 10), (text_x + bar_width, text_y + 20), motion_color, -1)
        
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

def test_camera_motion_detection(video_path=None):
    """
    Test function to demonstrate camera motion detection
    
    Args:
        video_path: Path to test video (uses default VIDEO_PATH if None)
    """
    test_video = video_path or VIDEO_PATH
    
    if not os.path.exists(test_video):
        print(f"❌ Test video not found: {test_video}")
        return
    
    print("🎯 Testing Camera Motion Detection")
    print("=" * 50)
    
    # Initialize motion detector
    detector = CameraMotionDetector(motion_threshold=2.0, feature_threshold=0.01, max_features=500)
    
    cap = cv2.VideoCapture(test_video)
    if not cap.isOpened():
        print(f"❌ Failed to open video: {test_video}")
        return
    
    frame_count = 0
    moving_frames = 0
    steady_frames = 0
    
    print("Processing frames for motion detection test...")
    print("Press 'q' to quit early\n")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect motion
        motion_info = detector.detect_motion(frame)
        
        if motion_info['is_moving']:
            moving_frames += 1
        else:
            steady_frames += 1
        
        # Print detailed info for first 10 frames and every 50th frame
        if frame_count <= 10 or frame_count % 50 == 0:
            status = "MOVING" if motion_info['is_moving'] else "STEADY"
            print(f"Frame {frame_count:4d}: {status:7s} | "
                  f"Magnitude: {motion_info['motion_magnitude']:6.1f}px | "
                  f"Confidence: {motion_info['confidence']:4.2f} | "
                  f"Features: {motion_info['feature_count']:3d} | "
                  f"Method: {motion_info['method']}")
            
            if frame_count > 5:  # Show trend after a few frames
                trend = detector.get_motion_trend()
                print(f"           Motion trend: {trend}")
        
        # Break if processing too many frames (for demo purposes)
        if frame_count >= 200:
            print("\\nStopping after 200 frames (demo limit)")
            break
    
    cap.release()
    
    # Summary
    print("\\n" + "=" * 50)
    print("MOTION DETECTION TEST SUMMARY")
    print("=" * 50)
    print(f"Total frames processed: {frame_count}")
    print(f"Moving frames: {moving_frames} ({moving_frames/frame_count*100:.1f}%)")
    print(f"Steady frames: {steady_frames} ({steady_frames/frame_count*100:.1f}%)")
    
    motion_percentage = moving_frames / frame_count * 100 if frame_count > 0 else 0
    if motion_percentage > 70:
        print("📹 Video appears to have significant camera movement")
    elif motion_percentage > 30:
        print("📹 Video has moderate camera movement")
    else:
        print("📹 Video appears to be mostly steady")
    
    print("\\n✅ Motion detection test completed!")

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