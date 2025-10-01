import cv2
import os
import re
import numpy as np
import pandas as pd
from difflib import get_close_matches
import easyocr
from ultralytics import YOLO
from collections import defaultdict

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
        Determine if the camera is steady by comparing keypoint movement
        Returns True if camera is steady, False otherwise
        """
        # Convert to grayscale if needed
        if len(current_frame.shape) == 3:
            gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = current_frame.copy()
        
        # Find keypoints and descriptors
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        
        if self.previous_frame is None or descriptors is None:
            self.previous_frame = gray.copy()
            self.previous_keypoints = keypoints
            self.previous_descriptors = descriptors
            return True  # Assume steady for first frame
        
        if self.previous_descriptors is None or len(self.previous_descriptors) == 0:
            self.previous_frame = gray.copy()
            self.previous_keypoints = keypoints
            self.previous_descriptors = descriptors
            return True
        
        # Match keypoints between frames
        try:
            matches = self.matcher.match(self.previous_descriptors, descriptors)
            matches = sorted(matches, key=lambda x: x.distance)
            
            if len(matches) < 10:  # Not enough matches to determine stability
                self.previous_frame = gray.copy()
                self.previous_keypoints = keypoints
                self.previous_descriptors = descriptors
                return False
            
            # Calculate movement of matched keypoints
            movements = []
            for match in matches[:50]:  # Use top 50 matches
                prev_pt = self.previous_keypoints[match.queryIdx].pt
                curr_pt = keypoints[match.trainIdx].pt
                movement = np.sqrt((prev_pt[0] - curr_pt[0])**2 + (prev_pt[1] - curr_pt[1])**2)
                movements.append(movement)
            
            avg_movement = np.mean(movements)
            is_steady = avg_movement < self.stability_threshold
            
            # Update previous frame data
            self.previous_frame = gray.copy()
            self.previous_keypoints = keypoints
            self.previous_descriptors = descriptors
            
            return is_steady
            
        except Exception as e:
            print(f"Error in camera stability detection: {e}")
            return False

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "bikes.mp4"
MODEL_PATH = "best_LicensePlate_yolo.pt"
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
    
    for detection in detections:
        best_match = None
        best_iou = 0
        
        for track_id, track_info in TRACKED_PLATES.items():
            if track_id in matched_tracks:
                continue
            
            iou = calculate_iou(detection, track_info['bbox'])
            if iou > best_iou and iou > iou_threshold:
                best_iou = iou
                best_match = track_id
        
        if best_match:
            matched_tracks[best_match] = detection
            TRACKED_PLATES[best_match]['bbox'] = detection
            TRACKED_PLATES[best_match]['last_seen'] = frame_count
            TRACKED_PLATES[best_match]['frames_tracked'] += 1
        else:
            unmatched_detections.append(detection)
    
    # Create new tracks for unmatched detections
    new_tracks = {}
    for detection in unmatched_detections:
        track_id = NEXT_TRACK_ID
        NEXT_TRACK_ID += 1
        new_tracks[track_id] = detection
        TRACKED_PLATES[track_id] = {
            'bbox': detection,
            'plate_number': None,
            'status': None,
            'last_seen': frame_count,
            'all_predictions': [],
            'frames_tracked': 1,
            'ocr_attempts': 0
        }
    
    return matched_tracks, new_tracks

# -----------------------------
# IMAGE PROCESSING
# -----------------------------
def deskew_license_plate(image):
    """Correct skew in license plate image"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    coords = np.column_stack(np.where(gray > 0))
    if len(coords) == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) > 45:
        return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def preprocess_license_plate(image):
    """Preprocess license plate for better OCR"""
    if image is None or image.size == 0:
        return image
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # Apply sharpening
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(blurred, -1, kernel)
    
    # Apply threshold
    _, thresh = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    return processed

def extract_text_from_crop(cropped_image, debug_name=None):
    """Extract text from cropped license plate"""
    corrected = deskew_license_plate(cropped_image)
    
    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_deskewed.jpg"), corrected)
    
    preprocessed = preprocess_license_plate(corrected)
    
    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_preprocessed.jpg"), preprocessed)
    
    try:
        # Use OCR reader
        results = reader.readtext(preprocessed, detail=0)
        
        raw_text = " ".join(results).strip()
        cleaned_text = clean_plate_text(raw_text)
        return raw_text, cleaned_text
    except Exception as e:
        print(f"OCR Error: {e}")
        return "", ""

def clean_plate_text(text):
    """Clean license plate text"""
    # Remove non-alphanumeric characters and convert to uppercase
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    # Correct common OCR mistakes
    text = text.replace('O', '0').replace('I', '1').replace('S', '5')
    return text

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
        return None
    
    state_code = plate_text[:2]
    corrected_state = correct_state_code(state_code)
    corrected_plate = corrected_state + plate_text[2:]
    
    if PLATE_PATTERN.match(corrected_plate):
        return corrected_plate
    return None

def load_authorized_plates():
    """Load authorized plates from file"""
    global AUTHORIZED_PLATES
    if os.path.exists(AUTHORIZED_PLATES_FILE):
        with open(AUTHORIZED_PLATES_FILE, 'r') as f:
            AUTHORIZED_PLATES = set(line.strip().upper() for line in f if line.strip())
    print(f"Loaded {len(AUTHORIZED_PLATES)} authorized plates")

def authorize_plate(plate_number):
    """Check if a plate is authorized"""
    return plate_number in AUTHORIZED_PLATES

# -----------------------------
# MAIN PROCESSING
# -----------------------------
def main():
    load_authorized_plates()
    
    # Initialize camera stability detector
    stability_detector = CameraStabilityDetector()
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    model = YOLO(MODEL_PATH)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'VP80')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
    
    frame_count = 0
    valid_plates_data = []
    
    print(f"Processing {total_frames} frames...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        print(f"Frame {frame_count}/{total_frames}")
        
        # Check camera stability
        is_steady = stability_detector.is_camera_steady(frame)
        
        # Only process if camera is steady
        if is_steady:
            detections = []
            
            # YOLO detection
            try:
                results = model.predict(frame, conf=0.1, verbose=False, source=frame)
                for result in results:
                    for box in result.boxes:
                        confidence = box.conf[0].item()
                        if confidence < 0.5:
                            continue
                        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                        x1, y1, x2, y2 = max(0,x1), max(0,y1), min(width,x2), min(height,y2)
                        if x2 > x1 and y2 > y1:
                            detections.append([x1, y1, x2, y2])
            
            except Exception as e:
                print(f"YOLO Error frame {frame_count}: {e}")
                continue
            
            # Track detections
            matched_tracks, new_tracks = match_detections_to_tracks(detections, frame_count)
            all_active_tracks = {**matched_tracks, **new_tracks}
            
            # Collect all detected text for this frame
            frame_detected_texts = []
            
            # Process tracks
            for track_id, bbox in all_active_tracks.items():
                track_info = TRACKED_PLATES[track_id]
                
                # Perform OCR
                should_try_ocr = (
                    track_info['ocr_attempts'] == 0 or  # First attempt
                    (track_info['status'] != "AUTHORIZED" and track_info['frames_tracked'] % 10 == 0) or  # Retry if not authorized
                    (track_info['status'] is None and track_info['ocr_attempts'] < 5)  # Retry if no valid reading
                )
                
                if should_try_ocr:
                    track_info['ocr_attempts'] += 1
                    x1, y1, x2, y2 = bbox
                    
                    # Expand bounding box slightly
                    padding = 5
                    x1 = max(0, x1 - padding)
                    y1 = max(0, y1 - padding)
                    x2 = min(width, x2 + padding)
                    y2 = min(height, y2 + padding)
                    
                    cropped = frame[y1:y2, x1:x2]
                    if cropped.size > 0:
                        debug_name = f"track{track_id}_frame{frame_count}_attempt{track_info['ocr_attempts']}"
                        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}.jpg"), cropped)
                        
                        raw_text, cleaned_text = extract_text_from_crop(cropped, debug_name=debug_name)
                        
                        if cleaned_text:
                            corrected_plate = validate_and_correct_plate(cleaned_text)
                            if corrected_plate:
                                track_info['all_predictions'].append(corrected_plate)
                                if track_info['plate_number'] != corrected_plate:
                                    track_info['plate_number'] = corrected_plate
                                    
                                    # Authorization check
                                    if authorize_plate(corrected_plate):
                                        track_info['status'] = "AUTHORIZED"
                                    else:
                                        track_info['status'] = "UNAUTHORIZED"
                                
                                # Save valid plate data
                                valid_plates_data.append({
                                    'frame': frame_count,
                                    'track_id': track_id,
                                    'plate_number': corrected_plate,
                                    'status': track_info['status'],
                                    'bbox': bbox,
                                    'raw_text': raw_text,
                                    'filename': f"{debug_name}.jpg",
                                    'camera_steady': True
                                })
                                
                                frame_detected_texts.append(corrected_plate)
                
                # Draw bounding box and text
                x1, y1, x2, y2 = bbox
                color = (0, 255, 0) if track_info['status'] == "AUTHORIZED" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Label with track ID and plate
                label = f"ID:{track_id}"
                if track_info['plate_number']:
                    label += f" {track_info['plate_number']}"
                if track_info['status']:
                    label += f" {track_info['status']}"
                
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Print frame results if any text detected
            if frame_detected_texts:
                print(f"Frame {frame_count}: Camera Steady: {', '.join(frame_detected_texts)}")
        else:
            # Camera not steady - don't process but still show frame
            pass
        
        # Add camera stability indicator
        steady_text = "Camera: STEADY" if is_steady else "Camera: MOVING"
        steady_color = (0, 255, 0) if is_steady else (0, 0, 255)
        cv2.putText(frame, steady_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, steady_color, 2)
        
        # Display frame
        cv2.imshow('YOLO Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        out.write(frame)
    
    # Save results
    if valid_plates_data:
        df = pd.DataFrame(valid_plates_data)
        df.to_csv(CSV_OUTPUT_PATH, index=False)
        print(f"Saved {len(valid_plates_data)} valid plate detections to {CSV_OUTPUT_PATH}")
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Processing complete!")

if __name__ == "__main__":
    main()