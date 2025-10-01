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
import requests
from datetime import datetime, timedelta
from collections import deque, defaultdict
from difflib import get_close_matches

# Azure Blob Storage imports
try:
    from azure.storage.blob import BlobServiceClient, BlobClient
    AZURE_AVAILABLE = True
    print("✅ Azure Storage SDK available")
except ImportError:
    AZURE_AVAILABLE = False
    print("⚠️ Azure Storage SDK not available - will use HTTP upload")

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
# IP Camera Configuration
USE_IP_CAMERA = True  # Set to True for live IP camera, False for video file
HEADLESS_MODE = True  # Set to True to run without video display window
RTSP_TIMEOUT = 10  # Connection timeout in seconds
RECONNECT_ATTEMPTS = 3  # Number of reconnection attempts

# Fallback video file if IP camera fails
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
os.makedirs("vehicle", exist_ok=True)  # Directory for detected license plate images

# -----------------------------
# AZURE BLOB STORAGE CONFIG
# -----------------------------
AZURE_STORAGE_ACCOUNT = "sakarguard"
AZURE_CONTAINER_NAME = "unauthoriseddetectionfile"
AZURE_FOLDER_PATH = "detection_logs"

# Azure connection string (you'll need to provide this)
# Get from Azure Portal -> Storage Account -> Access Keys
# Load from environment or .env file
def load_env_variables():
    """Load environment variables from .env file if it exists"""
    if os.path.exists('.env'):
        with open('.env', 'r') as f:
            for line in f:
                if '=' in line and not line.strip().startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value.strip('"')

# Load environment variables
load_env_variables()

AZURE_CONNECTION_STRING = os.getenv('AZURE_STORAGE_CONNECTION_STRING', '').strip('"')
# Alternative: Use SAS token or access key
AZURE_SAS_TOKEN = os.getenv('AZURE_SAS_TOKEN', '')
AZURE_ACCOUNT_KEY = os.getenv('AZURE_ACCOUNT_KEY', '')
AZURE_STORAGE_ACCOUNT = os.getenv('AZURE_STORAGE_ACCOUNT', 'sakarguard')
AZURE_CONTAINER_NAME = os.getenv('AZURE_CONTAINER_NAME', 'unauthorisedvehicledetection')
AZURE_BASE_URL = f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net/{AZURE_CONTAINER_NAME}/"
AZURE_BLOB_URL = AZURE_BASE_URL + "detection_logs/"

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
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/102",  # Sub stream for speed
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/101",  # Main stream
    VIDEO_PATH  # Fallback to video file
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
def save_prediction_to_json_realtime(prediction_entry):
    """Save prediction to JSON file in real-time as predictions happen"""
    try:
        current_date = datetime.now().strftime("%Y-%m-%d")
        json_filename = f"{current_date}.json"
        
        # Load existing data or create new
        if os.path.exists(json_filename):
            with open(json_filename, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
        else:
            # Create initial structure
            json_data = {
                'licence_plate_detection': {
                    'session_info': {
                        'date': current_date,
                        'timestamp': datetime.now().isoformat(),
                        'total_predictions': 0,
                        'total_tracks': 0,
                        'session_stats': stats.copy(),
                        'system_info': {
                            'processing_size': PROCESSING_SIZE,
                            'detection_threshold': DETECTION_CONFIDENCE_THRESHOLD,
                            'threading_enabled': USE_THREADING,
                            'video_source': VIDEO_PATH
                        }
                    },
                    'detections': [],
                    'track_states': {},
                    'vehicle_files': []
                }
            }
        
        # Add the new prediction
        json_data['licence_plate_detection']['detections'].append(prediction_entry)
        
        # Update session info
        json_data['licence_plate_detection']['session_info']['total_predictions'] = len(json_data['licence_plate_detection']['detections'])
        json_data['licence_plate_detection']['session_info']['total_tracks'] = len(TRACKED_PLATES)
        json_data['licence_plate_detection']['session_info']['session_stats'] = stats.copy()
        json_data['licence_plate_detection']['session_info']['timestamp'] = datetime.now().isoformat()
        
        # Update track states
        for track_id, track_info in TRACKED_PLATES.items():
            json_data['licence_plate_detection']['track_states'][str(track_id)] = {
                'final_plate_number': track_info.get('plate_number'),
                'final_status': track_info.get('status'),
                'all_predictions': track_info.get('all_predictions', []),
                'frames_tracked': track_info.get('frames_tracked', 0),
                'ocr_attempts': track_info.get('ocr_attempts', 0),
                'bbox': track_info.get('bbox')
            }
        
        # Save updated JSON
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Real-time JSON update: {json_filename} (Total predictions: {len(json_data['licence_plate_detection']['detections'])})")
        
        # Upload to Azure if configured (overwrites existing daily file)
        if AZURE_CONNECTION_STRING:
            azure_result = upload_json_to_azure(json_filename)
            if azure_result:
                print(f"☁️ Daily JSON updated on Azure: {azure_result['azure_url']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error saving real-time prediction: {e}")
        return False

def save_predictions_to_json():
    """Save all predictions to a JSON file with current date"""
    try:
        # Generate filename with current date
        current_date = datetime.now().strftime("%Y-%m-%d")
        json_filename = f"{current_date}.json"
        
        # Prepare comprehensive data structure
        json_data = {
            'licence_plate_detection': {
                'session_info': {
                    'date': current_date,
                    'timestamp': datetime.now().isoformat(),
                    'total_predictions': len(predictions_log),
                    'total_tracks': len(TRACKED_PLATES),
                    'session_stats': stats.copy(),
                    'system_info': {
                        'processing_size': PROCESSING_SIZE,
                        'detection_threshold': DETECTION_CONFIDENCE_THRESHOLD,
                        'threading_enabled': USE_THREADING
                    }
                },
                'detections': predictions_log,
                'track_states': {}
            }
        }
        
        # Add final state of all tracks
        for track_id, track_info in TRACKED_PLATES.items():
            json_data['licence_plate_detection']['track_states'][str(track_id)] = {
                'final_plate_number': track_info.get('plate_number'),
                'final_status': track_info.get('status'),
                'all_predictions': track_info.get('all_predictions', []),
                'frames_tracked': track_info.get('frames_tracked', 0),
                'ocr_attempts': track_info.get('ocr_attempts', 0),
                'bbox': track_info.get('bbox')
            }
        
        # Save to local JSON file
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"📝 Predictions saved to {json_filename}")
        print(f"   Total predictions logged: {len(predictions_log)}")
        
        # Upload to Azure only if credentials are configured
        azure_upload_success = False
        if AZURE_CONNECTION_STRING or AZURE_SAS_TOKEN or AZURE_ACCOUNT_KEY:
            print("🌐 Uploading to Azure Blob Storage...")
            azure_upload_success = upload_predictions_to_azure()
            
            if azure_upload_success:
                print("✅ Azure upload completed successfully")
            else:
                print("⚠️ Azure upload failed, but local file saved")
        else:
            print("ℹ️ Azure credentials not configured - skipping upload")
        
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
                'licence_plate_detection': {
                    'backup_info': {
                        'timestamp': datetime.now().isoformat(),
                        'predictions_count': len(predictions_log),
                        'stats': stats.copy()
                    },
                    'detections': predictions_log[-100:] if not force else predictions_log  # Last 100 or all if forced
                }
            }
            
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            if force:
                print(f"💾 Emergency backup saved to {json_filename}")
    except Exception as e:
        print(f"❌ Backup save error: {e}")

def upload_to_azure_blob(local_filename, blob_name):
    """Upload JSON file to Azure Blob Storage"""
    try:
        if not AZURE_AVAILABLE:
            return upload_to_azure_http(local_filename, blob_name)
        
        # Method 1: Using Azure SDK
        if AZURE_CONNECTION_STRING:
            blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
        elif AZURE_ACCOUNT_KEY:
            blob_service_client = BlobServiceClient(
                account_url=f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net",
                credential=AZURE_ACCOUNT_KEY
            )
        else:
            return upload_to_azure_http(local_filename, blob_name)
        
        # Upload file
        blob_client = blob_service_client.get_blob_client(
            container=AZURE_CONTAINER_NAME, 
            blob=f"{AZURE_FOLDER_PATH}/{blob_name}"
        )
        
        with open(local_filename, 'rb') as data:
            blob_client.upload_blob(data, overwrite=True)
        
        print(f"✅ Successfully uploaded {blob_name} to Azure Blob Storage")
        return True
        
    except Exception as e:
        print(f"❌ Azure SDK upload failed: {e}")
        return upload_to_azure_http(local_filename, blob_name)

def upload_to_azure_http(local_filename, blob_name):
    """Upload using HTTP PUT request (fallback method)"""
    try:
        # Construct the blob URL
        blob_url = f"{AZURE_BLOB_URL}{blob_name}"
        
        # Read file content
        with open(local_filename, 'rb') as f:
            file_data = f.read()
        
        # Headers for blob upload
        headers = {
            'x-ms-blob-type': 'BlockBlob',
            'Content-Type': 'application/json'
        }
        
        # Add SAS token if available
        if AZURE_SAS_TOKEN:
            blob_url += f"?{AZURE_SAS_TOKEN}"
        
        # Make PUT request
        response = requests.put(blob_url, data=file_data, headers=headers, timeout=30)
        
        if response.status_code in [201, 200]:
            print(f"✅ HTTP upload successful: {blob_name}")
            return True
        else:
            print(f"❌ HTTP upload failed: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ HTTP upload error: {e}")
        return False

def test_azure_connection_with_dummy_data():
    """Test Azure connection with dummy licence plate detection data"""
    try:
        print("🧪 Testing Azure connection with dummy data...")
        
        # Create dummy licence plate detection data
        current_time = datetime.now()
        dummy_data = {
            'licence_plate_detection': {
                'session_info': {
                    'date': current_time.strftime('%Y-%m-%d'),
                    'timestamp': current_time.isoformat(),
                    'total_predictions': 3,
                    'total_tracks': 2,
                    'session_stats': {
                        'frames': 100,
                        'fps': 25.5,
                        'detections': 5,
                        'authorized': 2,
                        'unauthorized': 1
                    },
                    'system_info': {
                        'processing_size': PROCESSING_SIZE,
                        'detection_threshold': DETECTION_CONFIDENCE_THRESHOLD,
                        'threading_enabled': USE_THREADING,
                        'test_mode': True
                    }
                },
                'detections': [
                    {
                        'type': 'session_start',
                        'session_start': current_time.isoformat(),
                        'licence_plate_system_config': {
                            'threading': True,
                            'processing_size': [640, 360],
                            'display_size': [800, 450],
                            'detection_interval': 5,
                            'ocr_interval': 15,
                            'debug_mode': True,
                            'azure_enabled': True,
                            'test_mode': True
                        }
                    },
                    {
                        'type': 'plate_detection',
                        'timestamp': (current_time.replace(microsecond=0) + timedelta(seconds=5)).isoformat(),
                        'track_id': 1,
                        'plate_number': 'MH12AB1234',
                        'bbox': [150, 100, 350, 180],
                        'frame_count': 25,
                        'is_authorized': True,
                        'all_predictions': ['MH12AB1234'],
                        'detection_confidence': 0.87,
                        'status_change': 'PENDING -> AUTHORIZED',
                        'final_status': 'AUTHORIZED'
                    },
                    {
                        'type': 'plate_detection',
                        'timestamp': (current_time.replace(microsecond=0) + timedelta(seconds=15)).isoformat(),
                        'track_id': 2,
                        'plate_number': 'KA01XY9999',
                        'bbox': [200, 150, 400, 230],
                        'frame_count': 75,
                        'is_authorized': False,
                        'all_predictions': ['KA01XY9999'],
                        'detection_confidence': 0.92,
                        'status_change': 'PENDING -> UNAUTHORIZED',
                        'final_status': 'UNAUTHORIZED'
                    },
                    {
                        'type': 'session_end',
                        'timestamp': (current_time.replace(microsecond=0) + timedelta(seconds=30)).isoformat(),
                        'session_summary': {
                            'total_runtime_seconds': 30.5,
                            'final_stats': {
                                'frames': 100,
                                'fps': 25.5,
                                'detections': 5,
                                'authorized': 2,
                                'unauthorized': 1
                            },
                            'total_frames_processed': 100,
                            'average_fps': 25.5,
                            'licence_plates_detected': 2,
                            'authorized_detections': 2,
                            'unauthorized_detections': 1
                        }
                    }
                ],
                'track_states': {
                    '1': {
                        'final_plate_number': 'MH12AB1234',
                        'final_status': 'AUTHORIZED',
                        'all_predictions': ['MH12AB1234'],
                        'frames_tracked': 20,
                        'ocr_attempts': 2,
                        'bbox': [150, 100, 350, 180]
                    },
                    '2': {
                        'final_plate_number': 'KA01XY9999',
                        'final_status': 'UNAUTHORIZED',
                        'all_predictions': ['KA01XY9999'],
                        'frames_tracked': 15,
                        'ocr_attempts': 1,
                        'bbox': [200, 150, 400, 230]
                    }
                }
            }
        }
        
        # Save dummy data to local file
        test_filename = f"test_dummy_{current_time.strftime('%Y%m%d_%H%M%S')}.json"
        with open(test_filename, 'w', encoding='utf-8') as f:
            json.dump(dummy_data, f, indent=2, ensure_ascii=False)
        
        print(f"📝 Created dummy test file: {test_filename}")
        
        # Test Azure upload
        blob_name = f"test_detection_log_{current_time.strftime('%Y-%m-%d_%H%M%S')}.json"
        upload_success = upload_to_azure_blob(test_filename, blob_name)
        
        # Clean up local test file
        if os.path.exists(test_filename):
            os.remove(test_filename)
            print(f"🗑️ Cleaned up local test file")
        
        if upload_success:
            azure_url = f"{AZURE_BLOB_URL}{blob_name}"
            print(f"✅ Azure test successful!")
            print(f"🌐 Test file uploaded to: {azure_url}")
            return True
        else:
            print(f"❌ Azure test failed - will use local-only mode")
            return False
            
    except Exception as e:
        print(f"❌ Azure connection test error: {e}")
        return False

def upload_predictions_to_azure():
    """Upload the predictions JSON to Azure and return status"""
    try:
        current_date = datetime.now().strftime("%Y-%m-%d")
        local_filename = f"{current_date}.json"
        blob_name = f"detection_log_{current_date}.json"
        
        if not os.path.exists(local_filename):
            print(f"⚠️ Local file {local_filename} not found")
            return False
        
        # Upload to Azure
        success = upload_to_azure_blob(local_filename, blob_name)
        
        if success:
            azure_url = f"{AZURE_BLOB_URL}{blob_name}"
            print(f"🌐 File available at: {azure_url}")
            
            # Add Azure info to predictions log
            azure_info = {
                'type': 'azure_upload_success',
                'timestamp': datetime.now().isoformat(),
                'azure_blob_info': {
                    'blob_name': blob_name,
                    'azure_url': azure_url,
                    'upload_status': 'success',
                    'container': AZURE_CONTAINER_NAME,
                    'folder_path': AZURE_FOLDER_PATH
                }
            }
            predictions_log.append(azure_info)
            
            return True
        else:
            # Log failed upload
            azure_info = {
                'type': 'azure_upload_failed',
                'timestamp': datetime.now().isoformat(),
                'azure_blob_info': {
                    'blob_name': blob_name,
                    'upload_status': 'failed',
                    'error': 'Upload failed',
                    'container': AZURE_CONTAINER_NAME,
                    'folder_path': AZURE_FOLDER_PATH
                }
            }
            predictions_log.append(azure_info)
            return False
            
    except Exception as e:
        print(f"❌ Azure upload process error: {e}")
        return False

def upload_vehicle_image_to_azure(image_path, plate_number, track_id, timestamp_str):
    """Upload a vehicle image to Azure Blob Storage"""
    try:
        if not os.path.exists(image_path):
            print(f"❌ Vehicle image not found: {image_path}")
            return False
            
        if not AZURE_CONNECTION_STRING:
            print("⚠️ Azure connection string not configured")
            return False
        
        # Create blob name with date-based folder structure
        current_date = datetime.now().strftime('%Y-%m-%d')
        image_filename = os.path.basename(image_path)
        blob_name = f"vehicle/{current_date}/{image_filename}"
        
        # Upload to Azure
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
        blob_client = blob_service_client.get_blob_client(container=AZURE_CONTAINER_NAME, blob=blob_name)
        
        with open(image_path, "rb") as data:
            blob_client.upload_blob(data, overwrite=True)
        
        azure_url = f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net/{AZURE_CONTAINER_NAME}/{blob_name}"
        print(f"✅ Vehicle image uploaded to Azure: {azure_url}")
        
        return {
            'blob_name': blob_name,
            'azure_url': azure_url,
            'upload_status': 'success',
            'local_path': image_path
        }
        
    except Exception as e:
        print(f"❌ Error uploading vehicle image to Azure: {e}")
        return None

def upload_json_to_azure(json_path):
    """Upload JSON file to Azure Blob Storage"""
    try:
        if not os.path.exists(json_path):
            print(f"❌ JSON file not found: {json_path}")
            return False
            
        if not AZURE_CONNECTION_STRING:
            print("⚠️ Azure connection string not configured") 
            return False
        
        # Create blob name with detection_logs folder
        json_filename = os.path.basename(json_path)
        blob_name = f"detection_logs/{json_filename}"
        
        # Upload to Azure
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
        blob_client = blob_service_client.get_blob_client(container=AZURE_CONTAINER_NAME, blob=blob_name)
        
        with open(json_path, "rb") as data:
            blob_client.upload_blob(data, overwrite=True)
        
        azure_url = f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net/{AZURE_CONTAINER_NAME}/{blob_name}"
        
        # Read the JSON to get detection count for better logging
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
                total_detections = len(json_data.get('licence_plate_detection', {}).get('detections', []))
                print(f"✅ Daily JSON updated on Azure: {azure_url} ({total_detections} total detections)")
        except:
            print(f"✅ JSON uploaded to Azure: {azure_url}")
        
        return {
            'blob_name': blob_name,
            'azure_url': azure_url,
            'upload_status': 'success',
            'local_path': json_path
        }
        
    except Exception as e:
        print(f"❌ Error uploading JSON to Azure: {e}")
        return None

def save_vehicle_detection(cropped_plate, original_frame, bbox, plate_number, track_id, frame_count, confidence):
    """Save detected vehicle/license plate images to vehicle directory"""
    try:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]  # Include milliseconds
        
        # Create filename with all details
        safe_plate = re.sub(r'[^\w]', '', plate_number)  # Remove special characters
        filename_base = f"vehicle_track{track_id}_{safe_plate}_{timestamp}_frame{frame_count}"
        
        # Save cropped license plate
        plate_filename = f"vehicle/{filename_base}_plate.jpg"
        cv2.imwrite(plate_filename, cropped_plate)
        
        # Save larger context area from original frame
        x1, y1, x2, y2 = bbox
        # Expand bbox for context (add 50% padding)
        height, width = original_frame.shape[:2]
        padding_x = int((x2 - x1) * 0.5)
        padding_y = int((y2 - y1) * 0.5)
        
        context_x1 = max(0, x1 - padding_x)
        context_y1 = max(0, y1 - padding_y)
        context_x2 = min(width, x2 + padding_x)
        context_y2 = min(height, y2 + padding_y)
        
        vehicle_context = original_frame[context_y1:context_y2, context_x1:context_x2]
        context_filename = f"vehicle/{filename_base}_context.jpg"
        cv2.imwrite(context_filename, vehicle_context)
        
        # Create detection info
        detection_info = {
            'timestamp': datetime.now().isoformat(),
            'track_id': track_id,
            'plate_number': plate_number,
            'frame_number': frame_count,
            'detection_confidence': confidence,
            'bbox_original': bbox,
            'bbox_context': [context_x1, context_y1, context_x2, context_y2],
            'files': {
                'plate_image': plate_filename,
                'context_image': context_filename
            },
            'azure_uploads': {}
        }
        
        print(f"📸 Saved vehicle detection: {plate_filename}")
        
        # Upload to Azure if configured
        if AZURE_CONNECTION_STRING:
            timestamp_str = timestamp
            
            # Upload plate image
            plate_azure_result = upload_vehicle_image_to_azure(plate_filename, plate_number, track_id, timestamp_str)
            if plate_azure_result:
                detection_info['azure_uploads']['plate_image'] = plate_azure_result
            
            # Upload context image  
            context_azure_result = upload_vehicle_image_to_azure(context_filename, plate_number, track_id, timestamp_str)
            if context_azure_result:
                detection_info['azure_uploads']['context_image'] = context_azure_result
        
        return detection_info
        
    except Exception as e:
        print(f"❌ Error saving vehicle detection: {e}")
        return None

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
    """Load authorized plate numbers directly from Azure blob storage"""
    global AUTHORIZED_PLATES
    
    try:
        print("🌐 Fetching authorized plates directly from Azure...")
        
        # Use Azure blob service client with authentication
        from azure.storage.blob import BlobServiceClient
        
        if AZURE_CONNECTION_STRING:
            blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
        elif AZURE_ACCOUNT_KEY:
            blob_service_client = BlobServiceClient(
                account_url=f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net",
                credential=AZURE_ACCOUNT_KEY
            )
        else:
            print("❌ No Azure credentials found")
            print("⚠️ Using empty authorized plates set - all plates will be UNAUTHORIZED") 
            AUTHORIZED_PLATES = set()
            return
        
        # Fetch from authorised_plates container
        blob_client = blob_service_client.get_blob_client(
            container='authorisedfile', 
            blob='authorisedplates/authorised_plates.txt'
        )
        
        plates_content = blob_client.download_blob().readall().decode('utf-8')
        AUTHORIZED_PLATES = set(line.strip().upper() for line in plates_content.splitlines() if line.strip())
        
        if AUTHORIZED_PLATES:
            print(f"✅ Loaded {len(AUTHORIZED_PLATES)} authorized plates directly from Azure")
            return
    
    except Exception as e:
        print(f"❌ Failed to fetch authorized plates from Azure: {e}")
        print("⚠️ Using empty authorized plates set - all plates will be UNAUTHORIZED")
        AUTHORIZED_PLATES = set()

def refresh_authorized_plates_from_azure():
    """Refresh authorized plates directly from Azure blob storage"""
    global AUTHORIZED_PLATES
    
    try:
        from azure.storage.blob import BlobServiceClient
        
        if AZURE_CONNECTION_STRING:
            blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
        elif AZURE_ACCOUNT_KEY:
            blob_service_client = BlobServiceClient(
                account_url=f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net",
                credential=AZURE_ACCOUNT_KEY
            )
        else:
            print("❌ No Azure credentials found for refresh")
            return False
        
        # Fetch from authorised_plates container  
        blob_client = blob_service_client.get_blob_client(
            container='authorisedfile',
            blob='authorisedplates/authorised_plates.txt'
        )
        
        plates_content = blob_client.download_blob().readall().decode('utf-8')
        new_authorized_plates = set(line.strip().upper() for line in plates_content.splitlines() if line.strip())
        
        if new_authorized_plates != AUTHORIZED_PLATES:
            old_count = len(AUTHORIZED_PLATES)
            AUTHORIZED_PLATES = new_authorized_plates
            print(f"🔄 Updated authorized plates from Azure: {old_count} → {len(AUTHORIZED_PLATES)} plates")
            return True
        else:
            print(f"✅ Authorized plates up to date ({len(AUTHORIZED_PLATES)} plates)")
            return False
            
    except Exception as e:
        print(f"⚠️ Failed to refresh authorized plates from Azure: {e}")
        return False

def update_track_authorization(track_id, plate_number):
    """Update track with new prediction - can upgrade from UNAUTHORIZED to AUTHORIZED"""
    global predictions_log
    track_info = TRACKED_PLATES[track_id]
    
    # Add to predictions history
    if plate_number not in track_info['all_predictions']:
        track_info['all_predictions'].append(plate_number)
    
    # Log this prediction to JSON log
    prediction_entry = {
        'type': 'plate_detection',
        'timestamp': datetime.now().isoformat(),
        'track_id': track_id,
        'plate_number': plate_number,
        'bbox': track_info['bbox'],
        'frame_count': track_info.get('last_seen', 0),
        'is_authorized': plate_number in AUTHORIZED_PLATES,
        'all_predictions': track_info['all_predictions'].copy(),
        'detection_confidence': 0.0,  # Will be updated if available
        'vehicle_files': []  # Will store saved image files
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
    
    # Always add to predictions log and save to JSON
    predictions_log.append(prediction_entry)
    
    # Save to JSON file in real-time - THIS HAPPENS FOR ALL PREDICTIONS
    save_result = save_prediction_to_json_realtime(prediction_entry)
    
    # Periodic save
    save_periodic_json()
    
    # Note: JSON is uploaded to Azure on every detection (daily file approach)
    # No need for periodic bulk uploads since we update the single daily file
    
    return track_info['status'] if track_info['status'] else "UNAUTHORIZED"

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
    """Validate and correct plate text with improved error handling"""
    if not plate_text or len(plate_text) < 6:
        return plate_text, False
    
    # First try exact match
    if PLATE_PATTERN.match(plate_text):
        state_code = plate_text[:2]
        corrected_state = correct_state_code(state_code)
        corrected_plate = corrected_state + plate_text[2:]
        return corrected_plate, corrected_state in VALID_STATE_CODES
    
    # Try more flexible validation for OCR errors
    cleaned = re.sub(r'[^A-Z0-9]', '', plate_text.upper())  # Remove non-alphanumeric
    
    # Check if it looks like Indian plate format (2 letters, then numbers/letters)
    flexible_pattern = re.compile(r'^[A-Z]{2}[0-9A-Z]{4,8}$')
    if flexible_pattern.match(cleaned) and 8 <= len(cleaned) <= 12:
        # Try to extract state code and validate
        state_code = cleaned[:2]
        corrected_state = correct_state_code(state_code)
        
        if corrected_state in VALID_STATE_CODES:
            # Further validation: should have numbers
            rest_of_plate = cleaned[2:]
            if re.search(r'[0-9]', rest_of_plate):  # Must contain at least one number
                corrected_plate = corrected_state + rest_of_plate
                print(f"🔧 OCR Correction: '{plate_text}' -> '{corrected_plate}'")
                return corrected_plate, True
    
    # Last resort: if it contains MH and numbers, try to salvage it
    if 'MH' in cleaned and re.search(r'[0-9]', cleaned) and len(cleaned) >= 8:
        # Find MH position and reconstruct
        mh_pos = cleaned.find('MH')
        if mh_pos >= 0:
            potential_plate = 'MH' + cleaned[mh_pos+2:mh_pos+10]  # Take up to 8 more chars
            if re.match(r'^MH[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$', potential_plate):
                print(f"🔧 OCR Salvage: '{plate_text}' -> '{potential_plate}'")
                return potential_plate, True
    
    return plate_text, False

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
            
            print(f"🔍 OCR Worker: Processing frame {frame_id} with {len(detections)} detections")
            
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
                    print(f"🔍 OCR Worker: Processing detection {i}, crop size: {cropped.shape}")
                    
                    try:
                        raw_text, cleaned_text = extract_text_from_crop(cropped, debug_name, frame_id)
                        print(f"🔍 OCR Worker: Detection {i} - Raw: '{raw_text}', Cleaned: '{cleaned_text}'")
                        
                        if cleaned_text and len(cleaned_text) >= 6:
                            corrected_text, is_valid = validate_and_correct_plate(cleaned_text)
                            print(f"🔍 OCR Worker: Validation - Corrected: '{corrected_text}', Valid: {is_valid}")
                            if is_valid:
                                # Save vehicle detection images
                                detection_info = save_vehicle_detection(
                                    cropped, original_frame, 
                                    [x1_orig, y1_orig, x2_orig, y2_orig], 
                                    corrected_text, 0, frame_id, conf
                                )
                                
                                # Store result for main thread
                                ocr_result = {
                                    'frame_id': frame_id,
                                    'bbox': [x1_orig, y1_orig, x2_orig, y2_orig],
                                    'confidence': conf,
                                    'raw_text': raw_text,
                                    'cleaned_text': cleaned_text,
                                    'corrected_text': corrected_text,
                                    'debug_name': debug_name,
                                    'timestamp': time.time(),
                                    'vehicle_detection': detection_info  # Add vehicle detection info
                                }
                                # Store in global results
                                if frame_id not in ocr_results:
                                    ocr_results[frame_id] = []
                                ocr_results[frame_id].append(ocr_result)
                                
                                if DEBUG_DETECTIONS:
                                    print(f"🔍 OCR Result: {corrected_text} (conf={conf:.3f}) in frame {frame_id}")
                        else:
                            print(f"🔍 OCR Worker: Detection {i} - Text too short or invalid: '{cleaned_text}'")
                    except Exception as ocr_error:
                        print(f"🔍 OCR Worker: Error processing detection {i}: {ocr_error}")
                        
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
    print("🚗 ANPR High Performance with Full Features + Azure Integration")
    print("="*65)
    print(f"Threading: {'ON' if USE_THREADING else 'OFF'}")
    print(f"Display Mode: {'HEADLESS (no window)' if HEADLESS_MODE else 'WINDOWED'}")
    print(f"Processing: {PROCESSING_SIZE} | Display: {DISPLAY_SIZE}")
    print(f"Detection Interval: {YOLO_DETECTION_INTERVAL}")
    print(f"JSON Logging: ENABLED (saves as {datetime.now().strftime('%Y-%m-%d')}.json)")
    print(f"Azure Upload: {'ENABLED' if AZURE_CONNECTION_STRING or AZURE_SAS_TOKEN or AZURE_ACCOUNT_KEY else 'DISABLED - No credentials'}")
    print(f"Azure URL: {AZURE_BLOB_URL}")
    print("="*65)
    
    # Initialize session log entry
    session_start = datetime.now()
    predictions_log.append({
        'type': 'session_start',
        'session_start': session_start.isoformat(),
        'licence_plate_system_config': {
            'threading': USE_THREADING,
            'processing_size': PROCESSING_SIZE,
            'display_size': DISPLAY_SIZE,
            'detection_interval': YOLO_DETECTION_INTERVAL,
            'ocr_interval': OCR_PROCESSING_INTERVAL,
            'debug_mode': DEBUG_DETECTIONS,
            'headless_mode': HEADLESS_MODE,
            'ip_camera': USE_IP_CAMERA,
            'azure_enabled': bool(AZURE_CONNECTION_STRING or AZURE_SAS_TOKEN or AZURE_ACCOUNT_KEY)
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
        
        # Test Azure connection with dummy data
        azure_enabled = False
        current_date = datetime.now().strftime('%Y-%m-%d')
        print(f"📅 Daily JSON file: {current_date}.json (single file per day)")
        
        if AZURE_CONNECTION_STRING or AZURE_SAS_TOKEN or AZURE_ACCOUNT_KEY:
            print("✅ Azure connection configured")
            # Skip dummy test - focus on real detections only
            azure_enabled = True
            if azure_enabled:
                print("✅ Azure integration enabled - single daily file will be updated in real-time")
            else:
                print("⚠️ Azure test failed - continuing with local-only mode")
        else:
            print("⚠️ No Azure credentials configured - running in local-only mode")
            print("   To enable Azure: Configure credentials in .env file")
        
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
        
        # Create window (only if not in headless mode)
        if not HEADLESS_MODE:
            cv2.namedWindow('ANPR High Performance', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('ANPR High Performance', DISPLAY_SIZE[0], DISPLAY_SIZE[1])
            print("🚀 High performance ANPR started - targeting 30+ FPS...")
            print("   Press 'q' to quit, 's' to save current frame")
        else:
            print("🚀 High performance ANPR started in HEADLESS mode - no display window")
            print("   Press Ctrl+C to stop the system")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("📹 Stream ended")
                break
            
            frame_count += 1
            stats['frames'] = frame_count
            
            # Periodically refresh authorized plates directly from Azure (every 2 minutes ~ 3600 frames at 30fps)
            if frame_count % 3600 == 0:
                print(f"🔄 Refreshing authorized plates from Azure... (Frame {frame_count})")
                threading.Thread(target=refresh_authorized_plates_from_azure, daemon=True).start()
            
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
                
                # Process OCR results from background thread (check all available results)
                if ocr_results:  # Check if there are any OCR results available
                    print(f"🔍 Main Thread: Found OCR results in {len(ocr_results)} frames")
                    frames_with_results = list(ocr_results.keys())
                    
                    for check_frame in frames_with_results:
                        ocr_frame_results = ocr_results[check_frame]
                        print(f"🔍 Main Thread: Processing frame {check_frame} with {len(ocr_frame_results)} OCR results")
                        
                        for ocr_result in ocr_frame_results:
                            bbox = ocr_result['bbox']
                            corrected_text = ocr_result['corrected_text']
                            
                            print(f"🔍 Main Thread: Processing OCR result: '{corrected_text}' at {bbox}")
                            
                            # Count this as a valid detection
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
                            best_iou = 0.0
                            for track_id, track_info in TRACKED_PLATES.items():
                                iou = calculate_iou(scaled_bbox, track_info['bbox'])
                                if iou > 0.3 and iou > best_iou:  # Lower threshold for better matching
                                    matched_track_id = track_id
                                    best_iou = iou
                            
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
                                print(f"🔍 Main Thread: Created new track {matched_track_id} for '{corrected_text}'")
                            else:
                                print(f"🔍 Main Thread: Matched to existing track {matched_track_id} (IoU: {best_iou:.3f}) for '{corrected_text}'")
                            
                            # Update track with OCR result
                            track_info = TRACKED_PLATES[matched_track_id]
                            track_info['all_predictions'].append(corrected_text)
                            
                            # Update detection confidence and vehicle files in prediction entry
                            if 'vehicle_detection' in ocr_result and ocr_result['vehicle_detection']:
                                vehicle_info = ocr_result['vehicle_detection']
                                # Update the most recent prediction entry for this track/plate
                                for pred in reversed(predictions_log):  # Check most recent first
                                    if (pred.get('type') == 'plate_detection' and 
                                        pred.get('track_id') == matched_track_id and
                                        pred.get('plate_number') == corrected_text):
                                        pred['detection_confidence'] = vehicle_info['detection_confidence']
                                        pred['vehicle_files'] = vehicle_info['files']
                                        pred['vehicle_bbox_context'] = vehicle_info['bbox_context']
                                        
                                        # Update the JSON file with vehicle info
                                        save_prediction_to_json_realtime(pred)
                                        break
                            
                            print(f"🔍 Main Thread: Calling update_track_authorization for track {matched_track_id} with plate '{corrected_text}'")
                            current_status = update_track_authorization(matched_track_id, corrected_text)
                            print(f"🔍 Main Thread: Authorization result: {current_status}")
                            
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
                        
                # Clean up old OCR results (keep only recent ones)
                frames_to_cleanup = []
                for frame_id in list(ocr_results.keys()):
                    if frame_id < frame_count - 100:  # Keep results for 100 frames
                        frames_to_cleanup.append(frame_id)
                
                for frame_to_clean in frames_to_cleanup:
                    if frame_to_clean in ocr_results:
                        del ocr_results[frame_to_clean]
                        print(f"🔍 Main Thread: Cleaned up OCR results for frame {frame_to_clean}")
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
                                        # Save vehicle detection images
                                        detection_info = save_vehicle_detection(
                                            cropped, frame, 
                                            [orig_x1, orig_y1, orig_x2, orig_y2], 
                                            corrected_text, track_id, frame_count, 0.0
                                        )
                                        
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
                                            'is_valid': True,
                                            'vehicle_plate_file': detection_info['files']['plate_image'] if detection_info else '',
                                            'vehicle_context_file': detection_info['files']['context_image'] if detection_info else ''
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
            
            # Display frame (only if not in headless mode)
            if not HEADLESS_MODE:
                cv2.imshow('ANPR High Performance', display_frame)
                
                # Key handling
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    cv2.imwrite(f"anpr_capture_{frame_count}.jpg", display_frame)
                    print(f"💾 Saved frame {frame_count}")
            else:
                # In headless mode, use a small delay to prevent excessive CPU usage
                time.sleep(0.001)  # 1ms delay
        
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
            if not HEADLESS_MODE:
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
            'session_summary': {
                'total_runtime_seconds': total_time,
                'final_stats': stats.copy(),
                'total_frames_processed': frame_count,
                'average_fps': avg_fps,
                'licence_plates_detected': len([p for p in predictions_log if p.get('type') == 'plate_detection']),
                'authorized_detections': stats.get('authorized', 0),
                'unauthorized_detections': stats.get('unauthorized', 0)
            }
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