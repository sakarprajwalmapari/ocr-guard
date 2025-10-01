#!/usr/bin/env python3
"""
Simple ANPR Live Feed System
Displays live video feed with license plate detection in OpenCV window
"""

import cv2
import os
import re
import numpy as np
import time
import socket
from datetime import datetime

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
USE_IP_CAMERA = True  # Set to True to use IP camera, False for video file
VIDEO_PATH = "bikes.mp4"  # Fallback video file
MODEL_PATH = "best.pt"
DEBUG_DIR = "debug_crops_live"
AUTHORIZED_PLATES_FILE = "authorized_plates.txt"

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
    "http://localhost:8080/video.mjpg"
]

# Global variables
AUTHORIZED_PLATES = set()
frame_count = 0

# -----------------------------
# CAMERA FUNCTIONS
# -----------------------------
def test_camera_connection(url, timeout=3):
    """Test camera connection quickly"""
    print(f"🔍 Testing: {url}")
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
            h, w = frame.shape[:2]
            print(f"✅ SUCCESS: {w}x{h}")
            return True, (w, h)
        else:
            print(f"❌ FAILED")
            return False, None
    except Exception as e:
        print(f"❌ ERROR: {str(e)}")
        return False, None

def connect_to_camera():
    """Connect to the first working camera"""
    if USE_IP_CAMERA:
        print("🌐 Searching for IP cameras...")
        for i, url in enumerate(IP_CAMERA_URLS[:3]):  # Test first 3 only
            success, resolution = test_camera_connection(url, timeout=2)
            if success:
                print(f"✅ Connected to camera {i+1}")
                return url
            time.sleep(0.5)
        
        print("❌ No IP cameras found, using video file")
        return VIDEO_PATH
    else:
        print("📁 Using video file")
        return VIDEO_PATH

def setup_video_capture(source):
    """Setup video capture"""
    print(f"🎥 Setting up: {source}")
    
    cap = cv2.VideoCapture(source)
    
    if source.startswith(('rtsp://', 'http://')):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            cap.set(cv2.CAP_PROP_TIMEOUT, 5000)
        except:
            pass
    
    if not cap.isOpened():
        raise Exception(f"Failed to open: {source}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps <= 0 or fps > 60:
        fps = 25
    
    print(f"📊 {fps} FPS, {width}x{height}")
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
            print(f"✅ Loaded {len(AUTHORIZED_PLATES)} authorized plates")
        else:
            sample_plates = ["MH12AB1234", "MH14CD5678", "DL08EF9012"]
            with open(AUTHORIZED_PLATES_FILE, 'w') as f:
                f.write('\n'.join(sample_plates))
            AUTHORIZED_PLATES = set(sample_plates)
            print(f"ℹ️ Created sample file with {len(sample_plates)} plates")
    except Exception as e:
        print(f"⚠️ Error loading plates: {e}")
        AUTHORIZED_PLATES = set()

# -----------------------------
# MAIN PROCESSING
# -----------------------------
def main():
    print("🚗 ANPR Simple Live Feed System")
    print("="*50)
    print(f"IP Camera Mode: {'ENABLED' if USE_IP_CAMERA else 'DISABLED'}")
    print(f"Camera URLs: {len(IP_CAMERA_URLS)}")
    print("="*50)
    
    try:
        # Load model and plates
        print("🤖 Loading YOLO model...")
        model = YOLO(MODEL_PATH)
        load_authorized_plates()
        
        # Connect to camera
        video_source = connect_to_camera()
        cap, fps, width, height = setup_video_capture(video_source)
        
        print("\n🎬 Starting live feed...")
        print("Press 'q' to quit, 's' to save frame, 'r' to reconnect")
        print("-" * 50)
        
        global frame_count
        frame_count = 0
        start_time = time.time()
        detection_count = 0
        
        # Create window
        cv2.namedWindow('ANPR Live Feed', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('ANPR Live Feed', 1000, 600)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                if video_source.startswith(('rtsp://', 'http://')):
                    print("⚠️ Stream lost, attempting reconnection...")
                    cap.release()
                    time.sleep(1)
                    try:
                        cap, fps, width, height = setup_video_capture(video_source)
                        continue
                    except:
                        print("❌ Reconnection failed")
                        break
                else:
                    print("📹 End of video")
                    break
            
            frame_count += 1
            
            # YOLO detection
            try:
                results = model(frame, verbose=False)
                detections = []
                
                for result in results:
                    for box in result.boxes:
                        confidence = box.conf[0].item()
                        if confidence > 0.5:  # Only show high confidence detections
                            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                            x1, y1, x2, y2 = max(0,x1), max(0,y1), min(width,x2), min(height,y2)
                            
                            if x2 > x1 and y2 > y1:
                                detections.append([x1, y1, x2, y2, confidence])
                
                detection_count += len(detections)
                
                # Draw detections
                for i, (x1, y1, x2, y2, conf) in enumerate(detections):
                    # Green box for license plate
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    
                    # Label
                    label = f"License Plate {i+1}: {conf:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    cv2.rectangle(frame, (x1, y1-35), (x1 + label_size[0] + 10, y1), (0, 255, 0), -1)
                    cv2.putText(frame, label, (x1+5, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
            except Exception as e:
                print(f"⚠️ Detection error: {e}")
                detections = []
            
            # Add info overlay
            info_y = 30
            cv2.putText(frame, f"Frame: {frame_count}", (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Detections: {len(detections) if 'detections' in locals() else 0}", (10, info_y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # FPS calculation
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = 30 / elapsed if elapsed > 0 else 0
                start_time = time.time()
                cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, info_y+60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, timestamp, (10, height-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Camera info
            source_info = "IP Camera" if video_source.startswith(('rtsp://', 'http://')) else "Video File"
            cv2.putText(frame, f"Source: {source_info}", (width-200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('ANPR Live Feed', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("🛑 User quit")
                break
            elif key == ord('s'):
                save_name = f"frame_{frame_count}_{datetime.now().strftime('%H%M%S')}.jpg"
                cv2.imwrite(save_name, frame)
                print(f"💾 Saved: {save_name}")
            elif key == ord('r'):
                print("🔄 Reconnecting...")
                cap.release()
                time.sleep(1)
                video_source = connect_to_camera()
                cap, fps, width, height = setup_video_capture(video_source)
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Summary
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        print(f"\n📊 SESSION SUMMARY")
        print(f"Total frames: {frame_count}")
        print(f"Total detections: {detection_count}")
        print(f"Average FPS: {avg_fps:.1f}")
        print(f"Total time: {total_time:.1f}s")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✅ ANPR System shutdown complete!")

if __name__ == "__main__":
    main()