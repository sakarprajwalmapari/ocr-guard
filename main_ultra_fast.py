#!/usr/bin/env python3
"""
ANPR Live Feed System - Ultra High Performance Version
Optimized for 30+ FPS on CPU with minimal processing overhead
"""

import cv2
import os
import time
import socket
import threading
from datetime import datetime
from collections import deque
import queue

try:
    from ultralytics import YOLO
    print("✅ YOLO loaded successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    exit(1)

# -----------------------------
# HIGH PERFORMANCE CONFIG
# -----------------------------
USE_IP_CAMERA = True
VIDEO_PATH = "bikes.mp4"
MODEL_PATH = "best.pt"

# Ultra performance settings
YOLO_DETECTION_INTERVAL = 15  # Process YOLO every 15th frame
DISPLAY_SKIP = 1  # Show every frame (no skipping for smoothness)
MAX_DETECTIONS = 2  # Maximum detections to process per frame
PROCESSING_RESOLUTION = (640, 360)  # Very small processing resolution
DISPLAY_RESOLUTION = (960, 540)  # Medium display resolution

# Threading
USE_THREADING = True
FRAME_BUFFER_SIZE = 3

# Global variables
AUTHORIZED_PLATES = {"MH12AB1234", "MH14CD5678", "DL08EF9012", "KA01AB1234", "TN09XY5678"}
stats = {
    'frames': 0,
    'fps': 0.0,
    'detections': 0
}

# Frame queue for threading
frame_queue = queue.Queue(maxsize=FRAME_BUFFER_SIZE) if USE_THREADING else None
detection_results = {}

# -----------------------------
# OPTIMIZED CAMERA FUNCTIONS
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
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/101",
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/102", 
    "http://localhost:8080/video.mjpg"
]

def connect_to_camera():
    """Quick camera connection"""
    if USE_IP_CAMERA:
        print("🌐 Connecting to IP camera...")
        for i, url in enumerate(IP_CAMERA_URLS[:2]):  # Try only first 2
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
                pass
        print("❌ Using video file")
        return VIDEO_PATH
    else:
        return VIDEO_PATH

def setup_video_capture(source):
    """Ultra-optimized video capture"""
    cap = cv2.VideoCapture(source)
    
    # Aggressive optimization
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if source.startswith(('rtsp://', 'http://')):
        # Force resolution for IP cameras
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        raise Exception(f"Failed to open: {source}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    
    print(f"📊 Video: {width}x{height} @ {fps:.1f} FPS")
    return cap, fps, width, height

# -----------------------------
# DETECTION THREAD (if enabled)
# -----------------------------
def detection_worker(model):
    """Background detection processing"""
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
            
            frame_id, small_frame = frame_data
            frame_count += 1
            
            # Process detection every N frames
            if frame_count % YOLO_DETECTION_INTERVAL != 0:
                continue
            
            # YOLO detection on small frame
            results = model(small_frame, verbose=False, imgsz=320)  # Very small
            
            detections = []
            count = 0
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    if count >= MAX_DETECTIONS:
                        break
                    conf = box.conf[0].item()
                    if conf > 0.8:  # Very high confidence only
                        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                        detections.append([x1, y1, x2, y2, conf])
                        count += 1
            
            # Store results with frame ID
            detection_results[frame_id] = detections
            
            # Cleanup old results
            if len(detection_results) > 10:
                oldest_key = min(detection_results.keys())
                del detection_results[oldest_key]
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Detection thread error: {e}")

# -----------------------------
# ULTRA-FAST DRAWING
# -----------------------------
def draw_minimal_overlay(frame, frame_count, fps, width, height):
    """Minimal overlay for maximum performance"""
    # Only essential info
    cv2.putText(frame, f"Frame: {frame_count}", (10, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    cv2.putText(frame, f"Detections: {stats['detections']}", (10, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    
    # Simple controls
    cv2.putText(frame, "Q=Quit | S=Save", (width-150, height-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

def draw_detections(frame, detections, scale_x, scale_y):
    """Draw detection boxes with scaling"""
    for det in detections:
        x1, y1, x2, y2, conf = det
        # Scale coordinates back to display resolution
        x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
        y1, y2 = int(y1 * scale_y), int(y2 * scale_y)
        
        # Simple green box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Plate: {conf:.2f}", (x1, y1-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

# -----------------------------
# MAIN HIGH PERFORMANCE LOOP
# -----------------------------
def main():
    print("🚗 ANPR Ultra High Performance System")
    print("="*50)
    print(f"Target: 30+ FPS | Threading: {'ON' if USE_THREADING else 'OFF'}")
    print(f"Processing: {PROCESSING_RESOLUTION} | Display: {DISPLAY_RESOLUTION}")
    print("="*50)
    
    try:
        # Load model with optimizations
        print("🤖 Loading optimized YOLO model...")
        model = YOLO(MODEL_PATH)
        model.overrides['verbose'] = False
        model.overrides['save'] = False
        
        # Connect and setup
        video_source = connect_to_camera()
        cap, fps, width, height = setup_video_capture(video_source)
        
        # Calculate scaling factors
        scale_x = width / PROCESSING_RESOLUTION[0]
        scale_y = height / PROCESSING_RESOLUTION[1]
        
        # Start detection thread if enabled
        detection_thread = None
        if USE_THREADING:
            detection_thread = threading.Thread(target=detection_worker, args=(model,), daemon=True)
            detection_thread.start()
            print("✅ Detection thread started")
        
        # Main variables
        frame_count = 0
        start_time = time.time()
        fps_counter = 0
        fps_timer = time.time()
        
        # Create optimized window
        cv2.namedWindow('ANPR Ultra Fast', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('ANPR Ultra Fast', DISPLAY_RESOLUTION[0], DISPLAY_RESOLUTION[1])
        
        print("✅ Ultra-fast processing started - targeting 30+ FPS...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("📹 Stream ended or lost")
                break
            
            frame_count += 1
            stats['frames'] = frame_count
            
            # Resize frame to display resolution for consistent performance
            if frame.shape[:2] != (DISPLAY_RESOLUTION[1], DISPLAY_RESOLUTION[0]):
                frame = cv2.resize(frame, DISPLAY_RESOLUTION)
            
            # Create small frame for processing
            small_frame = cv2.resize(frame, PROCESSING_RESOLUTION)
            
            # Handle detections
            detections = []
            
            if USE_THREADING:
                # Add frame to processing queue (non-blocking)
                if not frame_queue.full():
                    frame_queue.put((frame_count, small_frame), block=False)
                
                # Get latest detection results
                if frame_count in detection_results:
                    detections = detection_results[frame_count]
                    stats['detections'] += len(detections)
                
            else:
                # Direct processing (every N frames)
                if frame_count % YOLO_DETECTION_INTERVAL == 0:
                    try:
                        results = model(small_frame, verbose=False, imgsz=320)
                        count = 0
                        for result in results:
                            if result.boxes is None:
                                continue
                            for box in result.boxes:
                                if count >= MAX_DETECTIONS:
                                    break
                                conf = box.conf[0].item()
                                if conf > 0.8:
                                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                                    detections.append([x1, y1, x2, y2, conf])
                                    count += 1
                        stats['detections'] += len(detections)
                    except Exception as e:
                        pass  # Silent error handling for speed
            
            # Draw detections if any
            if detections:
                draw_detections(frame, detections, scale_x, scale_y)
            
            # Calculate FPS every 30 frames
            fps_counter += 1
            if fps_counter >= 30:
                elapsed = time.time() - fps_timer
                current_fps = fps_counter / elapsed if elapsed > 0 else 0
                stats['fps'] = current_fps
                fps_counter = 0
                fps_timer = time.time()
            
            # Minimal overlay (every 5th frame to save processing)
            if frame_count % 5 == 0:
                draw_minimal_overlay(frame, frame_count, stats['fps'], 
                                   DISPLAY_RESOLUTION[0], DISPLAY_RESOLUTION[1])
            
            # Show frame
            cv2.imshow('ANPR Ultra Fast', frame)
            
            # Handle keys (minimal processing)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("🛑 User quit")
                break
            elif key == ord('s'):
                cv2.imwrite(f"capture_{frame_count}.jpg", frame)
                print(f"💾 Saved frame {frame_count}")
        
        # Cleanup
        if USE_THREADING and detection_thread:
            frame_queue.put(None)  # Shutdown signal
            detection_thread.join(timeout=2)
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\n📊 ULTRA PERFORMANCE SUMMARY")
        print("="*40)
        print(f"Total frames: {frame_count}")
        print(f"Total detections: {stats['detections']}")
        print(f"Average FPS: {avg_fps:.1f}")
        print(f"Peak FPS: {stats['fps']:.1f}")
        print(f"Runtime: {total_time:.1f}s")
        print(f"Threading: {'ENABLED' if USE_THREADING else 'DISABLED'}")
        
        if avg_fps >= 30:
            print("🎉 SUCCESS: Achieved 30+ FPS target!")
        elif avg_fps >= 20:
            print("✅ GOOD: Near target performance")
        else:
            print("⚠️ NEEDS OPTIMIZATION: Below target")
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    
    print("\n✅ Ultra Performance System Complete!")

if __name__ == "__main__":
    main()