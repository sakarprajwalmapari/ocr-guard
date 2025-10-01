#!/usr/bin/env python3
"""
ANPR Live Feed System - Maximum Performance Version
Optimized to achieve 30+ FPS on CPU with bare minimum processing
"""

import cv2
import os
import time
import socket
import numpy as np
from collections import deque

try:
    from ultralytics import YOLO
    print("✅ YOLO loaded successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    exit(1)

# -----------------------------
# MAXIMUM PERFORMANCE CONFIG
# -----------------------------
USE_IP_CAMERA = True
VIDEO_PATH = "bikes.mp4"
MODEL_PATH = "best.pt"

# Extreme performance settings
YOLO_DETECTION_INTERVAL = 20  # Process YOLO every 20th frame only
DISPLAY_INTERVAL = 1  # Show every frame
TINY_PROCESSING_SIZE = (416, 234)  # Tiny processing resolution
DISPLAY_SIZE = (800, 450)  # Smaller display for better performance
MAX_DETECTIONS = 1  # Only 1 detection per frame

# Minimal global state
stats = {'frames': 0, 'fps': 0.0, 'detections': 0}
last_detections = []  # Store last valid detections to show between processing
fps_history = deque(maxlen=10)  # Rolling FPS average

# -----------------------------
# MINIMAL CAMERA SETUP
# -----------------------------
def get_jetson_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except:
        return "192.168.1.100"

IP_CAMERA_URLS = [
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/102",  # Sub stream (lower quality, faster)
    "rtsp://admin:Sakar%24%4012@192.168.1.45:554/Streaming/Channels/101",
    "http://localhost:8080/video.mjpg"
]

def connect_to_camera():
    """Ultra-quick camera connection"""
    if USE_IP_CAMERA:
        for i, url in enumerate(IP_CAMERA_URLS[:2]):
            try:
                cap = cv2.VideoCapture(url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, _ = cap.read()
                if ret:
                    print(f"✅ Camera {i+1} connected")
                    cap.release()
                    return url
                cap.release()
            except:
                continue
        return VIDEO_PATH
    return VIDEO_PATH

def setup_optimized_capture(source):
    """Maximum speed video capture setup"""
    cap = cv2.VideoCapture(source)
    
    # Ultra-aggressive settings
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Force smaller resolution for IP cameras
    if source.startswith(('rtsp://', 'http://')):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    
    if not cap.isOpened():
        raise Exception("Camera failed")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"📊 Resolution: {width}x{height}")
    
    return cap, width, height

# -----------------------------
# ULTRA-MINIMAL PROCESSING
# -----------------------------
def process_detection(frame, model):
    """Bare minimum detection processing"""
    try:
        # Resize to tiny resolution
        tiny_frame = cv2.resize(frame, TINY_PROCESSING_SIZE)
        
        # Ultra-fast YOLO inference
        results = model(tiny_frame, verbose=False, imgsz=320, conf=0.8, max_det=MAX_DETECTIONS)
        
        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes[:MAX_DETECTIONS]:  # Limit to max detections
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    detections.append([x1, y1, x2, y2, conf])
        
        return detections
    except:
        return []

def draw_fast_overlay(frame, frame_count, current_fps, detections, width, height):
    """Ultra-fast overlay drawing"""
    # Scale detections to display size
    scale_x = width / TINY_PROCESSING_SIZE[0]
    scale_y = height / TINY_PROCESSING_SIZE[1]
    
    # Draw detection boxes
    for det in detections:
        x1, y1, x2, y2, conf = det
        x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
        y1, y2 = int(y1 * scale_y), int(y2 * scale_y)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Minimal info - only every 10th frame to save processing
    if frame_count % 10 == 0:
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if detections:
            cv2.putText(frame, f"Detected: {len(detections)}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

# -----------------------------
# MAXIMUM PERFORMANCE MAIN LOOP
# -----------------------------
def main():
    print("🚗 ANPR MAXIMUM PERFORMANCE System")
    print("="*45)
    print(f"Target: 30+ FPS | Processing: {TINY_PROCESSING_SIZE}")
    print(f"Display: {DISPLAY_SIZE} | Detection Interval: {YOLO_DETECTION_INTERVAL}")
    print("="*45)
    
    try:
        # Load model with maximum speed settings
        print("🤖 Loading speed-optimized YOLO...")
        model = YOLO(MODEL_PATH)
        model.overrides.update({
            'verbose': False,
            'save': False,
            'show': False,
            'plots': False
        })
        
        # Setup camera
        video_source = connect_to_camera()
        cap, orig_width, orig_height = setup_optimized_capture(video_source)
        
        # Performance tracking
        frame_count = 0
        detection_count = 0
        start_time = time.time()
        fps_start = time.time()
        fps_frame_count = 0
        last_detections = []  # Initialize cached detections
        
        # Create minimal window
        cv2.namedWindow('ANPR MAX SPEED', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('ANPR MAX SPEED', DISPLAY_SIZE[0], DISPLAY_SIZE[1])
        
        print("🚀 MAXIMUM SPEED MODE - Starting...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Resize frame immediately to display size for consistent performance
            frame = cv2.resize(frame, DISPLAY_SIZE)
            
            # Detection processing (very infrequent)
            current_detections = last_detections  # Use cached detections
            
            if frame_count % YOLO_DETECTION_INTERVAL == 0:
                new_detections = process_detection(frame, model)
                if new_detections:  # Only update if we got new detections
                    last_detections = new_detections
                    current_detections = new_detections
                    detection_count += len(new_detections)
            
            # Calculate FPS every 30 frames
            fps_frame_count += 1
            if fps_frame_count >= 30:
                elapsed = time.time() - fps_start
                current_fps = fps_frame_count / elapsed if elapsed > 0 else 0
                fps_history.append(current_fps)
                stats['fps'] = sum(fps_history) / len(fps_history)  # Rolling average
                fps_frame_count = 0
                fps_start = time.time()
            
            # Draw minimal overlay
            draw_fast_overlay(frame, frame_count, stats['fps'], current_detections, 
                            DISPLAY_SIZE[0], DISPLAY_SIZE[1])
            
            # Show frame (this is the bottleneck)
            cv2.imshow('ANPR MAX SPEED', frame)
            
            # Minimal key handling
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final performance report
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\n📊 MAXIMUM PERFORMANCE RESULTS")
        print("="*40)
        print(f"Total frames processed: {frame_count}")
        print(f"Total detections: {detection_count}")
        print(f"Average FPS: {avg_fps:.1f}")
        print(f"Peak FPS: {max(fps_history) if fps_history else 0:.1f}")
        print(f"Total runtime: {total_time:.1f}s")
        print(f"Detection efficiency: {detection_count/max(1, frame_count//YOLO_DETECTION_INTERVAL):.1f} per processed frame")
        
        # Performance evaluation
        if avg_fps >= 30:
            print("🎉 EXCELLENT: Achieved 30+ FPS target!")
        elif avg_fps >= 25:
            print("✅ VERY GOOD: Close to 30 FPS target")
        elif avg_fps >= 20:
            print("✅ GOOD: Decent performance")
        else:
            print("⚠️ NEEDS MORE OPTIMIZATION")
        
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✅ Maximum Performance Test Complete!")

if __name__ == "__main__":
    main()