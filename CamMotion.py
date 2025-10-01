import cv2
import numpy as np

class MotionDetector:
    def __init__(self, motion_sensitivity=0.02):
        self.previous_frame = None
        self.motion_sensitivity = motion_sensitivity


    def detect_motion(self, current_frame):
        """
        Detect motion between consecutive frames using frame difference
        
        Args:
            current_frame: Current OpenCV frame
            
        Returns:
            bool: True if motion detected, False if stationary
        """
        try:
            # Convert to grayscale for motion detection
            gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            gray_current = cv2.GaussianBlur(gray_current, (21, 21), 0)
            
            # If this is the first frame, store it and return no motion
            if self.previous_frame is None:
                self.previous_frame = gray_current
                return False
            
            # Compute the absolute difference between frames
            frame_diff = cv2.absdiff(self.previous_frame, gray_current)
            
            # Apply threshold to get binary image
            thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            # Calculate the percentage of changed pixels
            total_pixels = thresh.shape[0] * thresh.shape[1]
            changed_pixels = cv2.countNonZero(thresh)
            motion_percentage = changed_pixels / total_pixels
            
            # Update previous frame
            self.previous_frame = gray_current
            
            # Determine if motion is detected based on threshold
            motion_detected = motion_percentage > self.motion_sensitivity
            
            return motion_detected
            
        except Exception as e:
            print(f"Error in motion detection: {e}")
            return True  # Assume motion on error to be safe
    


if __name__ == "__main__":
    video_path = "/home/sr0012/NishaPCTransfer/Nisha/Projects/NoPlateOCR/OCRCode/bikes.mp4"
    cap = cv2.VideoCapture(video_path)
    detector = MotionDetector(motion_sensitivity=0.02)
    
    frame_count = 0  # Initialize frame counter

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1  # Increment frame counter

        motion = detector.detect_motion(frame)
        if motion:
            print(f"Frame {frame_count}: Motion Detected")
        else:
            print(f"Frame {frame_count}: No Motion")

        cv2.imshow('Frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()