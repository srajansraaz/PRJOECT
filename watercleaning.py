from flask import Flask, render_template, Response, jsonify
import cv2
import os
import threading
import queue
import time
import numpy as np
from ultralytics import YOLO
import collections
import torch
import requests
import json

app = Flask(__name__)

# Check for CUDA availability
CUDA_AVAILABLE = torch.cuda.is_available()
if CUDA_AVAILABLE:
    print(f"CUDA available: Using GPU {torch.cuda.get_device_name(0)}")
else:
    print("CUDA not available: Using CPU")

# Global variables
frame_queue = queue.Queue(maxsize=2)
status_queue = queue.Queue(maxsize=2)
stop_event = threading.Event()

# V380 Pro Camera Credentials
USERNAME = "admin"
PASSWORD = "nRrA9JNw"
CAMERA_IP = "10.21.187.126"

# Firebase Configuration - NO SERVICE ACCOUNT NEEDED!
FIREBASE_DATABASE_URL = "https://v2v-communication-d46c6-default-rtdb.firebaseio.com"

# Performance settings - OPTIMIZED FOR FAST DETECTION
PROCESS_EVERY_N_FRAMES = 2  
RESIZE_FACTOR = 0.7  
VISUALIZATION_ENABLED = True
DETECTION_CONFIDENCE_THRESHOLD = 0.25 
DETECTION_HISTORY_SIZE = 5  # Increased for better tracking

# EXPANDED WASTE-SPECIFIC CLASSES FILTER - INCLUDING PLASTIC BAGS AND MORE WASTE
WASTE_CLASSES = {
    # Original items
    39: 'bottle',
    40: 'wine glass',
    41: 'cup',
    42: 'fork',
    43: 'knife',
    44: 'spoon',
    45: 'bowl',
    46: 'banana',
    47: 'apple',
    48: 'sandwich',
    49: 'orange',
    50: 'broccoli',
    51: 'carrot',
    52: 'hot dog',
    53: 'pizza',
    54: 'donut',
    55: 'cake',
    73: 'book',
    76: 'keyboard',
    77: 'cell phone',
    # Additional waste items
    56: 'chair',
    57: 'couch',
    58: 'potted plant',
    59: 'bed',
    60: 'dining table',
    61: 'toilet',
    62: 'tv',
    63: 'laptop',
    64: 'mouse',
    65: 'remote',
    66: 'keyboard',
    67: 'cell phone',
    70: 'toothbrush',
    72: 'clock',
    74: 'vase',
    75: 'scissors',
    78: 'microwave',
    79: 'oven',
    80: 'toaster',
    81: 'sink',
    82: 'refrigerator',
    84: 'book',
    85: 'clock',
    86: 'vase',
    87: 'scissors',
    88: 'teddy bear',
    89: 'hair drier',
    90: 'toothbrush'
}

WASTE_CLASS_IDS = list(WASTE_CLASSES.keys())

# Global state variables
detected_objects = []
active_detections = {}  # NEW: Track multiple objects actively
last_detection_time = 0
detection_history = collections.deque(maxlen=DETECTION_HISTORY_SIZE)
stabilized_fps = 0
current_direction = None
bin_status = "Empty"
ultrasonic_value = 0
firebase_connected = False

# Object tracking variables - NEW
object_trackers = {}  # Store tracked objects with IDs
next_object_id = 0
TRACKING_TIMEOUT = 3.0  # Remove tracked objects after 3 seconds of no detection

# Battery monitoring variables
battery_percentage = 0
current_value = 0
voltage_value = 0
battery_history = collections.deque(maxlen=20)
voltage_history = collections.deque(maxlen=20)
current_history = collections.deque(maxlen=20)

# Connection settings
CONNECTION_TIMEOUT = 10
READ_TIMEOUT = 3
MAX_CONSECUTIVE_FAILURES = 10
RECONNECT_DELAY = 1.0

# Firebase REST API Functions (NO SERVICE ACCOUNT NEEDED!)
def send_to_firebase_rest(path, value):
    """Send data to Firebase using REST API - No credentials needed!"""
    global firebase_connected
    try:
        url = f"{FIREBASE_DATABASE_URL}/{path}.json"
        response = requests.put(url, json=value, timeout=2)
        
        if response.status_code == 200:
            firebase_connected = True
            return True
        else:
            print(f"Firebase error: {response.status_code}")
            firebase_connected = False
            return False
    except Exception as e:
        print(f"Firebase send error: {e}")
        firebase_connected = False
        return False

def get_from_firebase_rest(path):
    """Get data from Firebase using REST API - No credentials needed!"""
    global firebase_connected
    try:
        url = f"{FIREBASE_DATABASE_URL}/{path}.json"
        response = requests.get(url, timeout=2)
        
        if response.status_code == 200:
            firebase_connected = True
            return response.json()
        else:
            firebase_connected = False
            return None
    except Exception as e:
        print(f"Firebase get error: {e}")
        firebase_connected = False
        return None

def send_direction_to_firebase(direction):
    """Send movement direction to Firebase"""
    success = send_to_firebase_rest("Water_Cleaing_Robot/Direction", direction)
    if success:
        print(f"📤 Firebase: Direction = {direction}")
    return success

def monitor_ultrasonic():
    """Monitor ultrasonic sensor value from Firebase"""
    global ultrasonic_value, bin_status
    
    while not stop_event.is_set():
        try:
            value = get_from_firebase_rest("Water_Cleaing_Robot/Ultrasonic")
            
            if value is not None:
                ultrasonic_value = int(value) if isinstance(value, (int, float)) else 0
                
                # Check if bin is full
                if ultrasonic_value == 1:
                    bin_status = "Bin is Full"
                    print("⚠️ BIN IS FULL!")
                else:
                    bin_status = "Empty"
            
            time.sleep(1)
        except Exception as e:
            print(f"Error monitoring ultrasonic: {e}")
            time.sleep(2)

def monitor_battery_data():
    """Monitor battery, current, and voltage from Firebase"""
    global battery_percentage, current_value, voltage_value
    global battery_history, voltage_history, current_history
    
    while not stop_event.is_set():
        try:
            battery = get_from_firebase_rest("Water_Cleaing_Robot/Battery")
            current = get_from_firebase_rest("Water_Cleaing_Robot/Current")
            voltage = get_from_firebase_rest("Water_Cleaing_Robot/Voltage")
            
            if battery is not None:
                battery_percentage = float(battery)
                battery_history.append(battery_percentage)
                if len(battery_history) > 20:
                    battery_history.popleft()
            
            if current is not None:
                current_value = float(current)
                current_history.append(current_value)
                if len(current_history) > 20:
                    current_history.popleft()
            
            if voltage is not None:
                voltage_value = float(voltage)
                voltage_history.append(voltage_value)
                if len(voltage_history) > 20:
                    voltage_history.popleft()
            
            time.sleep(2)
        except Exception as e:
            print(f"Error monitoring battery data: {e}")
            time.sleep(3)

def calculate_iou(box1, box2):
    """Calculate Intersection over Union for tracking"""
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

def track_objects(current_detections, current_time):
    """Track multiple objects across frames with movement detection"""
    global object_trackers, next_object_id
    
    # Remove old tracked objects
    objects_to_remove = []
    for obj_id, tracker in object_trackers.items():
        if current_time - tracker['last_seen'] > TRACKING_TIMEOUT:
            objects_to_remove.append(obj_id)
    
    for obj_id in objects_to_remove:
        del object_trackers[obj_id]
    
    # Match current detections to tracked objects
    matched_detections = set()
    
    for detection in current_detections:
        best_match_id = None
        best_iou = 0.3  # Minimum IOU threshold
        
        for obj_id, tracker in object_trackers.items():
            iou = calculate_iou(detection['bbox'], tracker['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_match_id = obj_id
        
        if best_match_id is not None:
            # Update existing tracker
            tracker = object_trackers[best_match_id]
            
            # Calculate movement
            old_center = tracker['center']
            new_center = detection['center']
            movement_x = new_center[0] - old_center[0]
            movement_y = new_center[1] - old_center[1]
            movement_distance = np.sqrt(movement_x**2 + movement_y**2)
            
            # Update tracker
            tracker['bbox'] = detection['bbox']
            tracker['center'] = new_center
            tracker['last_seen'] = current_time
            tracker['class'] = detection['class']
            tracker['confidence'] = detection['confidence']
            tracker['movement_distance'] = movement_distance
            tracker['is_moving'] = movement_distance > 5  # Threshold for movement
            tracker['movement_history'].append(movement_distance)
            
            if len(tracker['movement_history']) > 10:
                tracker['movement_history'].pop(0)
            
            detection['tracker_id'] = best_match_id
            matched_detections.add(best_match_id)
        else:
            # Create new tracker
            tracker_id = next_object_id
            next_object_id += 1
            
            object_trackers[tracker_id] = {
                'id': tracker_id,
                'bbox': detection['bbox'],
                'center': detection['center'],
                'class': detection['class'],
                'confidence': detection['confidence'],
                'last_seen': current_time,
                'first_seen': current_time,
                'movement_distance': 0,
                'is_moving': False,
                'movement_history': []
            }
            
            detection['tracker_id'] = tracker_id
    
    return current_detections

def get_v380_stream_urls():
    """Generate V380 Pro RTSP stream URLs"""
    urls = []
    
    if USERNAME and PASSWORD:
        auth = f"{USERNAME}:{PASSWORD}@"
    elif USERNAME:
        auth = f"{USERNAME}@"
    else:
        auth = ""
    
    urls.append(f"rtsp://{auth}{CAMERA_IP}:554/11")
    urls.append(f"rtsp://{auth}{CAMERA_IP}:554/live/ch00_1")
    urls.append(f"rtsp://{auth}{CAMERA_IP}:554/live/ch00_0")
    urls.append(f"rtsp://{auth}{CAMERA_IP}:5544/11")
    
    return urls

def setup_capture(url, use_tcp=False):
    """Setup VideoCapture with optimized settings"""
    
    if 'OPENCV_FFMPEG_CAPTURE_OPTIONS' in os.environ:
        del os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']
    if 'OPENCV_FFMPEG_TRANSPORT_OPTION' in os.environ:
        del os.environ['OPENCV_FFMPEG_TRANSPORT_OPTION']
    
    if use_tcp:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;10000000|stimeout;5000000"
    else:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|timeout;10000000|stimeout;5000000"
    
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 25)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'H264'))
    
    return cap

def connect_to_camera(urls, use_tcp=False):
    """Try to connect to camera"""
    
    for url in urls:
        display_url = url.replace(PASSWORD, "****") if PASSWORD else url
        print(f"Trying: {display_url}")
        
        try:
            cap = setup_capture(url, use_tcp)
            
            start_time = time.time()
            while time.time() - start_time < CONNECTION_TIMEOUT:
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"✓ Connected!")
                        for _ in range(3):
                            cap.grab()
                        return url, cap
                    else:
                        time.sleep(0.5)
                else:
                    time.sleep(0.5)
            
            print(f"✗ Timeout")
            cap.release()
            
        except Exception as e:
            print(f"✗ Error: {str(e)[:50]}")
            continue
    
    return None, None

class RobustVideoStream:
    """Video stream with automatic reconnection"""
    
    def __init__(self, urls):
        self.urls = urls
        self.current_url = None
        self.cap = None
        self.frame = None
        self.ret = False
        self.stopped = False
        self.lock = threading.Lock()
        self.last_frame_time = time.time()
        self.consecutive_failures = 0
        self.use_tcp = False
        
    def start(self):
        self.current_url, self.cap = connect_to_camera(self.urls, self.use_tcp)
        if self.current_url:
            threading.Thread(target=self.update, daemon=True).start()
        return self
    
    def update(self):
        while not self.stopped:
            if not self.cap or not self.cap.isOpened():
                self.reconnect()
                continue
            
            try:
                grabbed = self.cap.grab()
                
                if grabbed:
                    ret, frame = self.cap.retrieve()
                    
                    if ret and frame is not None:
                        with self.lock:
                            self.ret = True
                            self.frame = frame
                            self.last_frame_time = time.time()
                            self.consecutive_failures = 0
                    else:
                        self.consecutive_failures += 1
                else:
                    self.consecutive_failures += 1
                
                if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"⚠ Too many failures. Reconnecting...")
                    self.reconnect()
                    
            except Exception as e:
                print(f"⚠ Stream error: {str(e)[:50]}")
                self.consecutive_failures += 1
                if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    self.reconnect()
    
    def reconnect(self):
        print("🔄 Reconnecting...")
        
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        
        time.sleep(RECONNECT_DELAY)
        
        self.use_tcp = False
        self.current_url, self.cap = connect_to_camera(self.urls, self.use_tcp)
        
        if not self.current_url:
            self.use_tcp = True
            self.current_url, self.cap = connect_to_camera(self.urls, self.use_tcp)
        
        if self.current_url:
            self.consecutive_failures = 0
            print("✓ Reconnected")
        else:
            time.sleep(RECONNECT_DELAY)
    
    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None
    
    def is_alive(self):
        return (time.time() - self.last_frame_time) < READ_TIMEOUT
    
    def stop(self):
        self.stopped = True
        if self.cap:
            try:
                self.cap.release()
            except:
                pass

def process_frames(urls, model):
    global detected_objects, last_detection_time, stabilized_fps, current_direction
    global active_detections
    
    if CUDA_AVAILABLE:
        torch.cuda.set_device(0)
    
    video_stream = RobustVideoStream(urls).start()
    
    if not video_stream.current_url:
        print("✗ Failed to connect")
        stop_event.set()
        return
    
    print("✓ Frame processing started")
    
    frame_count = 0
    fps_history = collections.deque(maxlen=5)
    last_fps_time = time.time()
    last_frame = None
    last_command_time = 0
    command_cooldown = 0.5  # Reduced from 1.0 for faster response
    
    while not stop_event.is_set():
        ret, frame = video_stream.read()
        
        if not ret or frame is None:
            if last_frame is not None and frame_count % 10 == 0:
                try:
                    while not frame_queue.empty():
                        frame_queue.get_nowait()
                    
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                    _, buffer = cv2.imencode('.jpg', last_frame, encode_param)
                    frame_queue.put(buffer.tobytes(), block=False)
                except:
                    pass
            
            time.sleep(0.01)
            continue
        
        last_frame = frame.copy()
        frame_count += 1
        current_time = time.time()
        
        # Calculate FPS
        if current_time - last_fps_time >= 0.5:
            current_fps = frame_count / (current_time - last_fps_time)
            fps_history.append(current_fps)
            fps = sum(fps_history) / len(fps_history)
            stabilized_fps = round(fps, 1)
            frame_count = 0
            last_fps_time = current_time
        
        # Process more frames now (every 2nd frame instead of every 5th)
        if frame_count % PROCESS_EVERY_N_FRAMES != 0:
            continue
        
        # Resize for detection
        if RESIZE_FACTOR != 1.0:
            h, w = frame.shape[:2]
            detection_frame = cv2.resize(frame, (int(w * RESIZE_FACTOR), int(h * RESIZE_FACTOR)))
        else:
            detection_frame = frame
        
        # YOLO detection - WASTE CLASSES ONLY - INCREASED MAX DETECTIONS
        try:
            if CUDA_AVAILABLE:
                with torch.cuda.device(0):
                    results = model(
                        detection_frame,
                        conf=DETECTION_CONFIDENCE_THRESHOLD,
                        iou=0.45,
                        max_det=30,  # INCREASED from 5 to 30 for multiple objects
                        verbose=False,
                        half=True,
                        classes=WASTE_CLASS_IDS
                    )[0]
            else:
                results = model(
                    detection_frame,
                    conf=DETECTION_CONFIDENCE_THRESHOLD,
                    iou=0.45,
                    max_det=30,  # INCREASED from 5 to 30 for multiple objects
                    verbose=False,
                    classes=WASTE_CLASS_IDS
                )[0]
        except Exception as e:
            print(f"Detection error: {e}")
            continue
        
        # Process ALL detections (not just the first one)
        direction_command = None
        current_detections_list = []
        
        if len(results.boxes) > 0:
            if current_time - last_detection_time > 5.0:
                detected_objects = []
            
            last_detection_time = current_time
            frame_width = detection_frame.shape[1]
            frame_height = detection_frame.shape[0]
            frame_area = frame_width * frame_height
            
            # Process ALL detected objects
            all_positions = []
            
            for box in results.boxes:
                class_id = int(box.cls[0].item())
                confidence = box.conf[0].item()
                class_name = results.names[class_id]
                
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                
                # Calculate object properties
                object_center_x = (x1 + x2) / 2
                object_center_y = (y1 + y2) / 2
                relative_position = object_center_x / frame_width
                
                box_area = (x2 - x1) * (y2 - y1)
                relative_size = box_area / frame_area
                
                # Store for tracking
                current_detections_list.append({
                    'class': class_name,
                    'confidence': confidence,
                    'bbox': (x1, y1, x2, y2),
                    'center': (object_center_x, object_center_y),
                    'relative_position': relative_position,
                    'relative_size': relative_size
                })
                
                all_positions.append(relative_position)
                
                # Determine position text
                if relative_position < 0.35:
                    position_text = "left"
                elif relative_position > 0.65:
                    position_text = "right"
                else:
                    position_text = "center"
                
                # Size classification
                if relative_size > 0.3:
                    size_text = "large"
                elif relative_size > 0.1:
                    size_text = "medium"
                else:
                    size_text = "small"
                
                # Add to detected objects list
                detected_objects.append({
                    "class": class_name,
                    "confidence": round(confidence * 100, 2),
                    "time": time.strftime("%H:%M:%S"),
                    "position": position_text,
                    "size": size_text,
                    "is_tracked": False
                })
            
            # Track objects across frames
            tracked_detections = track_objects(current_detections_list, current_time)
            
            # Update active detections with tracking info
            active_detections = {}
            for detection in tracked_detections:
                if 'tracker_id' in detection:
                    tracker = object_trackers.get(detection['tracker_id'])
                    if tracker:
                        active_detections[detection['tracker_id']] = {
                            'class': detection['class'],
                            'confidence': detection['confidence'],
                            'position': detection['relative_position'],
                            'is_moving': tracker['is_moving'],
                            'movement_distance': tracker['movement_distance']
                        }
            
            # Calculate average position for movement command
            if all_positions:
                avg_position = sum(all_positions) / len(all_positions)
                
                # Determine direction based on average waste position
                if avg_position < 0.35:
                    direction_command = "L"
                    current_direction = "LEFT"
                elif avg_position > 0.65:
                    direction_command = "R"
                    current_direction = "RIGHT"
                else:
                    direction_command = "F"
                    current_direction = "FORWARD"
                
                # Send command to Firebase (with cooldown)
                if current_time - last_command_time >= command_cooldown:
                    send_direction_to_firebase(direction_command)
                    last_command_time = current_time
            
            # Keep only recent detections
            if len(detected_objects) > 50:
                detected_objects = detected_objects[-50:]
        else:
            # No waste detected
            current_direction = None
            active_detections = {}
        
        # Create annotated frame with ALL detections
        if VISUALIZATION_ENABLED and len(results.boxes) > 0:
            try:
                annotated_frame = results.plot()
                
                # Add tracking IDs and movement indicators
                for detection in tracked_detections:
                    if 'tracker_id' in detection:
                        tracker = object_trackers.get(detection['tracker_id'])
                        if tracker:
                            x1, y1, x2, y2 = detection['bbox']
                            
                            # Draw tracker ID
                            cv2.putText(annotated_frame, f"ID:{tracker['id']}", 
                                      (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 
                                      0.5, (255, 255, 0), 2)
                            
                            # Draw movement indicator
                            if tracker['is_moving']:
                                cv2.putText(annotated_frame, "MOVING", 
                                          (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                          0.4, (0, 255, 0), 1)
                
            except:
                annotated_frame = frame.copy()
        else:
            annotated_frame = frame.copy()
        
        # Add status text
        cv2.putText(annotated_frame, f"FPS: {stabilized_fps}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Objects: {len(active_detections)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(annotated_frame, f"Direction: {current_direction or 'STOP'}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.putText(annotated_frame, f"Bin: {bin_status}", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if bin_status == "Empty" else (0, 0, 255), 2)
        
        # Encode and send
        try:
            while not frame_queue.empty():
                frame_queue.get_nowait()
            
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            _, buffer = cv2.imencode('.jpg', annotated_frame, encode_param)
            frame_queue.put(buffer.tobytes(), block=False)
        except:
            pass
        
        # Update status
        try:
            while not status_queue.empty():
                status_queue.get_nowait()
            
            status_queue.put({
                "fps": stabilized_fps,
                "detections": detected_objects[-20:],  # Last 20 detections
                "active_objects": len(active_detections),
                "total_detections": len(detected_objects),
                "connected": video_stream.is_alive(),
                "direction": current_direction,
                "bin_status": bin_status,
                "ultrasonic": ultrasonic_value,
                "firebase_connected": firebase_connected,
                "battery": battery_percentage,
                "current": current_value,
                "voltage": voltage_value,
                "battery_history": list(battery_history),
                "voltage_history": list(voltage_history),
                "current_history": list(current_history),
                "tracked_objects": {k: v for k, v in active_detections.items()}
            }, block=False)
        except:
            pass
    
    video_stream.stop()
    print("✓ Stopped")

def generate_frames():
    last_frame = None
    no_frame_count = 0
    
    while not stop_event.is_set():
        try:
            frame_jpg = frame_queue.get(timeout=0.1)
            last_frame = frame_jpg
            no_frame_count = 0
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_jpg + b'\r\n')
        except queue.Empty:
            if last_frame and no_frame_count < 5:
                no_frame_count += 1
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + last_frame + b'\r\n')
            else:
                blank = np.zeros((480, 640, 3), np.uint8)
                cv2.putText

def generate_frames():
    last_frame = None
    no_frame_count = 0
    
    while not stop_event.is_set():
        try:
            frame_jpg = frame_queue.get(timeout=0.1)
            last_frame = frame_jpg
            no_frame_count = 0
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_jpg + b'\r\n')
        except queue.Empty:
            if last_frame and no_frame_count < 5:
                no_frame_count += 1
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + last_frame + b'\r\n')
            else:
                blank = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(blank, "Connecting...", (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                _, buffer = cv2.imencode('.jpg', blank)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def get_status():
    try:
        if not status_queue.empty():
            status_data = status_queue.get(block=False)
        else:
            status_data = {
                "fps": stabilized_fps,
                "detections": detected_objects,
                "total_detections": len(detected_objects),
                "connected": True,
                "direction": current_direction,
                "bin_status": bin_status,
                "ultrasonic": ultrasonic_value,
                "firebase_connected": firebase_connected,
                "battery": battery_percentage,
                "current": current_value,
                "voltage": voltage_value,
                "battery_history": list(battery_history),
                "voltage_history": list(voltage_history),
                "current_history": list(current_history)
            }
        
        return jsonify(status_data)
    except Exception as e:
        return jsonify({"error": str(e), "connected": False})

@app.route('/api/clear_detections')
def clear_detections():
    global detected_objects
    detected_objects = []
    return jsonify({"success": True})

@app.route('/api/stop')
def emergency_stop():
    """Emergency stop - Send S to Firebase"""
    global current_direction
    try:
        success = send_to_firebase_rest("Water_Cleaing_Robot/Direction", "S")
        if success:
            current_direction = "STOP"
            print("🛑 EMERGENCY STOP ACTIVATED")
            return jsonify({"success": True, "message": "Stop command sent"})
        else:
            return jsonify({"success": False, "error": "Firebase send failed"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/api/manual_control/<direction>')
def manual_control(direction):
    """Manual control buttons - Send commands to Firebase"""
    global current_direction
    
    command_map = {
        "forward": ("F", "FORWARD"),
        "backward": ("B", "BACKWARD"),
        "left": ("L", "LEFT"),
        "right": ("R", "RIGHT"),
        "stop": ("S", "STOP")
    }
    
    if direction in command_map:
        command, dir_text = command_map[direction]
        try:
            success = send_to_firebase_rest("Water_Cleaing_Robot/Direction", command)
            if success:
                current_direction = dir_text
                print(f"🎮 Manual Control: {command} ({dir_text})")
                return jsonify({"success": True, "command": command, "direction": dir_text})
            else:
                return jsonify({"success": False, "error": "Firebase send failed"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)})
    else:
        return jsonify({"success": False, "error": "Invalid direction"})




if __name__ == '__main__':
    # Test Firebase connection
    print("\n" + "="*60)
    print("🔥 Testing Firebase REST API Connection...")
    print("="*60)
    
    # Initialize Firebase paths
    send_to_firebase_rest("Water_Cleaing_Robot/Direction", "")
    send_to_firebase_rest("Water_Cleaing_Robot/Ultrasonic", 0)
    
    if firebase_connected:
        print("✓ Firebase connected successfully (REST API)")
    else:
        print("⚠️ Warning: Firebase connection failed")
    
    # Start ultrasonic monitoring thread
    ultrasonic_thread = threading.Thread(target=monitor_ultrasonic, daemon=True)
    ultrasonic_thread.start()
    print("✓ Ultrasonic monitoring started")
    
    # Start battery monitoring thread
    battery_thread = threading.Thread(target=monitor_battery_data, daemon=True)
    battery_thread.start()
    print("✓ Battery monitoring started")
    
    streaming_urls = get_v380_stream_urls()
    
    if streaming_urls:
        print("\n" + "="*60)
        print("🗑️ WASTE DETECTION WITH FIREBASE CONTROL")
        print("="*60)
        print("Movement Logic:")
        print("  - Waste in CENTER → Firebase: F (Forward)")
        print("  - Waste on LEFT → Firebase: L (Turn Left)")
        print("  - Waste on RIGHT → Firebase: R (Turn Right)")
        print("  - Ultrasonic = 1 → Bin is Full")
        print("\nMonitoring:")
        print("  - Battery Percentage")
        print("  - Current (Amperes)")
        print("  - Voltage (Volts)")
        print("="*60 + "\n")
        
        print("🎥 Loading YOLO model...")
        model = YOLO("yolov8n.pt")
        
        if CUDA_AVAILABLE:
            model.to('cuda')
            print("✓ Model on GPU")
        else:
            print("✓ Model on CPU")
        
        process_thread = threading.Thread(target=process_frames, args=(streaming_urls, model))
        process_thread.daemon = True
        process_thread.start()
        
        try:
            print("\n🚀 Server: http://0.0.0.0:5000")
            print("Press CTRL+C to quit\n")
            app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
        except KeyboardInterrupt:
            print("\n⏹ Shutting down...")
        finally:
            stop_event.set()
            process_thread.join(timeout=3)
            print("✓ Stopped")
