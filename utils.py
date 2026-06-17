"""
Utility functions for Sign Language Translator
- Hand landmark extraction using MediaPipe Tasks API
- Landmark normalization for position invariance
- Auto-downloads the hand_landmarker model if missing
"""

import numpy as np
import cv2
import os
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Model Configuration ───────────────────────────────────
MODEL_DIR = 'model'
MODEL_PATH = os.path.join(MODEL_DIR, 'hand_landmarker.task')
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'

# Label mapping: index -> letter
LABELS = {i: chr(65 + i) for i in range(26)}  # 0->A, 1->B, ..., 25->Z
# Reverse mapping: letter -> index
LABEL_TO_INDEX = {chr(65 + i): i for i in range(26)}

# Number of landmarks per hand
NUM_LANDMARKS = 21
# Features per landmark (x, y, z)
FEATURES_PER_LANDMARK = 3
# Total features
TOTAL_FEATURES = NUM_LANDMARKS * FEATURES_PER_LANDMARK  # 63

# Hand skeleton connections for drawing
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (5, 6), (6, 7), (7, 8),
    # Middle finger
    (9, 10), (10, 11), (11, 12),
    # Ring finger
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
    # Palm
    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17),
]


def download_model():
    """Download the hand_landmarker.task model if not present."""
    if os.path.exists(MODEL_PATH):
        return True

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"[INFO] Downloading hand landmarker model...")
    print(f"  URL: {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"  Saved to: {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to download model: {e}")
        print(f"  Please download manually from:")
        print(f"  {MODEL_URL}")
        print(f"  and save it as: {MODEL_PATH}")
        return False


def create_hand_landmarker():
    """
    Create a MediaPipe HandLandmarker instance.
    
    Returns:
        HandLandmarker instance or None if model not found
    """
    if not download_model():
        return None

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_landmarks(frame, landmarker):
    """
    Extract hand landmarks from a video frame using MediaPipe Tasks API.
    
    Args:
        frame: BGR image (numpy array from OpenCV)
        landmarker: MediaPipe HandLandmarker instance
        
    Returns:
        landmarks: Normalized landmark array (63 features) or None if no hand detected
        result: MediaPipe HandLandmarkerResult for drawing
    """
    # Convert BGR to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Detect hand landmarks
    result = landmarker.detect(mp_image)

    if result.hand_landmarks and len(result.hand_landmarks) > 0:
        # Take the first detected hand
        hand_landmarks = result.hand_landmarks[0]

        # Extract raw landmarks
        raw_landmarks = []
        for lm in hand_landmarks:
            raw_landmarks.extend([lm.x, lm.y, lm.z])

        # Normalize landmarks
        normalized = normalize_landmarks(raw_landmarks)
        return normalized, result

    return None, result


def normalize_landmarks(raw_landmarks):
    """
    Normalize landmarks relative to the wrist position.
    This makes the features translation-invariant (hand position doesn't matter).
    
    Args:
        raw_landmarks: List of 63 values [x0, y0, z0, x1, y1, z1, ...]
        
    Returns:
        Normalized numpy array of 63 features
    """
    landmarks = np.array(raw_landmarks).reshape(NUM_LANDMARKS, FEATURES_PER_LANDMARK)

    # Get wrist position (landmark 0)
    wrist = landmarks[0].copy()

    # Translate all landmarks relative to wrist
    landmarks = landmarks - wrist

    # Scale normalization: divide by max absolute value to get values in [-1, 1]
    max_val = np.max(np.abs(landmarks))
    if max_val > 0:
        landmarks = landmarks / max_val

    return landmarks.flatten()


def draw_landmarks(frame, result):
    """
    Draw hand landmarks and connections on the frame.
    Uses OpenCV drawing (no dependency on mediapipe.solutions).
    
    Args:
        frame: BGR image to draw on
        result: MediaPipe HandLandmarkerResult
        
    Returns:
        Frame with landmarks drawn
    """
    if not result.hand_landmarks:
        return frame

    h, w = frame.shape[:2]

    for hand_landmarks in result.hand_landmarks:
        # Convert normalized landmarks to pixel coordinates
        points = []
        for lm in hand_landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            points.append((px, py))

        # Draw connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame, points[start_idx], points[end_idx],
                     (0, 230, 200), 2, cv2.LINE_AA)

        # Draw landmark points
        for i, (px, py) in enumerate(points):
            # Fingertips (4, 8, 12, 16, 20) get larger circles
            if i in (4, 8, 12, 16, 20):
                cv2.circle(frame, (px, py), 6, (6, 214, 160), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (px, py), 4, (59, 130, 246), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 4, (200, 200, 200), 1, cv2.LINE_AA)

    return frame


def get_feature_names():
    """Get feature column names for the DataFrame."""
    names = []
    for i in range(NUM_LANDMARKS):
        for coord in ['x', 'y', 'z']:
            names.append(f'lm{i}_{coord}')
    return names

def get_hand_bounding_box(result, frame_shape, padding=20):
    """
    Get bounding box of the hand from landmarks.
    """
    if not result.hand_landmarks:
        return None
    
    h, w = frame_shape[:2]
    hand_landmarks = result.hand_landmarks[0]
    
    x_coords = [lm.x * w for lm in hand_landmarks]
    y_coords = [lm.y * h for lm in hand_landmarks]
    
    x_min = max(0, int(min(x_coords)) - padding)
    y_min = max(0, int(min(y_coords)) - padding)
    x_max = min(w, int(max(x_coords)) + padding)
    y_max = min(h, int(max(y_coords)) + padding)
    
    # Must be a valid box
    if x_max <= x_min or y_max <= y_min:
        return None
        
    return (x_min, y_min, x_max, y_max)

def crop_and_preprocess_hand(frame, bbox, img_size=(64, 64)):
    """
    Crop hand from frame, convert to grayscale, and resize.
    """
    x_min, y_min, x_max, y_max = bbox

    # Expand to a square crop to reduce aspect-ratio distortion.
    h, w = frame.shape[:2]
    box_w = x_max - x_min
    box_h = y_max - y_min
    side = int(max(box_w, box_h) * 1.2)
    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2

    sq_x_min = max(0, cx - side // 2)
    sq_y_min = max(0, cy - side // 2)
    sq_x_max = min(w, cx + side // 2)
    sq_y_max = min(h, cy + side // 2)

    crop = frame[sq_y_min:sq_y_max, sq_x_min:sq_x_max]
    
    # Check if crop is valid
    if crop.size == 0:
        return None
        
    # Convert to grayscale
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    
    # Improve contrast/lighting robustness for webcam frames.
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.equalizeHist(gray)

    # Resize
    resized = cv2.resize(gray, img_size, interpolation=cv2.INTER_AREA)
    
    # Add batch and channel dimensions for model prediction
    # Shape becomes (1, 64, 64, 1)
    processed = np.expand_dims(resized, axis=-1)
    processed = np.expand_dims(processed, axis=0)
    
    return processed
