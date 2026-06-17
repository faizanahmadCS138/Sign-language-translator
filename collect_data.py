"""
Data Collection Script for Sign Language Translator
====================================================
Usage:
    python collect_data.py

Instructions:
    1. Show a sign language gesture to the webcam
    2. Press the corresponding letter key (A-Z) to record the sample
    3. Collect at least 100 samples per letter for good accuracy
    4. Press 'Q' to quit and save all data
    5. Press 'R' to reset all collected data

The collected data is saved to data/sign_data.csv
"""

import cv2
import os
import pandas as pd
import numpy as np
from utils import (
    extract_landmarks, draw_landmarks, get_feature_names,
    create_hand_landmarker, download_model
)

# Configuration
DATA_DIR = 'data'
DATA_FILE = os.path.join(DATA_DIR, 'sign_data.csv')
WINDOW_NAME = 'Sign Language Data Collection'


def main():
    # Create data directory if it doesn't exist
    os.makedirs(DATA_DIR, exist_ok=True)

    # Download model if needed and create landmarker
    landmarker = create_hand_landmarker()
    if landmarker is None:
        print("[ERROR] Could not create hand landmarker. Exiting.")
        return

    # Load existing data if available
    feature_names = get_feature_names()
    columns = feature_names + ['label']

    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        print(f"[INFO] Loaded existing data: {len(df)} samples")
    else:
        df = pd.DataFrame(columns=columns)
        print("[INFO] Starting fresh data collection")

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        landmarker.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 60)
    print("  SIGN LANGUAGE DATA COLLECTION")
    print("=" * 60)
    print("  Show a sign -> Press the letter key (A-Z) to record")
    print("  Press 'Q' to quit and save")
    print("  Press 'R' to reset all data")
    print("=" * 60 + "\n")

    sample_counts = {}
    if len(df) > 0:
        sample_counts = df['label'].value_counts().to_dict()

    last_saved_label = ""
    last_saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from webcam")
            break

        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)

        # Extract landmarks
        landmarks, result = extract_landmarks(frame, landmarker)

        # Draw landmarks on frame
        frame = draw_landmarks(frame, result)

        # Draw UI overlay
        frame = draw_ui(frame, landmarks is not None, sample_counts,
                        last_saved_label, last_saved_count)

        # Show frame
        cv2.imshow(WINDOW_NAME, frame)

        # Handle key press
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('r') or key == ord('R'):
            df = pd.DataFrame(columns=columns)
            sample_counts = {}
            last_saved_label = ""
            print("[INFO] Data reset!")
        elif 65 <= key <= 90 or 97 <= key <= 122:
            # Letter key pressed (A-Z or a-z)
            label = chr(key).upper()

            if landmarks is not None:
                # Create a new row
                row = list(landmarks) + [label]
                new_df = pd.DataFrame([row], columns=columns)
                df = pd.concat([df, new_df], ignore_index=True)

                # Update count
                sample_counts[label] = sample_counts.get(label, 0) + 1
                last_saved_label = label
                last_saved_count = sample_counts[label]

                print(f"  Recorded '{label}' -- Total: {sample_counts[label]} samples")
            else:
                print(f"  No hand detected! Show your hand to the camera.")

    # Save data
    if len(df) > 0:
        df.to_csv(DATA_FILE, index=False)
        print(f"\n[INFO] Saved {len(df)} samples to {DATA_FILE}")
        print("\nSamples per class:")
        for label in sorted(sample_counts.keys()):
            count = sample_counts[label]
            bar = '#' * min(count // 5, 30)
            print(f"  {label}: {count:4d} {bar}")
    else:
        print("\n[INFO] No data collected.")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


def draw_ui(frame, hand_detected, sample_counts, last_label, last_count):
    """Draw the UI overlay on the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent header background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(frame, "SIGN LANGUAGE DATA COLLECTOR", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

    # Hand detection status
    status = "HAND DETECTED" if hand_detected else "NO HAND"
    color = (0, 255, 100) if hand_detected else (0, 0, 255)
    cv2.putText(frame, status, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Total samples
    total = sum(sample_counts.values()) if sample_counts else 0
    cv2.putText(frame, f"Total: {total} samples", (w - 200, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Last saved indicator
    if last_label:
        cv2.putText(frame, f"Last: {last_label} ({last_count})", (w - 200, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

    # Bottom instructions
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 35), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "Press A-Z to record | Q to quit | R to reset", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    return frame


if __name__ == '__main__':
    main()
