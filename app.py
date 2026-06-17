"""
Flask Web Application for Sign Language Translator
===================================================
Usage:
    python app.py

Then open http://localhost:5000 in your browser.

This app:
    - Streams webcam video with hand landmark overlay
    - Predicts sign language letters in real-time
    - Displays accumulated text output
"""

import cv2
import os
import numpy as np
from collections import Counter
from flask import Flask, render_template, Response, jsonify
import joblib

from utils import (
    extract_landmarks, draw_landmarks,
    create_hand_landmarker, download_model,
    get_hand_bounding_box, crop_and_preprocess_hand
)

# ── Configuration ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, 'model', 'sign_model.h5')
ENCODER_FILE = os.path.join(BASE_DIR, 'model', 'label_encoder.pkl')
LANDMARK_MODEL_FILE = os.path.join(BASE_DIR, 'model', 'landmark_knn.joblib')
INPUT_IMAGE_SIZE = (64, 64)

# Debug toggle: set environment variable SL_DEBUG=1 to enable per-frame logs
DEBUG = os.environ.get('SL_DEBUG', '0') == '1'

app = Flask(__name__)

# ── Global State ───────────────────────────────────────────────
current_prediction = {
    'letter': '',
    'confidence': 0.0,
    'hand_detected': False,
    'model_loaded': False
}

# Load ML model
model = None
class_names = None
landmark_model = None
landmark_class_names = None


def load_ml_model():
    """Load the pretrained CNN classifier and label encoder."""
    global model, class_names

    if model is not None and class_names is not None:
        return True

    if not (os.path.exists(MODEL_FILE) and os.path.exists(ENCODER_FILE)):
        return False

    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(MODEL_FILE, compile=False)
        class_names = joblib.load(ENCODER_FILE)

        if not isinstance(class_names, (list, tuple)) or not class_names:
            raise ValueError("label encoder file does not contain a valid label list")

        expected_input_shape = (INPUT_IMAGE_SIZE[0], INPUT_IMAGE_SIZE[1], 1)
        if tuple(model.input_shape[1:]) != expected_input_shape:
            raise ValueError(
                f"model expects input shape {model.input_shape[1:]}, "
                f"but the app is configured for {expected_input_shape}"
            )

        if model.output_shape[-1] != len(class_names):
            raise ValueError(
                f"model outputs {model.output_shape[-1]} classes, "
                f"but label encoder has {len(class_names)} labels"
            )

        current_prediction['model_loaded'] = True
        print(f"[INFO] Pretrained model loaded successfully from {MODEL_FILE}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load pretrained model: {e}")
        current_prediction['model_loaded'] = False
        return False


def load_landmark_model():
    """Load the landmark classifier trained from the CSV data."""
    global landmark_model, landmark_class_names

    if landmark_model is not None and landmark_class_names is not None:
        return True

    if not os.path.exists(LANDMARK_MODEL_FILE):
        return False

    try:
        bundle = joblib.load(LANDMARK_MODEL_FILE)

        if isinstance(bundle, dict):
            landmark_model = bundle.get('model')
            landmark_class_names = bundle.get('class_names')
        else:
            landmark_model = bundle
            landmark_class_names = getattr(bundle, 'classes_', None)

        if landmark_model is None or landmark_class_names is None:
            raise ValueError('landmark model bundle is missing model or class_names')

        print(f"[INFO] Landmark model loaded successfully from {LANDMARK_MODEL_FILE}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load landmark model: {e}")
        landmark_model = None
        landmark_class_names = None
        return False

if not load_ml_model():
    print(f"[WARNING] Pretrained model not available at {MODEL_FILE}")
    print("  Run 'python train_model.py' first to train the model.")

# Download hand landmarker model if needed
download_model()

# Prediction smoothing
prediction_buffer = []
BUFFER_SIZE = 5  # Average over last 5 predictions for stability
MIN_CONFIDENCE = 0.75
MIN_MARGIN = 0.20


def generate_frames():
    """Generator function that yields video frames with landmarks and predictions."""
    global current_prediction, prediction_buffer

    if not load_ml_model():
        print("[ERROR] Model is not available for prediction.")
        return

    # Create hand landmarker for this generator
    landmarker = create_hand_landmarker()
    if landmarker is None:
        print("[ERROR] Could not create hand landmarker!")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        landmarker.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            confidence = 0.0

            # Extract landmarks
            landmarks, result = extract_landmarks(frame, landmarker)

            # Draw landmarks
            frame = draw_landmarks(frame, result)

            if landmarks is not None:
                current_prediction['hand_detected'] = True

                if load_landmark_model() and landmark_model is not None:
                    prediction = landmark_model.predict_proba([landmarks])[0]
                    top2 = np.argsort(prediction)[-2:][::-1]
                    pred_idx = int(top2[0])
                    second_idx = int(top2[1]) if len(top2) > 1 else pred_idx

                    confidence = float(prediction[pred_idx])
                    second_conf = float(prediction[second_idx])
                    margin = confidence - second_conf

                    candidate = str(landmark_class_names[pred_idx])
                    if confidence >= MIN_CONFIDENCE and margin >= MIN_MARGIN:
                        prediction_buffer.append(candidate)
                        if len(prediction_buffer) > BUFFER_SIZE:
                            prediction_buffer.pop(0)
                        if DEBUG:
                            print(f"[DEBUG] landmark candidate={candidate} conf={confidence:.3f} margin={margin:.3f}")

                    if prediction_buffer:
                        most_common = Counter(prediction_buffer).most_common(1)[0][0]
                        current_prediction['letter'] = most_common
                        current_prediction['confidence'] = confidence
                        draw_prediction_overlay(frame, most_common, confidence)
                    else:
                        current_prediction['letter'] = ''
                        current_prediction['confidence'] = 0.0
                elif model is not None:
                    # Predict using CNN from cropped hand image as fallback.
                    bbox = get_hand_bounding_box(result, frame.shape)
                    if bbox:
                        x_min, y_min, x_max, y_max = bbox
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

                        processed = crop_and_preprocess_hand(frame, bbox, img_size=INPUT_IMAGE_SIZE)
                        if processed is None:
                            continue

                        prediction = model.predict(processed, verbose=0)[0]
                        top2 = np.argsort(prediction)[-2:][::-1]
                        pred_idx = int(top2[0])
                        second_idx = int(top2[1]) if len(top2) > 1 else pred_idx

                        confidence = float(prediction[pred_idx])
                        second_conf = float(prediction[second_idx])
                        margin = confidence - second_conf

                        candidate = str(class_names[pred_idx])
                        if (
                            confidence >= MIN_CONFIDENCE and
                            margin >= MIN_MARGIN and
                            candidate not in ('nothing',)
                        ):
                            prediction_buffer.append(candidate)
                            if len(prediction_buffer) > BUFFER_SIZE:
                                prediction_buffer.pop(0)
                            if DEBUG:
                                print(f"[DEBUG] candidate={candidate} conf={confidence:.3f} margin={margin:.3f} bbox={bbox}")

                        if prediction_buffer:
                            most_common = Counter(prediction_buffer).most_common(1)[0][0]
                            current_prediction['letter'] = most_common
                            current_prediction['confidence'] = confidence
                            draw_prediction_overlay(frame, most_common, confidence)
                        else:
                            current_prediction['letter'] = ''
                            current_prediction['confidence'] = 0.0
            else:
                current_prediction['hand_detected'] = False
                current_prediction['letter'] = ''
                current_prediction['confidence'] = 0.0
                prediction_buffer.clear()

            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        cap.release()
        landmarker.close()


def draw_prediction_overlay(frame, letter, confidence):
    """Draw prediction information on the video frame."""
    h, w = frame.shape[:2]

    # Background for prediction display
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - 120, 10), (w - 10, 110), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Letter
    cv2.putText(frame, letter, (w - 95, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 200), 3)

    # Confidence bar
    bar_width = int(90 * confidence)
    color = (0, 255, 100) if confidence > 0.7 else (0, 200, 255) if confidence > 0.4 else (0, 0, 255)
    cv2.rectangle(frame, (w - 110, 95), (w - 110 + bar_width, 105), color, -1)
    cv2.rectangle(frame, (w - 110, 95), (w - 20, 105), (100, 100, 100), 1)


# ── Flask Routes ───────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main web page."""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """Stream video frames as MJPEG."""
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/prediction')
def prediction():
    """Return the current prediction as JSON."""
    return jsonify(current_prediction)


@app.route('/status')
def status():
    """Return server status."""
    model_ready = load_ml_model()
    landmark_ready = load_landmark_model()
    return jsonify({
        'model_loaded': model_ready,
        'model_file': MODEL_FILE,
        'model_exists': os.path.exists(MODEL_FILE),
        'encoder_file': ENCODER_FILE,
        'encoder_exists': os.path.exists(ENCODER_FILE),
        'landmark_model_file': LANDMARK_MODEL_FILE,
        'landmark_model_exists': os.path.exists(LANDMARK_MODEL_FILE),
        'landmark_model_loaded': landmark_ready,
    })


# ── Main ───────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  SIGN LANGUAGE TRANSLATOR")
    print("=" * 60)
    print(f"  Landmark Model: {'Loaded' if model else 'Not ready'}")
    print(f"  Open http://localhost:5000 in your browser")
    print("=" * 60 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
