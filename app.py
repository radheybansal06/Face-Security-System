import os
import cv2
import numpy as np
import mediapipe as mp
import base64
from flask import Flask, request, send_from_directory, jsonify
from PIL import Image
from io import BytesIO

# --- Configuration (MUST MATCH training setup) ---
MODEL_FILE = 'trainer.yml'

# ACTION REQUIRED: Replace 85 with the optimal threshold value you found using test_model_accuracy.py
CONFIDENCE_THRESHOLD = 85

# Map the trained ID (1) back to the person's name
NAMES = {
    1: "Radhey (AUTHORIZED)",  
    0: "Unknown Intruder"
}
TARGET_SIZE = (128, 128)

app = Flask(__name__)

# --- Global Components ---
recognizer = cv2.face.LBPHFaceRecognizer_create()
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)
MODEL_LOADED = False

# --- Initialization: Load Model on Startup ---
try:
    if os.path.exists(MODEL_FILE):
        recognizer.read(MODEL_FILE)
        MODEL_LOADED = True
        print(f"[INFO] Successfully loaded model: {MODEL_FILE}")
    else:
        print(f"[ERROR] Model ({MODEL_FILE}) not found. Recognition will be skipped.")
except cv2.error as e:
    print(f"[ERROR] OpenCV error loading model: {e}")
    MODEL_LOADED = False


# --- Core Recognition Logic Function ---
def recognize_face(base64_image_data):
    """
    Decodes the image, runs face detection, recognition, and applies the threshold.
    """
    
    # 1. Decode Base64 Image
    try:
        image_bytes = base64.b64decode(base64_image_data)
        # Convert bytes to PIL Image, then to NumPy array (BGR format for OpenCV)
        pil_img = Image.open(BytesIO(image_bytes))
        frame = np.array(pil_img.convert('RGB'))[:, :, ::-1].copy() # Convert RGB to BGR
    except Exception as e:
        return {"error": f"Failed to decode image: {e}"}

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)
    
    # Default to unknown if no face is detected
    best_label = NAMES[0]
    best_confidence = 1000.0
    
    if results.detections:
        for detection in results.detections:
            # --- 2. Extract Face ROI using MediaPipe Bounding Box ---
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)

            # Apply margin (same logic as dataset_code)
            margin = 20
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(w, x2 + margin)
            y2 = min(h, y2 + margin)
            
            face_img_roi = frame[y1:y2, x1:x2]
            
            if face_img_roi.size == 0:
                continue

            # --- 3. Pre-process for LBPH Recognition ---
            face_img_gray = cv2.cvtColor(face_img_roi, cv2.COLOR_BGR2GRAY)
            # Resize must match the training size (128x128)
            face_img_resized = cv2.resize(face_img_gray, TARGET_SIZE)

            # --- 4. Predict and Apply Threshold ---
            id_predicted, confidence = recognizer.predict(face_img_resized)

            # We only track the face with the lowest confidence (closest match)
            if confidence < best_confidence:
                best_confidence = confidence
                
                if confidence < CONFIDENCE_THRESHOLD:
                    best_label = NAMES.get(id_predicted, "Unknown ID")
                else:
                    best_label = NAMES[0] 

        # Final result check after iterating through all faces
        return {
            "label": best_label,
            "confidence": best_confidence,
            "authorized": best_confidence < CONFIDENCE_THRESHOLD,
            "face_detected": True
        }
        
    return {
        "label": "No Face Detected",
        "confidence": None,
        "authorized": False,
        "face_detected": False
    }


# --- Flask Routes ---

@app.route('/')
def index():
    """Serves the main HTML application file."""
    return send_from_directory(os.getcwd(), 'index.html')

@app.route('/recognize', methods=['POST'])
def recognize():
    """API endpoint to receive image data and perform recognition."""
    
    if not MODEL_LOADED:
        return jsonify({
            "status": "error",
            "message": f"Model ({MODEL_FILE}) not loaded. Cannot perform recognition. Please check server logs."
        }), 500

    data = request.json
    if 'image' not in data:
        return jsonify({"status": "error", "message": "Missing image data."}), 400

    base64_image = data['image']
    
    # Perform recognition
    recognition_result = recognize_face(base64_image)
    
    if "error" in recognition_result:
        return jsonify({
            "status": "error",
            "message": recognition_result["error"]
        }), 500
    
    # Success response
    return jsonify({
        "status": "success",
        "result": {
            "label": recognition_result["label"],
            "confidence": f"{recognition_result['confidence']:.2f}" if recognition_result["confidence"] is not None else "N/A",
            "authorized": recognition_result["authorized"],
            "face_detected": recognition_result["face_detected"]
        }
    })

if __name__ == '__main__':
    # When running directly (not in Gunicorn), use this
    app.run(host='0.0.0.0', port=8080, debug=True)