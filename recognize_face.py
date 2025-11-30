import cv2
import mediapipe as mp
import os
import numpy as np

# --- Configuration ---
MODEL_FILE = 'trainer.yml'

# >>> ACTION REQUIRED: REPLACE THIS PLACEHOLDER <<<
# Use the BEST_THRESHOLD value (e.g., 85 or 90) found from running the test_model_accuracy.py script.
CONFIDENCE_THRESHOLD = 85 # Replace 85 with your actual optimal value!

# Map the trained ID (1) back to the person's name
names = {
    1: "Radhey (AUTHORIZED)", 
    0: "Unknown Intruder"
}

# Load the trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
try:
    recognizer.read(MODEL_FILE)
    print(f"[INFO] Successfully loaded model: {MODEL_FILE}")
except cv2.error:
    print(f"[ERROR] Could not load {MODEL_FILE}. Run 'train_model.py' first!")
    exit()

# MediaPipe face detection setup
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# Webcam
cap = cv2.VideoCapture(0)

print("\n[INFO] Starting real-time face recognition. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            # --- 1. Extract Face ROI using MediaPipe Bounding Box ---
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)

            margin = 20
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(w, x2 + margin)
            y2 = min(h, y2 + margin)
            
            face_img_roi = frame[y1:y2, x1:x2]
            if face_img_roi.size == 0:
                continue

            # --- 2. Pre-process for LBPH Recognition ---
            # LBPH requires grayscale and the training image size (128x128)
            face_img_gray = cv2.cvtColor(face_img_roi, cv2.COLOR_BGR2GRAY)
            face_img_resized = cv2.resize(face_img_gray, (128, 128))

            # --- 3. Predict and Apply Threshold ---
            # recognizer.predict() returns the predicted ID and the confidence (distance)
            id_predicted, confidence = recognizer.predict(face_img_resized)

            if confidence < CONFIDENCE_THRESHOLD:
                label = names.get(id_predicted, "Unknown ID")
                color = (0, 255, 0) # Green for authorized
            else:
                label = names[0]
                color = (0, 0, 255) # Red for unknown
            
            # Display result
            confidence_text = f" | Dist: {confidence:.2f}"
            final_text = label + confidence_text

            # Draw box and text
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, final_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Live Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()