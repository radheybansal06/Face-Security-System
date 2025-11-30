import cv2
import mediapipe as mp
import os
import numpy as np
import random

# --- Configuration ---
person_name = "Radhey"
dataset_dir = "dataset_enhanced"
MODEL_FILE = 'trainer.yml' # Name of the model file to be created later

train_dir = os.path.join(dataset_dir, "train", person_name)
test_dir = os.path.join(dataset_dir, "test", person_name)

os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

TARGET_SIZE = (128, 128)
TOTAL_IMAGES = 1500 # Target goal for a robust dataset (80% train, 20% test)
SKIP_FRAMES = 10     # Capture only 1 image every 10 frames to encourage movement

# MediaPipe face detection setup
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# --- Data Augmentation Function ---
def augment_face(face_image):
    # 1. Horizontal Flip (50% chance)
    if random.random() > 0.5:
        face_image = cv2.flip(face_image, 1)

    # 2. Random Brightness/Contrast Change
    hsv = cv2.cvtColor(face_image, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    
    brightness_factor = random.uniform(0.7, 1.3) # Range: 70% to 130% brightness
    v = np.clip(v * brightness_factor, 0, 255).astype('uint8')
    hsv[:, :, 2] = v
    face_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    # 3. Slight Rotation (up to +/- 5 degrees)
    angle = random.uniform(-5, 5)
    (h, w) = face_image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Use white border for rotation padding
    face_image = cv2.warpAffine(face_image, M, (w, h), borderValue=(255, 255, 255))

    return face_image

# --- Main Collection Loop ---
cap = cv2.VideoCapture(0)
count = 0
frame_id = 0
FRAME_DISPLAY_TEXT = ""

print("Starting Dataset Collection (Aim for different angles, expressions, and lighting!)...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error!")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            frame_id += 1

            if frame_id % SKIP_FRAMES != 0:
                FRAME_DISPLAY_TEXT = "MOVE YOUR HEAD/CHANGE EXPRESSION!"
                continue

            # Bounding box calculation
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

            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            # Resize, Augment, and Save
            original_face = cv2.resize(face_img, TARGET_SIZE)
            augmented_face = augment_face(original_face.copy())
            face_to_save = augmented_face 
            
            count += 1
            if count > TOTAL_IMAGES:
                break
                
            if count <= (TOTAL_IMAGES * 0.8): 
                save_dir = train_dir
                split_label = "TRAIN"
            else: 
                save_dir = test_dir
                split_label = "TEST"
                
            save_path = os.path.join(save_dir, f"{person_name}_{count}.jpg")
            cv2.imwrite(save_path, face_to_save)
            
            FRAME_DISPLAY_TEXT = f"Saved: {split_label} {count}/{TOTAL_IMAGES}"
            
            # Draw box & count
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, str(count), (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.putText(frame, FRAME_DISPLAY_TEXT, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Enhanced Dataset Collector", frame)

    if (cv2.waitKey(1) & 0xFF == ord("q")) or count >= TOTAL_IMAGES:
        break

cap.release()
cv2.destroyAllWindows()

print("\n--- Dataset Collection Completed ---")
print(f"{int(TOTAL_IMAGES * 0.8)} Training Images saved in: {train_dir}")
print(f"{int(TOTAL_IMAGES * 0.2)} Testing Images saved in: {test_dir}")