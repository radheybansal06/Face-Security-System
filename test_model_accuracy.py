import cv2
import numpy as np
import os
from PIL import Image

# --- Configuration (MUST MATCH training setup) ---
dataset_dir = "dataset_enhanced"
person_name = "Radhey"
test_dir = os.path.join(dataset_dir, "test", person_name)
MODEL_FILE = 'trainer.yml'
TARGET_SIZE = (128, 128)
TRUE_ID = 1 

# Define the range of thresholds to test (from 60 up to 100, in steps of 5)
THRESHOLD_RANGE = range(60, 105, 5) 

# Load the trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
try:
    recognizer.read(MODEL_FILE)
    print(f"[INFO] Successfully loaded model: {MODEL_FILE}")
except cv2.error:
    print(f"[ERROR] Could not load {MODEL_FILE}. Ensure 'trainer.yml' exists!")
    exit()

# --- Load Test Data ---
def load_test_images(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    test_samples = []
    
    for image_path in image_paths:
        pil_img = Image.open(image_path).convert('L') 
        img_numpy = np.array(pil_img, 'uint8')
        
        if img_numpy.shape == TARGET_SIZE:
             test_samples.append(img_numpy)
             
    return test_samples

print("\nStarting Automated Threshold Testing...")

test_faces = load_test_images(test_dir)

if not test_faces:
    print(f"ERROR: No test images found in {test_dir}.")
    exit()

total_test_images = len(test_faces)
results = {}

# --- Automated Testing Loop ---
for threshold in THRESHOLD_RANGE:
    correct_predictions = 0
    
    for face in test_faces:
        # Predict the ID and get confidence (distance)
        id_predicted, confidence = recognizer.predict(face)
        
        # A prediction is correct if ID matches AND confidence is BELOW the current threshold
        if id_predicted == TRUE_ID and confidence < threshold:
            correct_predictions += 1
    
    accuracy = (correct_predictions / total_test_images) * 100
    results[threshold] = accuracy

# --- Results Summary ---
print("\n--- Model Accuracy vs. Confidence Threshold ---")
print("Threshold | Accuracy")
print("--------------------")

best_threshold = 0
highest_accuracy = 0

for threshold, accuracy in results.items():
    print(f"  {threshold:^8}|  {accuracy:.2f}%")
    if accuracy > highest_accuracy:
        highest_accuracy = accuracy
        best_threshold = threshold

print("--------------------")
print(f"🏆 Best Performance: {highest_accuracy:.2f}% at Threshold: {best_threshold}")

# --- Final Action ---
print(f"\n✅ ACTION: Use **{best_threshold}** as your new CONFIDENCE_THRESHOLD in 'recognize_face.py'.")