import cv2
import numpy as np
import os
from PIL import Image

# --- Configuration (MUST MATCH collection script) ---
dataset_dir = "dataset_enhanced"
person_name = "Radhey"
train_dir = os.path.join(dataset_dir, "train", person_name)
MODEL_FILE = 'trainer.yml'

# Initialize the LBPH Face Recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Function to load images and labels
def get_images_and_labels(path):
    # Filter for .jpg files in the training directory
    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    face_samples = []
    ids = []
    
    # We assign ID 1 to the person "Radhey"
    person_id = 1 

    print(f"Loading {len(image_paths)} training images...")

    for image_path in image_paths:
        # Load the image and convert it to grayscale ('L')
        pil_img = Image.open(image_path).convert('L') 
        img_numpy = np.array(pil_img, 'uint8')

        # Check if the image size matches the expected size (128x128)
        if img_numpy.shape != (128, 128):
             print(f"Warning: Skipping {image_path}. Expected size (128, 128), got {img_numpy.shape}")
             continue
        
        face_samples.append(img_numpy)
        ids.append(person_id)

    return face_samples, ids

print("Starting Model Training...")

# Get the training data
faces, ids = get_images_and_labels(train_dir)

if not faces:
    print(f"ERROR: No images found in {train_dir}. Please check your dataset path.")
else:
    # Train the recognizer
    recognizer.train(faces, np.array(ids))

    # Save the model
    recognizer.write(MODEL_FILE)

    print(f"\n--- Training Completed ---")
    print(f"[INFO] {len(faces)} images used for training.")
    print(f"[INFO] Model saved as {MODEL_FILE}")