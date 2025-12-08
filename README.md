# 🔐 Face Security System

A complete end-to-end face recognition security system using **LBPH (Local Binary Patterns Histograms)**, **MediaPipe**, **Flask**, and **Docker**. This system includes dataset capture, model training, threshold optimization, real-time prediction, and a browser-based authentication UI.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![Flask](https://img.shields.io/badge/Flask-2.x-lightgrey.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)
![License](https://img.shields.io/badge/license-MIT-orange.svg)

## 📋 Table of Contents

- [Features](#-features)
- [Demo](#-demo)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
  - [1. Capture Dataset](#1-capture-dataset)
  - [2. Train Model](#2-train-model)
  - [3. Test Accuracy & Find Optimal Threshold](#3-test-accuracy--find-optimal-threshold)
  - [4. Real-time Recognition (Local)](#4-real-time-recognition-local)
  - [5. Deploy with Docker](#5-deploy-with-docker)
- [How It Works](#-how-it-works)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

- 🎥 **Automated Dataset Capture** - Capture facial images with MediaPipe face detection
- 🔄 **Data Augmentation** - Automatic image transformations (brightness, rotation, flip) for robust training
- 🧠 **LBPH Model Training** - Train face recognition model with 80/20 train-test split
- 📊 **Threshold Optimization** - Automated testing to find optimal confidence threshold
- 🎯 **Real-time Recognition** - Local webcam-based face recognition
- 🌐 **Web Interface** - Browser-based authentication UI with Flask backend
- 🐳 **Docker Support** - Fully containerized deployment
- ✅ **Access Control** - Distinguishes between authorized users and unknown intruders

## 🎬 Demo

The system provides two modes of operation:

1. **Local Recognition** - Real-time webcam recognition with OpenCV GUI
2. **Web Application** - Browser-based interface accessible at `http://localhost:8080`

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Programming Language** | Python 3.10+ |
| **Face Detection** | MediaPipe |
| **Face Recognition** | OpenCV (LBPH) |
| **Web Framework** | Flask |
| **Image Processing** | OpenCV, Pillow, NumPy |
| **Containerization** | Docker |

## 📁 Project Structure

```
Face-Security-System/
├── app.py                      # Flask backend server
├── index.html                  # Web UI for recognition
├── dataset_capuring.py         # Capture face images from webcam
├── train_model.py              # Train LBPH recognition model
├── test_model_accuracy.py      # Find optimal confidence threshold
├── recognize_face.py           # Local real-time face recognition
├── Dockerfile                  # Docker container configuration
├── requirements.txt            # Python dependencies
├── trainer.yml                 # Trained model (generated after training)
├── guidance.txt                # Detailed usage guide
└── dataset_enhanced/           # Dataset directory (created automatically)
    ├── train/                  # Training images (80%)
    └── test/                   # Testing images (20%)
```

## 📦 Installation

### Prerequisites

- Python 3.10 or higher
- Webcam
- Docker (optional, for containerized deployment)

### Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/radheybansal06/Face-Security-System.git
   cd Face-Security-System
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** Ensure `opencv-contrib-python` is installed for LBPH support.

## 🚀 Usage

### 1. Capture Dataset

Capture facial images for training the model:

```bash
python dataset_capuring.py
```

**Instructions:**
- Position your face in front of the webcam
- Move your head and change expressions for variation
- The script captures images automatically (1 image every 10 frames)
- Press `q` to quit early (target: 1500 images)

**Output:**
- Training images (80%): `dataset_enhanced/train/YourName/`
- Testing images (20%): `dataset_enhanced/test/YourName/`

### 2. Train Model

Train the LBPH face recognition model:

```bash
python train_model.py
```

**Output:**
- Trained model file: `trainer.yml`

### 3. Test Accuracy & Find Optimal Threshold

Determine the best confidence threshold for your model:

```bash
python test_model_accuracy.py
```

**Sample Output:**
```
--- Model Accuracy vs. Confidence Threshold ---
Threshold | Accuracy
--------------------
   60     |  45.67%
   65     |  67.89%
   70     |  82.34%
   75     |  91.23%
   80     |  95.67%
   85     |  98.45%  ← Best
   90     |  97.12%
--------------------
🏆 Best Performance: 98.45% at Threshold: 85
```

**Action Required:**
Update the `CONFIDENCE_THRESHOLD` in both `app.py` and `recognize_face.py`:

```python
CONFIDENCE_THRESHOLD = 85  # Replace with your optimal value
```

### 4. Real-time Recognition (Local)

Test face recognition locally with your webcam:

```bash
python recognize_face.py
```

**Features:**
- ✅ Authorized users: **Green bounding box** + name
- ❌ Unknown intruders: **Red bounding box** + "Unknown Intruder"
- Press `q` to quit

### 5. Deploy with Docker

#### Build Docker Image

```bash
docker build -t face-recog-app .
```

#### Run Container

```bash
docker run -d -p 8080:8080 --name recognition-web-app face-recog-app
```

#### Access Web Application

Open your browser and navigate to:
```
http://localhost:8080
```

**Web UI Features:**
- Start webcam
- Capture and recognize face
- Display authorization status

#### Docker Management Commands

**Stop container:**
```bash
docker stop recognition-web-app
```

**Remove container:**
```bash
docker rm recognition-web-app
```

**Clean up Docker resources:**
```bash
docker system prune -a
```

## 🔍 How It Works

### 1. Face Detection
- Uses **MediaPipe** for robust face detection
- Extracts face regions with margin for better accuracy

### 2. Data Augmentation
- **Horizontal flip** (50% chance)
- **Random brightness** adjustment (70%-130%)
- **Slight rotation** (±5 degrees)
- Ensures model robustness to lighting and pose variations

### 3. LBPH Recognition
- **Local Binary Patterns Histograms** algorithm
- Face images resized to 128×128 grayscale
- Model trained on augmented dataset
- Lower confidence score = better match

### 4. Threshold-based Authentication
- Confidence score must be below threshold for authorization
- Optimal threshold determined through automated testing
- Balances security (false positives) vs usability (false negatives)

## ⚙️ Configuration

Key configuration variables can be modified in the respective files:

| File | Variable | Description | Default |
|------|----------|-------------|---------|
| `dataset_capuring.py` | `person_name` | Name of the person | `"Radhey"` |
| `dataset_capuring.py` | `TOTAL_IMAGES` | Number of images to capture | `1500` |
| `dataset_capuring.py` | `TARGET_SIZE` | Image resize dimensions | `(128, 128)` |
| `train_model.py` | `MODEL_FILE` | Trained model filename | `'trainer.yml'` |
| `app.py` | `CONFIDENCE_THRESHOLD` | Recognition threshold | `85` |
| `app.py` | `NAMES` | ID-to-name mapping | `{1: "Radhey", 0: "Unknown"}` |

## 🐛 Troubleshooting

### Model Not Loaded
**Problem:** `trainer.yml` not found

**Solution:**
```bash
python train_model.py
```

### Access Denied for Known User
**Problem:** Legitimate user not recognized

**Solutions:**
1. Capture more diverse images (different angles, lighting, expressions)
2. Re-train the model
3. Adjust `CONFIDENCE_THRESHOLD` to a higher value

### Webcam Not Detected
**Problem:** Camera access denied or already in use

**Solutions:**
1. Allow camera permissions in your browser (for web app)
2. Close other applications using the webcam (Zoom, Teams, etc.)
3. Check camera device index in code (default is `0`)

### Docker Build Fails
**Problem:** Missing dependencies or incompatible versions

**Solution:**
```bash
# Rebuild with no cache
docker build --no-cache -t face-recog-app .
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Radhey Bansal**

- GitHub: [@radheybansal06](https://github.com/radheybansal06)

**Icey067**

- GitHub: [@Icey067](https://github.com/Icey067)

## 🙏 Acknowledgments

- [OpenCV](https://opencv.org/) - Computer vision library
- [MediaPipe](https://mediapipe.dev/) - Face detection framework
- [Flask](https://flask.palletsprojects.com/) - Web framework
- LBPH algorithm for face recognition

---

<div align="center">
  
**⭐ If you found this project helpful, please give it a star! ⭐**

</div>
