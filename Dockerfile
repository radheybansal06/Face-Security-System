FROM python:3.10-slim

# Install system dependencies needed by OpenCV/mediapipe (basic set)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside the container
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your project (app.py, index.html, trainer.yml, etc.)
COPY . .

# Flask will listen on 8080 (matches your app.py)
EXPOSE 8080

# Start your Flask app
CMD ["python", "app.py"]
