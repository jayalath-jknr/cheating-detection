# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Set working directory
WORKDIR /app

# Install system dependencies for building wheels (including PortAudio headers)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       gcc \
       python3-dev \
       portaudio19-dev \
       libsndfile1-dev \
       ffmpeg \
       wget \
       # Add OpenCV dependencies
       libgl1-mesa-glx \
       libglib2.0-0 \
       libsm6 \
       libxext6 \
       libxrender-dev \
       libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first
COPY requirements.txt .

# Install Python dependencies (this will now allow PyAudio to build)
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Download the YOLO11m model
RUN wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt -O /app/yolo11m.pt && \
    echo "YOLO11m model downloaded successfully" && \
    ls -lh /app/yolo11m.pt

# Remove build-only packages to slim down the image (but keep wget for potential future use)
RUN apt-get purge -y --auto-remove \
       gcc \
       python3-dev \
       portaudio19-dev \
       libsndfile1-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY . .

# Create a non-root user
RUN useradd -m appuser

# Change ownership of the /app directory (including the downloaded model)
RUN chown -R appuser:appuser /app

USER appuser

# Set Python path to include the current directory so 'src' module can be found
ENV PYTHONPATH="/app:${PYTHONPATH}"

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
