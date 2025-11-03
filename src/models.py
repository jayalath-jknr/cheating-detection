"""
Data models for analysis results and utilities.
"""
from typing import List, Dict, Optional
import cv2
import numpy as np
import os
import logging
from datetime import datetime
from .config import AnalysisConfig

logger = logging.getLogger(__name__)


class MultiplePeopleAnalysis:
    """Analysis results for multiple people detection"""
    
    def __init__(self):
        self.detected = False
        self.confidence = 0.0
        self.detected_timestamps = []
    
    def add_detection(self, timestamp: float, confidence: float, image_path: str):
        self.detected = True
        self.confidence = max(self.confidence, confidence)
        self.detected_timestamps.append({
            "confidence": confidence,
            "image": image_path,  # Changed from "image_path" to "image"
            "timestamp": timestamp
        })


class EyeHeadTrackingAnalysis:
    """Analysis results for eye and head tracking"""
    
    def __init__(self):
        self.detected = False
        self.confidence = 0.0
        self.eye_tracking_flags = []
        self.head_tracking_flags = []
    
    def add_eye_tracking_flag(self, timestamp: float, confidence: float, image_path: str):
        self.detected = True
        self.confidence = max(self.confidence, confidence)
        self.eye_tracking_flags.append({
            "confidence": confidence,
            "image": image_path,  # Changed from "image_path" to "image"
            "timestamp": timestamp
        })
    
    def add_head_tracking_flag(self, timestamp: float, confidence: float, image_path: str):
        self.detected = True
        self.confidence = max(self.confidence, confidence)
        self.head_tracking_flags.append({
            "confidence": confidence,
            "image": image_path,  # Changed from "image_path" to "image"
            "timestamp": timestamp
        })


class MouthMovementAnalysis:
    """Analysis results for mouth movement detection"""
    
    def __init__(self):
        self.detected = False
        self.confidence = 0.0
        self.mouth_movement_flags = []
    
    def add_mouth_movement_flag(self, timestamp: float, confidence: float, image_path: str):
        self.detected = True
        self.confidence = max(self.confidence, confidence)
        self.mouth_movement_flags.append({
            "confidence": confidence,
            "image": image_path,
            "timestamp": timestamp
        })


class EmotionStressAnalysis:
    """Analysis results for emotion stress detection"""
    
    def __init__(self):
        self.detected = False
        self.confidence = 0.0
        self.emotion_stress_flags = []
    
    def add_emotion_stress_flag(self, timestamp: float, confidence: float, image_path: str):
        self.detected = True
        self.confidence = max(self.confidence, confidence)
        self.emotion_stress_flags.append({
            "confidence": confidence,
            "image": image_path,
            "timestamp": timestamp
        })


class BackgroundVoiceAnalysis:
    """Analysis results for background voice/noise detection"""
    
    def __init__(self):
        self.detected = False
        self.confidence = 0.0
        self.background_voice_flags = []
    
    def add_background_voice_flag(self, timestamp: float, confidence: float, image_path: str):
        self.detected = True
        self.confidence = max(self.confidence, confidence)
        self.background_voice_flags.append({
            "confidence": confidence,
            "image": image_path,
            "timestamp": timestamp
        })


class ImageEncoder:
    """Utility class for saving evidence images to files"""
    
    def __init__(self):
        self.evidence_folder = None
        self.image_counter = 0
    
    def setup_evidence_folder(self, base_path: str = "evidence"):
        """Setup folder structure for saving evidence images"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.evidence_folder = os.path.join(base_path, f"analysis_{timestamp}")
        
        # Create folders for all detection types
        folders = ["multiple_people", "eye_tracking", "head_tracking", "mouth_movement", "emotion_stress", "background_voice"]
        for folder in folders:
            os.makedirs(os.path.join(self.evidence_folder, folder), exist_ok=True)
        
        logger.info(f"Evidence folder created: {self.evidence_folder}")
        return self.evidence_folder
    
    def save_evidence_image(self, frame: np.ndarray, detection_type: str, timestamp: float) -> str:
        """Save frame as evidence image and return file path"""
        try:
            if self.evidence_folder is None:
                self.setup_evidence_folder()
            
            # Validate inputs
            if frame is None or frame.size == 0:
                logger.warning(f"Invalid frame for {detection_type} at {timestamp:.1f}s")
                return f"invalid_frame_{detection_type}_{timestamp:.1f}s"
            
            height, width = frame.shape[:2]
            
            # Resize if too large
            if width > AnalysisConfig.MAX_IMAGE_WIDTH:
                scale = AnalysisConfig.MAX_IMAGE_WIDTH / width
                new_width = AnalysisConfig.MAX_IMAGE_WIDTH
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))
            
            # Generate filename
            self.image_counter += 1
            filename = f"{detection_type}_{timestamp:.1f}s_{self.image_counter:04d}.jpg"
            
            # Ensure the subfolder exists
            subfolder = os.path.join(self.evidence_folder, detection_type)
            os.makedirs(subfolder, exist_ok=True)
            
            file_path = os.path.join(subfolder, filename)
            
            # Save image
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, AnalysisConfig.IMAGE_QUALITY]
            success = cv2.imwrite(file_path, frame, encode_params)
            
            if success:
                # Return relative path with forward slashes for cross-platform compatibility
                rel_path = os.path.relpath(file_path).replace('\\', '/')
                logger.debug(f"Saved {detection_type} image: {rel_path}")
                return rel_path
            else:
                logger.warning(f"cv2.imwrite failed for: {file_path}")
                return f"failed_to_save_{detection_type}_{timestamp:.1f}s"
                
        except Exception as e:
            logger.error(f"Error saving evidence image ({detection_type}, {timestamp:.1f}s): {e}")
            return f"error_saving_{detection_type}_{timestamp:.1f}s"


class ModelLoader:
    """Load AI models"""
    
    @staticmethod
    def load_yolo_model():
        logger.info("Loading optimized YOLO model for person detection")
        from ultralytics import YOLO
        model = YOLO('yolo11m.pt')  # Use nano model for faster processing
        model.overrides['classes'] = [0]  # Only detect persons
        model.overrides['verbose'] = False
        model.overrides['imgsz'] = 416  # Smaller input size for speed
        return model
    
    @staticmethod
    def load_face_mesh():
        logger.info("Loading MediaPipe Face Mesh")
        import mediapipe as mp
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=3,  # Detect up to 3 faces
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        return face_mesh
