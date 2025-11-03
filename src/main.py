"""
Main analyzer and FastAPI application.
"""
import cv2
import numpy as np
import logging
import time
import tempfile
import os
from typing import Dict, Tuple, List, Optional
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .config import AnalysisConfig
from .models import (
    MultiplePeopleAnalysis, EyeHeadTrackingAnalysis, MouthMovementAnalysis, 
    EmotionStressAnalysis, BackgroundVoiceAnalysis, ImageEncoder, ModelLoader
)
from .detectors import (
    MultiplePeopleDetector, AdvancedEyeTracker, AdvancedHeadTracker,
    MouthMovementTracker, EmotionStressDetector, BackgroundAudioDetector
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="Interview Integrity Analysis API",
    description="ENHANCED Multiple People Detection +  Exact Thresholds",
    version="2.0.4"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global models
yolo_model = None
face_mesh = None
emotion_model = None


class InterviewAnalyzer:
    """Main analyzer with ALL requirements + ENHANCED multiple people detection"""
    
    def __init__(self):
        global yolo_model, face_mesh
        
        self.yolo_model = yolo_model
        self.face_mesh = face_mesh
        self.image_encoder = ImageEncoder()
        
        # Initialize all detectors
        self.people_detector = MultiplePeopleDetector(self.yolo_model, self.image_encoder)
        self.eye_tracker = AdvancedEyeTracker(self.face_mesh, self.image_encoder)
        self.head_tracker = AdvancedHeadTracker(self.face_mesh, self.image_encoder)
        self.mouth_tracker = MouthMovementTracker(self.face_mesh, self.image_encoder)  # NEW
        self.emotion_detector = EmotionStressDetector(self.face_mesh, self.image_encoder)  # NEW
        self.audio_detector = BackgroundAudioDetector(self.image_encoder)  # NEW - with image encoder
    
    def analyze_video(self, video_path: str) -> Dict:
        """Analyze video according to ALL requirements - ENHANCED FILTERING"""
        logger.info(f"Starting complete interview integrity analysis: {video_path}")
        start_time = time.time()
        
        # Setup evidence folder
        evidence_folder = self.image_encoder.setup_evidence_folder()
        
        # Get video information
        fps, total_frames, duration = self.get_video_info(video_path)
        frame_interval = max(1, int(fps / AnalysisConfig.SAMPLING_RATE))
        
        logger.info(f"Video: {duration/60:.1f} min, {fps:.1f} FPS, analyzing every {frame_interval} frames")
        logger.info(f"EXACT thresholds + ENHANCED FILTERING: Eye >20%, Head >30°/>10s, Mouth >5s silent, Emotion >10s, Audio >5s")
        
        # Initialize analysis objects
        multiple_people_analysis = MultiplePeopleAnalysis()
        eye_head_tracking_analysis = EyeHeadTrackingAnalysis()
        mouth_movement_analysis = MouthMovementAnalysis()  # NEW - separated
        emotion_stress_analysis = EmotionStressAnalysis()  # NEW - separated
        background_voice_analysis = BackgroundVoiceAnalysis()  # NEW - renamed
        
        # NEW: Extract and analyze audio
        logger.info("Extracting and analyzing audio...")
        audio, sr = self.audio_detector.extract_audio_from_video(video_path)
        audio_violations = self.audio_detector.analyze_audio_timeline(audio, sr, video_path) if audio is not None else []
        
        # Add audio violations to analysis
        for violation in audio_violations:
            background_voice_analysis.add_background_voice_flag(
                violation['timestamp'],
                violation['confidence'],
                violation['image']  # Now includes saved image
            )
        
        # Process video frames
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        processed_frames = 0
        frame_interval_seconds = frame_interval / fps  # Time between analyzed frames
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    timestamp = frame_count / fps
                    processed_frames += 1
                    
                    # Determine if audio is active at this timestamp (simple energy-based detection)
                    audio_active = False
                    if audio is not None:
                        audio_start_idx = int(timestamp * sr)
                        audio_end_idx = int((timestamp + frame_interval_seconds) * sr)
                        if audio_end_idx <= len(audio):
                            audio_segment = audio[audio_start_idx:audio_end_idx]
                            if len(audio_segment) > 0:
                                audio_energy = np.sqrt(np.mean(audio_segment**2))
                                audio_active = audio_energy > 0.01  # Simple threshold
                    
                    # 1. ENHANCED Multiple people detection
                    try:
                        people_detected, people_conf, people_img = self.people_detector.detect_multiple_people(
                            frame, timestamp
                        )
                        if people_img:
                            multiple_people_analysis.add_detection(timestamp, people_conf, people_img)
                    except Exception as e:
                        logger.warning(f"People detection failed at {timestamp:.1f}s: {e}")
                    
                    # 2. Eye tracking (accumulate off-screen time)
                    try:
                        eye_off_screen, eye_conf, eye_img = self.eye_tracker.analyze_frame(
                            frame, timestamp, frame_interval_seconds
                        )
                        if eye_img:
                            eye_head_tracking_analysis.add_eye_tracking_flag(timestamp, eye_conf, eye_img)
                    except Exception as e:
                        logger.warning(f"Eye tracking failed at {timestamp:.1f}s: {e}")
                    
                    # 3. Head tracking (check duration threshold: >10s)
                    try:
                        head_violation, head_conf, head_img = self.head_tracker.analyze_frame(frame, timestamp)
                        if head_img:
                            eye_head_tracking_analysis.add_head_tracking_flag(timestamp, head_conf, head_img)
                    except Exception as e:
                        logger.warning(f"Head tracking failed at {timestamp:.1f}s: {e}")
                    
                    # 4. NEW: Mouth movement tracking (silent lip movement >5s)
                    try:
                        mouth_violation, mouth_conf, mouth_img = self.mouth_tracker.analyze_frame(
                            frame, timestamp, audio_active
                        )
                        if mouth_img:
                            mouth_movement_analysis.add_mouth_movement_flag(timestamp, mouth_conf, mouth_img)
                    except Exception as e:
                        logger.warning(f"Mouth tracking failed at {timestamp:.1f}s: {e}")
                    
                    # 5. NEW: Emotion stress detection (fear/surprise >10s)
                    try:
                        emotion_violation, emotion_conf, emotion_img = self.emotion_detector.analyze_frame(
                            frame, timestamp
                        )
                        if emotion_img:
                            emotion_stress_analysis.add_emotion_stress_flag(timestamp, emotion_conf, emotion_img)
                    except Exception as e:
                        logger.warning(f"Emotion detection failed at {timestamp:.1f}s: {e}")
                    
                    # Progress logging
                    if processed_frames % 50 == 0:
                        progress = (frame_count / total_frames) * 100
                        logger.info(f"Progress: {progress:.1f}%")
                
                frame_count += 1
        
        finally:
            cap.release()
        
        # Check eye tracking percentage threshold)
        if self.eye_tracker.exceeds_threshold(duration):
            # Add eye tracking violation with summary data
            eye_percentage = self.eye_tracker.get_off_screen_percentage(duration)
            max_confidence = max([g.get('angle', 0) / 45.0 for g in self.eye_tracker.gaze_history], default=0.0)
            max_confidence = min(max_confidence, 1.0)
            
            if not eye_head_tracking_analysis.eye_tracking_flags:
                eye_head_tracking_analysis.add_eye_tracking_flag(
                    duration / 2,
                    max_confidence,
                    f"Eye off-screen {eye_percentage:.1f}% of total time (threshold exceeded)"
                )
        
        # Generate results in exact format
        processing_time = time.time() - start_time
        results = self._generate_complete_results(
            multiple_people_analysis,
            eye_head_tracking_analysis,
            mouth_movement_analysis,  # NEW - separated
            emotion_stress_analysis,  # NEW - separated  
            background_voice_analysis,  # NEW - renamed
            processing_time,
            duration,
            processed_frames,
            evidence_folder
        )
        
        logger.info(f"Complete analysis completed in {processing_time:.2f} seconds")
        logger.info(f"Evidence images saved in: {evidence_folder}")
        logger.info(f"Images saved - Eye: {self.eye_tracker.images_saved}, Head: {self.head_tracker.images_saved}, People: {self.people_detector.images_saved}, Mouth: {self.mouth_tracker.images_saved}, Emotion: {self.emotion_detector.images_saved}, Background: {self.audio_detector.images_saved}")
        return results
    
    def get_video_info(self, video_path: str) -> Tuple[float, int, float]:
        """Get video information"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        cap.release()
        return fps, total_frames, duration
    
    def _generate_complete_results(self, people_analysis, eye_head_analysis, mouth_analysis, emotion_analysis, background_voice_analysis, processing_time, duration, processed_frames, evidence_folder):
        """Generate results in COMPLETE JSON format"""
        return {
            "multiple_people_detected": {
                "detected": people_analysis.detected,
                "confidence": round(people_analysis.confidence, 3),
                "detected_timestamps": people_analysis.detected_timestamps
            },
            "eye_head_tracking": {
                "detected": eye_head_analysis.detected,
                "confidence": round(eye_head_analysis.confidence, 3),
                "eye_tracking_flags": eye_head_analysis.eye_tracking_flags,
                "head_tracking_flags": eye_head_analysis.head_tracking_flags
            },
            # NEW: Separate mouth movement detection results
            "mouth_movement_tracking": {
                "detected": mouth_analysis.detected,
                "confidence": round(mouth_analysis.confidence, 3),
                "mouth_movement_flags": mouth_analysis.mouth_movement_flags
            },
            # NEW: Separate emotion stress detection results
            "emotion_stress_tracking": {
                "detected": emotion_analysis.detected,
                "confidence": round(emotion_analysis.confidence, 3),
                "emotion_stress_flags": emotion_analysis.emotion_stress_flags
            },
            # NEW: Background voice detection results (with images)
            "background_voice_detection": {
                "detected": background_voice_analysis.detected,
                "confidence": round(background_voice_analysis.confidence, 3),
                "background_voice_flags": background_voice_analysis.background_voice_flags
            },
            # Enhanced metadata
            "_metadata": {
                "processing_time": round(processing_time, 2),
                "video_duration": round(duration, 2),
                "processed_frames": processed_frames,
                "analysis_timestamp": datetime.now().isoformat(),
                "evidence_folder": evidence_folder,
                "total_images_saved": len(people_analysis.detected_timestamps) + 
                                    len(eye_head_analysis.eye_tracking_flags) + 
                                    len(eye_head_analysis.head_tracking_flags) +
                                    len(mouth_analysis.mouth_movement_flags) +
                                    len(emotion_analysis.emotion_stress_flags) +
                                    len(background_voice_analysis.background_voice_flags),
                "images_breakdown": {
                    "multiple_people": len(people_analysis.detected_timestamps),
                    "eye_tracking": len(eye_head_analysis.eye_tracking_flags), 
                    "head_tracking": len(eye_head_analysis.head_tracking_flags),
                    "mouth_movement": len(mouth_analysis.mouth_movement_flags),
                    "emotion_stress": len(emotion_analysis.emotion_stress_flags),
                    "background_voice": len(background_voice_analysis.background_voice_flags)
                },
                "detection_capabilities": [
                    "Multiple person detection (ENHANCED filtering)",
                    "Gaze off-screen tracking (>20% threshold)",
                    "Head turned tracking (>30° for >10s)",  
                    "Silent mouth movement (>5s)",          
                    "Emotion stress detection (fear/surprise >10s)",
                    "Background voice/noise detection (>5s)"
                ],
                "max_images_per_category": AnalysisConfig.MAX_IMAGES_PER_CATEGORY,
                "version": "2.0.4"  # ENHANCED DETECTION VERSION
            }
        }


# Load models on startup
@app.on_event("startup")
async def startup_event():
    global yolo_model, face_mesh
    try:
        logger.info("Loading AI models for complete interview integrity detection...")
        yolo_model = ModelLoader.load_yolo_model()
        face_mesh = ModelLoader.load_face_mesh()
        logger.info("All models loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise


@app.post("/analyze")
async def analyze_interview_video(file: UploadFile = File(...)):
    
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(
            status_code=400, 
            detail="Supported formats: MP4, AVI, MOV, MKV"
        )
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_file:
        try:
            logger.info(f"Processing ENHANCED interview video analysis: {file.filename}")
            content = await file.read()
            temp_file.write(content)
            temp_file.flush()
            
            # Run complete analysis
            analyzer = InterviewAnalyzer()
            results = analyzer.analyze_video(temp_file.name)
            
            logger.info("ENHANCED interview analysis finished successfully")
            return JSONResponse(content=results)
            
        except Exception as e:
            logger.error(f"ENHANCED analysis failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
        
        finally:
            try:
                os.unlink(temp_file.name)
            except:
                pass


@app.get("/")
async def root():
    return {
        "message": "Complete Interview Integrity Analysis API - ENHANCED FILTERING",
        "version": "2.0.4",
        "description": "Enhanced Multiple People Detection with Advanced False Positive Filtering",
        "capabilities": [
            "Multiple person detection (ENHANCED filtering - 85% confidence + overlap detection)",
            "Advanced eye tracking (>20% off-screen)",  
            "Precise head movement tracking (>30° for >10s)", 
            "Silent mouth movement detection (>5s)",         
            "Emotion stress pattern detection (fear/surprise >10s)",
            "Background voice/noise detection (>5s)",
            "Evidence image capture for all violations (25 max per category)"
        ],
        "input": "MP4/AVI/MOV/MKV video files",
        "output": "Complete JSON with all detection results and evidence",
        "requirements": "100% implemented with ENHANCED multiple people filtering"
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": all([yolo_model is not None, face_mesh is not None]),
        "timestamp": datetime.now().isoformat(),
        "ready_for_analysis": True,
        "detection_modules": [
            "YOLO person detection (ENHANCED - 85% confidence + overlap filtering)",
            "MediaPipe face mesh",
            "Eye gaze tracking",
            "Head pose estimation", 
            "Mouth movement analysis",
            "Emotion recognition",
            "Audio analysis"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
