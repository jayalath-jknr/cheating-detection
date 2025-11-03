class AnalysisConfig:
    """Configuration for interview integrity detection"""
    
    # Person detection - ULTRA-STRICT to eliminate false positives
    PERSON_CONFIDENCE_THRESHOLD = 0.92  # Ultra-high confidence
    PERSON_MIN_SIZE_RATIO = 0.025  # Larger minimum size
    PERSON_OVERLAP_THRESHOLD = 0.4  # More strict overlap detection
    PERSON_TEMPORAL_CONSISTENCY = 3  # Must detect in 3+ consecutive frames
    PERSON_STABILITY_THRESHOLD = 0.3  # Max movement between frames for same person
    
    # Eye tracking thresholds
    EYE_GAZE_ANGLE_THRESHOLD = 25.0  # degrees for off-screen detection
    EYE_OFF_SCREEN_PERCENTAGE_THRESHOLD = 20.0  # >20% of total interview time
    
    # Head tracking thresholds
    HEAD_MOVEMENT_THRESHOLD = 30.0  # >30 degrees away from center
    HEAD_TURN_DURATION_THRESHOLD = 10.0  # >10 seconds continuous
    
    # Mouth movement thresholds
    MOUTH_MOVEMENT_THRESHOLD = 0.02  # Normalized lip distance change
    MOUTH_SILENT_DURATION_THRESHOLD = 5.0  # >5 seconds continuous movement
    
    # Emotion stress thresholds
    EMOTION_STRESS_THRESHOLD = 0.6  # Confidence threshold for fear/surprise
    EMOTION_STRESS_DURATION_THRESHOLD = 10.0  # >10 seconds continuous
    
    # Background voice/noise thresholds
    BACKGROUND_VOICE_THRESHOLD = 0.5  # Audio energy threshold
    BACKGROUND_VOICE_DURATION_THRESHOLD = 5.0  # >5 seconds continuous
    
    # Performance settings - Optimized for speed and fewer images
    SAMPLING_RATE = 2.0  # Process 2 frames per second (faster processing)
    IMAGE_QUALITY = 75   # Lower quality for faster saving
    MAX_IMAGE_WIDTH = 320  # Smaller images for faster processing
    
    # Image saving frequency (to prevent too many images) - OPTIMIZED
    MAX_IMAGES_PER_CATEGORY = 25  # Increased from 15 to 25 for better evidence
    EYE_TRACKING_IMAGE_FREQUENCY = 150  # Save every 150th off-screen detection
    HEAD_TRACKING_IMAGE_FREQUENCY = 10   # Save every 10th head turn detection (reduced frequency)
    MOUTH_TRACKING_IMAGE_FREQUENCY = 15  # Save every 15th mouth movement detection
    EMOTION_TRACKING_IMAGE_FREQUENCY = 20  # Save every 20th emotion detection
    
    # Detection sensitivity
    FACE_CONFIDENCE_THRESHOLD = 0.5
    EYE_TRACKING_SENSITIVITY = 0.4
    HEAD_TRACKING_SENSITIVITY = 0.5
    MOUTH_TRACKING_SENSITIVITY = 0.3
    EMOTION_TRACKING_SENSITIVITY = 0.6
