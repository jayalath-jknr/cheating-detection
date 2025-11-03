"""
Detection classes for various types of interview integrity violations.
"""
import cv2
import numpy as np
import math
import logging
import librosa
import librosa.display
from collections import deque
from typing import Tuple, Optional
from scipy.spatial.distance import euclidean

from .config import AnalysisConfig

logger = logging.getLogger(__name__)


class MultiplePeopleDetector:
    """ULTRA-STRICT: Multiple people detection with temporal consistency"""
    
    def __init__(self, yolo_model, image_encoder):
        self.yolo_model = yolo_model
        self.image_encoder = image_encoder
        self.frame_counter = 0
        self.images_saved = 0
        
        # NEW: Temporal consistency tracking
        self.detection_history = deque(maxlen=10)  # Keep last 10 frame results
        self.consistent_multiple_count = 0  # Count of consecutive frames with multiple people
        self.last_violation_timestamp = None
    
    def calculate_overlap(self, box1, box2):
        """Calculate overlap ratio between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
        x_overlap = max(0, min(x2_1, x2_2) - max(x1_1, x1_2))
        y_overlap = max(0, min(y2_1, y2_2) - max(y1_1, y1_2))
        intersection = x_overlap * y_overlap
        
        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def calculate_box_stability(self, current_boxes, previous_boxes):
        """Check if detections are stable (not jumping around randomly)"""
        if not previous_boxes or not current_boxes:
            return True
        
        stable_detections = 0
        for curr_box in current_boxes:
            curr_center_x = (curr_box[0] + curr_box[2]) / 2
            curr_center_y = (curr_box[1] + curr_box[3]) / 2
            
            for prev_box in previous_boxes:
                prev_center_x = (prev_box[0] + prev_box[2]) / 2
                prev_center_y = (prev_box[1] + prev_box[3]) / 2
                
                # Calculate movement distance
                distance = math.sqrt((curr_center_x - prev_center_x)**2 + (curr_center_y - prev_center_y)**2)
                frame_diagonal = math.sqrt(curr_box[2]**2 + curr_box[3]**2)
                
                # If movement is small relative to frame size, it's stable
                if distance / frame_diagonal < AnalysisConfig.PERSON_STABILITY_THRESHOLD:
                    stable_detections += 1
                    break
        
        return stable_detections >= min(len(current_boxes), len(previous_boxes))
    
    def detect_multiple_people(self, frame: np.ndarray, timestamp: float) -> Tuple[bool, float, Optional[str]]:
        """ULTRA-STRICT: Multiple people detection with temporal consistency"""
        results = self.yolo_model(frame, verbose=False)
        
        frame_height, frame_width = frame.shape[:2]
        frame_area = frame_height * frame_width
        
        # Step 1: Ultra-strict initial filtering
        raw_detections = []
        all_boxes = []
        
        for result in results:
            if result.boxes is not None:
                for i, box in enumerate(result.boxes):
                    confidence = float(box.conf[0])
                    
                    # ULTRA-STRICT: Very high confidence required
                    if confidence >= AnalysisConfig.PERSON_CONFIDENCE_THRESHOLD:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        box_width = x2 - x1
                        box_height = y2 - y1
                        box_area = box_width * box_height
                        
                        # ULTRA-STRICT: Larger minimum size
                        size_ratio = box_area / frame_area
                        if size_ratio >= AnalysisConfig.PERSON_MIN_SIZE_RATIO:
                            # Additional filters for common false positives
                            aspect_ratio = box_width / box_height if box_height > 0 else 0
                            
                            # Filter out very wide or very narrow detections (likely not people)
                            if 0.3 <= aspect_ratio <= 2.0:  # People should have reasonable aspect ratio
                                raw_detections.append(confidence)
                                all_boxes.append([x1, y1, x2, y2])
                                
                                logger.info(f"🔍 ULTRA-STRICT detection {i+1} at {timestamp:.1f}s: "
                                           f"conf={confidence:.3f}, size_ratio={size_ratio:.3f}, aspect={aspect_ratio:.2f}")
        
        # Step 2: Remove overlapping detections
        unique_people = []
        unique_boxes = []
        
        for i, (conf, box_coords) in enumerate(zip(raw_detections, all_boxes)):
            is_duplicate = False
            
            for j, existing_box in enumerate(unique_boxes):
                overlap = self.calculate_overlap(box_coords, existing_box)
                if overlap > AnalysisConfig.PERSON_OVERLAP_THRESHOLD:
                    logger.info(f"❌ Removing duplicate at {timestamp:.1f}s: {overlap:.2f} overlap")
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_people.append(conf)
                unique_boxes.append(box_coords)
                logger.info(f"✅ Unique person {len(unique_people)} at {timestamp:.1f}s: conf={conf:.3f}")
        
        # Step 3: TEMPORAL CONSISTENCY CHECK
        current_count = len(unique_people)
        
        # Add current frame to history
        self.detection_history.append({
            'timestamp': timestamp,
            'count': current_count,
            'boxes': unique_boxes,
            'confidences': unique_people
        })
        
        # Check stability across recent frames
        if len(self.detection_history) >= 2:
            previous_boxes = self.detection_history[-2]['boxes']
            is_stable = self.calculate_box_stability(unique_boxes, previous_boxes)
            
            if not is_stable:
                logger.warning(f"⚠️ Unstable detection at {timestamp:.1f}s - likely false positive")
                current_count = 0  # Treat as no detection if unstable
        
        # Update consistency counter
        if current_count >= 2:
            self.consistent_multiple_count += 1
            logger.info(f"📊 Multiple people consistency: {self.consistent_multiple_count} consecutive frames")
        else:
            self.consistent_multiple_count = 0
        
        # TEMPORAL REQUIREMENT: Need multiple people in N consecutive frames
        temporal_violation = self.consistent_multiple_count >= AnalysisConfig.PERSON_TEMPORAL_CONSISTENCY
        
        # Only report violation if temporally consistent AND not too soon after last violation
        multiple_detected = False
        if temporal_violation:
            if (self.last_violation_timestamp is None or 
                (timestamp - self.last_violation_timestamp) > 30.0):  # Min 30s between violations
                multiple_detected = True
                self.last_violation_timestamp = timestamp
                logger.warning(f"🚨 CONFIRMED MULTIPLE PEOPLE at {timestamp:.1f}s: "
                             f"{current_count} people for {self.consistent_multiple_count} consecutive frames")
        
        max_confidence = max(unique_people) if unique_people else 0.0
        
        # Enhanced logging summary
        if current_count >= 2:
            logger.info(f"📈 Multiple detection summary at {timestamp:.1f}s: "
                       f"{current_count} people, consistency={self.consistent_multiple_count}, "
                       f"violation={multiple_detected}")
        
        image_path = None
        self.frame_counter += 1
        
        # Only save image for confirmed violations
        should_save = self.images_saved < AnalysisConfig.MAX_IMAGES_PER_CATEGORY
        
        if should_save and multiple_detected:
            image_path = self.image_encoder.save_evidence_image(frame, "multiple_people", timestamp)
            if image_path and not image_path.startswith("error") and not image_path.startswith("failed"):
                self.images_saved += 1
                logger.info(f"📸 VIOLATION Evidence saved: {image_path}")
        
        return multiple_detected, max_confidence, image_path


class AdvancedEyeTracker:
    """Advanced eye tracking for gaze direction and attention"""
    
    def __init__(self, face_mesh, image_encoder):
        self.face_mesh = face_mesh
        self.image_encoder = image_encoder
        self.total_off_screen_time = 0.0
        self.last_frame_off_screen = False
        self.gaze_history = deque(maxlen=30)
        self.images_saved = 0  # Track number of images saved
    
    def calculate_eye_gaze_direction(self, landmarks, frame_width, frame_height):
        """Calculate precise eye gaze direction"""
        try:
            # Get detailed eye landmarks for better accuracy
            left_eye_landmarks = [landmarks.landmark[i] for i in [
                33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
            ]]
            right_eye_landmarks = [landmarks.landmark[i] for i in [
                362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
            ]]
            
            # Calculate eye centers with higher precision
            left_eye_center = np.mean([[p.x * frame_width, p.y * frame_height] for p in left_eye_landmarks], axis=0)
            right_eye_center = np.mean([[p.x * frame_width, p.y * frame_height] for p in right_eye_landmarks], axis=0)
            
            # Get nose tip and bridge for reference
            nose_tip = landmarks.landmark[1]
            nose_bridge = landmarks.landmark[6]
            nose_point = [nose_tip.x * frame_width, nose_tip.y * frame_height]
            bridge_point = [nose_bridge.x * frame_width, nose_bridge.y * frame_height]
            
            # Calculate average eye center
            eye_center = (left_eye_center + right_eye_center) / 2
            
            # Calculate gaze vector relative to face orientation
            face_center = np.mean([nose_point, bridge_point], axis=0)
            gaze_vector = eye_center - face_center
            
            # Calculate horizontal and vertical gaze angles
            horizontal_angle = math.degrees(math.atan2(gaze_vector[0], abs(gaze_vector[1]) + 1e-6))
            vertical_angle = math.degrees(math.atan2(gaze_vector[1], abs(gaze_vector[0]) + 1e-6))
            
            # Calculate total gaze deviation
            total_angle = math.sqrt(horizontal_angle**2 + vertical_angle**2)
            
            # Determine if looking off-screen (more sensitive detection)
            off_screen = total_angle > AnalysisConfig.EYE_GAZE_ANGLE_THRESHOLD
            
            return off_screen, total_angle, horizontal_angle, vertical_angle
            
        except Exception as e:
            logger.warning(f"Eye gaze calculation failed: {e}")
            return False, 0.0, 0.0, 0.0
    
    def analyze_frame(self, frame, timestamp, frame_interval_seconds):
        """Analyze frame for eye tracking violations"""
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = self.face_mesh.process(rgb_frame)
        
        eye_violation = False
        confidence = 0.0
        image_path = None  # Initialize properly
        current_frame_off_screen = False
        
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                off_screen, total_angle, h_angle, v_angle = self.calculate_eye_gaze_direction(
                    face_landmarks, width, height
                )
                
                if off_screen:
                    current_frame_off_screen = True
                    # Accumulate off-screen time
                    self.total_off_screen_time += frame_interval_seconds
                    confidence = min(total_angle / 45.0, 1.0)  # Normalize to 0-1
                    
                    # Save evidence image VERY sparingly
                    should_save = (
                        len(self.gaze_history) % AnalysisConfig.EYE_TRACKING_IMAGE_FREQUENCY == 0 and
                        self.images_saved < AnalysisConfig.MAX_IMAGES_PER_CATEGORY
                    )
                    
                    if should_save:
                        image_path = self.image_encoder.save_evidence_image(frame, "eye_tracking", timestamp)
                        if image_path and not image_path.startswith("error") and not image_path.startswith("failed"):
                            self.images_saved += 1
                
                # Add to history for trend analysis
                self.gaze_history.append({
                    'timestamp': timestamp,
                    'angle': total_angle,
                    'off_screen': off_screen
                })
                break
        
        self.last_frame_off_screen = current_frame_off_screen
        return current_frame_off_screen, confidence, image_path
    
    def get_off_screen_percentage(self, total_video_duration):
        """Calculate percentage of time spent looking off-screen"""
        if total_video_duration <= 0:
            return 0.0
        return (self.total_off_screen_time / total_video_duration) * 100
    
    def exceeds_threshold(self, total_video_duration):
        """Check if off-screen percentage exceeds threshold"""
        percentage = self.get_off_screen_percentage(total_video_duration)
        return percentage > AnalysisConfig.EYE_OFF_SCREEN_PERCENTAGE_THRESHOLD


class AdvancedHeadTracker:
    """Advanced head tracking for pose and movement detection"""
    
    def __init__(self, face_mesh, image_encoder):
        self.face_mesh = face_mesh
        self.image_encoder = image_encoder
        self.head_turn_start_time = None
        self.previous_pose = None
        self.pose_history = deque(maxlen=20)
        self.head_turn_count = 0  # Track head turn detections
        self.images_saved = 0  # Track images saved
    
    def calculate_precise_head_pose(self, landmarks):
        """Calculate precise head pose with enhanced accuracy"""
        if not landmarks.landmark:
            return None
        
        try:
            # Get key facial landmarks for better pose estimation
            nose_tip = landmarks.landmark[1]
            nose_bridge = landmarks.landmark[6]
            chin = landmarks.landmark[175]
            left_eye_corner = landmarks.landmark[33]
            right_eye_corner = landmarks.landmark[263]
            left_mouth_corner = landmarks.landmark[61]
            right_mouth_corner = landmarks.landmark[291]
            forehead_center = landmarks.landmark[10]
            
            # Calculate face center more accurately
            face_center_x = (left_eye_corner.x + right_eye_corner.x + 
                           left_mouth_corner.x + right_mouth_corner.x) / 4
            face_center_y = (left_eye_corner.y + right_eye_corner.y + 
                           left_mouth_corner.y + right_mouth_corner.y) / 4
            
            # Enhanced yaw calculation (horizontal rotation)
            nose_deviation_x = nose_tip.x - face_center_x
            eye_line_slope = (right_eye_corner.y - left_eye_corner.y) / (right_eye_corner.x - left_eye_corner.x + 1e-6)
            yaw = math.degrees(math.atan2(nose_deviation_x * 3, 0.4)) + math.degrees(eye_line_slope * 2)
            
            # Enhanced pitch calculation (vertical rotation)
            nose_forehead_diff = forehead_center.y - nose_tip.y
            nose_chin_diff = chin.y - nose_tip.y
            pitch_ratio = nose_forehead_diff / (nose_chin_diff + 1e-6)
            pitch = math.degrees(math.atan2(pitch_ratio - 0.6, 0.4)) * 2
            
            # Calculate roll (tilting)
            eye_angle = math.degrees(math.atan2(
                right_eye_corner.y - left_eye_corner.y,
                right_eye_corner.x - left_eye_corner.x
            ))
            roll = eye_angle
            
            # Calculate total head deviation
            total_angle = math.sqrt(yaw**2 + pitch**2 + (roll**2 * 0.5))
            
            return {
                'yaw': yaw,
                'pitch': pitch,
                'roll': roll,
                'total_angle': total_angle
            }
            
        except Exception as e:
            logger.warning(f"Head pose calculation failed: {e}")
            return None
    
    def analyze_frame(self, frame, timestamp):
        """Analyze frame for head tracking violations"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = self.face_mesh.process(rgb_frame)
        
        head_violation = False
        confidence = 0.0
        image_path = None
        
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                head_pose = self.calculate_precise_head_pose(face_landmarks)
                
                if head_pose:
                    total_angle = head_pose['total_angle']
                    
                    # Check if head deviation exceeds threshold
                    if total_angle > AnalysisConfig.HEAD_MOVEMENT_THRESHOLD:
                        if self.head_turn_start_time is None:
                            self.head_turn_start_time = timestamp
                        
                        # Check if turn duration exceeds threshold 
                        turn_duration = timestamp - self.head_turn_start_time
                        if turn_duration >= AnalysisConfig.HEAD_TURN_DURATION_THRESHOLD:
                            head_violation = True
                            # IMPROVED: More realistic confidence calculation
                            confidence = min(max(total_angle / 90.0, 0.3), 1.0)  # Normalize between 0.3-1.0
                            
                            # Save evidence image
                            should_save = (
                                self.head_turn_count % AnalysisConfig.HEAD_TRACKING_IMAGE_FREQUENCY == 0 and
                                self.images_saved < AnalysisConfig.MAX_IMAGES_PER_CATEGORY
                            )
                            
                            if should_save:
                                image_path = self.image_encoder.save_evidence_image(frame, "head_tracking", timestamp)
                                if image_path and not image_path.startswith("error") and not image_path.startswith("failed"):
                                    self.images_saved += 1
                            
                            self.head_turn_count += 1
                    else:
                        self.head_turn_start_time = None
                    
                    # Add to pose history
                    self.pose_history.append({
                        'timestamp': timestamp,
                        'pose': head_pose,
                        'violation': total_angle > AnalysisConfig.HEAD_MOVEMENT_THRESHOLD
                    })
                    
                    self.previous_pose = head_pose
                break
        
        return head_violation, confidence, image_path


class MouthMovementTracker:
    """NEW: Tracks mouth movement for silent lip reading detection"""
    
    def __init__(self, face_mesh, image_encoder):
        self.face_mesh = face_mesh
        self.image_encoder = image_encoder
        self.previous_mouth_landmarks = None
        self.mouth_movement_start_time = None
        self.mouth_movement_history = deque(maxlen=30)
        self.images_saved = 0
    
    def calculate_mouth_movement(self, landmarks):
        """Calculate mouth movement intensity"""
        try:
            # Get mouth landmarks (outer lip contour)
            mouth_landmarks = [landmarks.landmark[i] for i in [
                61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318,
                14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311,
                310, 415, 308, 324, 318
            ]]
            
            # Calculate mouth center and width/height
            mouth_points = np.array([[p.x, p.y] for p in mouth_landmarks])
            mouth_center = np.mean(mouth_points, axis=0)
            
            # Calculate mouth opening (vertical distance)
            upper_lip = np.mean([landmarks.landmark[13].y, landmarks.landmark[14].y])
            lower_lip = np.mean([landmarks.landmark[17].y, landmarks.landmark[18].y])
            mouth_height = abs(lower_lip - upper_lip)
            
            # Calculate mouth width
            left_corner = landmarks.landmark[61]
            right_corner = landmarks.landmark[291]
            mouth_width = abs(right_corner.x - left_corner.x)
            
            return {
                'center': mouth_center,
                'height': mouth_height,
                'width': mouth_width,
                'landmarks': mouth_points
            }
            
        except Exception as e:
            logger.warning(f"Mouth movement calculation failed: {e}")
            return None
    
    def analyze_frame(self, frame, timestamp, audio_active=False):
        """Analyze frame for silent mouth movement"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = self.face_mesh.process(rgb_frame)
        
        mouth_violation = False
        confidence = 0.0
        image_path = None
        
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                current_mouth = self.calculate_mouth_movement(face_landmarks)
                
                if current_mouth and self.previous_mouth_landmarks:
                    # Calculate movement magnitude
                    movement = euclidean(current_mouth['center'], self.previous_mouth_landmarks['center'])
                    height_change = abs(current_mouth['height'] - self.previous_mouth_landmarks['height'])
                    width_change = abs(current_mouth['width'] - self.previous_mouth_landmarks['width'])
                    
                    total_movement = movement + height_change * 2 + width_change
                    
                    # Check if significant mouth movement without audio
                    if total_movement > AnalysisConfig.MOUTH_MOVEMENT_THRESHOLD and not audio_active:
                        if self.mouth_movement_start_time is None:
                            self.mouth_movement_start_time = timestamp
                        
                        # Check if silent movement duration exceeds threshold
                        movement_duration = timestamp - self.mouth_movement_start_time
                        if movement_duration >= AnalysisConfig.MOUTH_SILENT_DURATION_THRESHOLD:
                            mouth_violation = True
                            # IMPROVED: More realistic confidence calculation  
                            confidence = min(max(total_movement / 0.15, 0.2), 1.0)  # Normalize between 0.2-1.0
                            
                            # Save evidence image
                            should_save = (
                                len(self.mouth_movement_history) % AnalysisConfig.MOUTH_TRACKING_IMAGE_FREQUENCY == 0 and
                                self.images_saved < AnalysisConfig.MAX_IMAGES_PER_CATEGORY
                            )
                            
                            if should_save:
                                image_path = self.image_encoder.save_evidence_image(frame, "mouth_movement", timestamp)
                                if image_path and not image_path.startswith("error") and not image_path.startswith("failed"):
                                    self.images_saved += 1
                    else:
                        self.mouth_movement_start_time = None
                    
                    # Add to history
                    self.mouth_movement_history.append({
                        'timestamp': timestamp,
                        'movement': total_movement,
                        'audio_active': audio_active,
                        'violation': mouth_violation
                    })
                
                self.previous_mouth_landmarks = current_mouth
                break
        
        return mouth_violation, confidence, image_path


class EmotionStressDetector:
    """NEW: Detects prolonged stress emotions (fear/surprise)"""
    
    def __init__(self, face_mesh, image_encoder):
        self.face_mesh = face_mesh
        self.image_encoder = image_encoder
        self.stress_emotion_start_time = None
        self.emotion_history = deque(maxlen=50)
        self.images_saved = 0
    
    def detect_stress_emotions(self, landmarks):
        """Detect fear/surprise emotions from facial landmarks"""
        try:
            # Get key landmarks for emotion detection
            left_eyebrow_inner = landmarks.landmark[70]
            right_eyebrow_inner = landmarks.landmark[107]
            left_eye_upper = landmarks.landmark[159]
            right_eye_upper = landmarks.landmark[386]
            mouth_corners = [landmarks.landmark[61], landmarks.landmark[291]]
            mouth_center = landmarks.landmark[13]
            
            # Calculate eyebrow height (surprise indicator)
            eyebrow_height = abs(left_eyebrow_inner.y + right_eyebrow_inner.y) / 2
            
            # Calculate eye openness (surprise/fear indicator)
            left_eye_opening = abs(landmarks.landmark[159].y - landmarks.landmark[145].y)
            right_eye_opening = abs(landmarks.landmark[386].y - landmarks.landmark[374].y)
            eye_openness = (left_eye_opening + right_eye_opening) / 2
            
            # Calculate mouth expression
            mouth_corner_avg = (mouth_corners[0].y + mouth_corners[1].y) / 2
            mouth_expression = mouth_center.y - mouth_corner_avg
            
            # Simple emotion scoring (fear/surprise detection)
            surprise_score = 0.0
            fear_score = 0.0
            
            # High eyebrows and wide eyes = surprise
            if eyebrow_height < 0.3 and eye_openness > 0.02:
                surprise_score = min((0.3 - eyebrow_height) * 5 + eye_openness * 10, 1.0)
            
            # Wide eyes with tense mouth = fear
            if eye_openness > 0.015 and abs(mouth_expression) < 0.01:
                fear_score = min(eye_openness * 15 + (0.01 - abs(mouth_expression)) * 10, 1.0)
            
            stress_score = max(surprise_score, fear_score)
            emotion_type = "surprise" if surprise_score > fear_score else "fear"
            
            return stress_score, emotion_type
            
        except Exception as e:
            logger.warning(f"Emotion detection failed: {e}")
            return 0.0, "neutral"
    
    def analyze_frame(self, frame, timestamp):
        """Analyze frame for stress emotions"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = self.face_mesh.process(rgb_frame)
        
        emotion_violation = False
        confidence = 0.0
        image_path = None
        
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                stress_score, emotion_type = self.detect_stress_emotions(face_landmarks)
                
                # Check if stress emotion exceeds threshold
                if stress_score > AnalysisConfig.EMOTION_STRESS_THRESHOLD:
                    if self.stress_emotion_start_time is None:
                        self.stress_emotion_start_time = timestamp
                    
                    # Check if stress duration exceeds threshold
                    stress_duration = timestamp - self.stress_emotion_start_time
                    if stress_duration >= AnalysisConfig.EMOTION_STRESS_DURATION_THRESHOLD:
                        emotion_violation = True
                        confidence = stress_score
                        
                        # Save evidence image
                        should_save = (
                            len(self.emotion_history) % AnalysisConfig.EMOTION_TRACKING_IMAGE_FREQUENCY == 0 and
                            self.images_saved < AnalysisConfig.MAX_IMAGES_PER_CATEGORY
                        )
                        
                        if should_save:
                            image_path = self.image_encoder.save_evidence_image(frame, "emotion_stress", timestamp)
                            if image_path and not image_path.startswith("error") and not image_path.startswith("failed"):
                                self.images_saved += 1
                else:
                    self.stress_emotion_start_time = None
                
                # Add to history
                self.emotion_history.append({
                    'timestamp': timestamp,
                    'stress_score': stress_score,
                    'emotion_type': emotion_type,
                    'violation': emotion_violation
                })
                break
        
        return emotion_violation, confidence, image_path


class BackgroundAudioDetector:
    """NEW: Detects background voices and noise"""
    
    def __init__(self, image_encoder):
        self.image_encoder = image_encoder
        self.background_noise_start_time = None
        self.audio_history = deque(maxlen=100)
        self.baseline_energy = None
        self.images_saved = 0
    
    def extract_audio_from_video(self, video_path):
        """Extract audio track from video"""
        try:
            # Use librosa to load audio
            audio, sr = librosa.load(video_path, sr=22050)
            return audio, sr
        except Exception as e:
            logger.warning(f"Audio extraction failed: {e}")
            return None, None
    
    def analyze_audio_segment(self, audio_segment, sr, timestamp):
        """Analyze audio segment for background voices/noise"""
        try:
            if len(audio_segment) == 0:
                return False, 0.0, "No audio data"
            
            # Calculate RMS energy
            rms_energy = np.sqrt(np.mean(audio_segment**2))
            
            # Set baseline energy from first few seconds
            if self.baseline_energy is None and timestamp > 5.0:
                self.baseline_energy = rms_energy
            
            # Calculate spectral features
            stft = librosa.stft(audio_segment)
            spectral_centroids = librosa.feature.spectral_centroid(S=np.abs(stft))[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(S=np.abs(stft))[0]
            mfccs = librosa.feature.mfcc(y=audio_segment, sr=sr, n_mfcc=13)
            
            # Detect multiple speakers using spectral characteristics
            centroid_variation = np.std(spectral_centroids)
            rolloff_variation = np.std(spectral_rolloff)
            mfcc_variation = np.mean(np.std(mfccs, axis=1))
            
            # Background noise/voice detection logic
            background_score = 0.0
            detection_info = ""
            
            # High energy variation suggests multiple voices
            if self.baseline_energy and rms_energy > self.baseline_energy * 2:
                background_score += 0.3
                detection_info += "High energy variation; "
            
            # High spectral variation suggests multiple speakers
            if centroid_variation > 500:
                background_score += 0.4
                detection_info += "Multiple speaker characteristics; "
            
            # Unusual frequency patterns
            if rolloff_variation > 1000:
                background_score += 0.3
                detection_info += "Unusual frequency patterns; "
            
            background_detected = background_score > AnalysisConfig.BACKGROUND_VOICE_THRESHOLD
            
            return background_detected, background_score, detection_info.strip()
            
        except Exception as e:
            logger.warning(f"Audio analysis failed: {e}")
            return False, 0.0, f"Analysis error: {e}"
    
    def save_background_voice_evidence(self, video_path, timestamp):
        """Extract frame at timestamp and save as evidence"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return f"failed_to_open_video_{timestamp:.1f}s"
            
            # Seek to timestamp
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_number = int(timestamp * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                return f"failed_to_extract_frame_{timestamp:.1f}s"
            
            # Save the frame as evidence
            image_path = self.image_encoder.save_evidence_image(frame, "background_voice", timestamp)
            return image_path
            
        except Exception as e:
            logger.error(f"Error saving background voice evidence at {timestamp:.1f}s: {e}")
            return f"error_saving_background_voice_{timestamp:.1f}s"
    
    def analyze_audio_timeline(self, audio, sr, video_path, frame_duration=1.0):
        """Analyze entire audio timeline with image evidence"""
        violations = []
        
        if audio is None:
            return violations
        
        # Process audio in segments
        segment_length = int(sr * frame_duration)
        
        for i in range(0, len(audio), segment_length):
            timestamp = i / sr
            audio_segment = audio[i:i + segment_length]
            
            if len(audio_segment) < segment_length // 2:  # Skip very short segments
                continue
            
            background_detected, confidence, info = self.analyze_audio_segment(
                audio_segment, sr, timestamp
            )
            
            if background_detected:
                if self.background_noise_start_time is None:
                    self.background_noise_start_time = timestamp
                
                # Check if background noise duration exceeds threshold
                noise_duration = timestamp - self.background_noise_start_time
                if noise_duration >= AnalysisConfig.BACKGROUND_VOICE_DURATION_THRESHOLD:
                    # Save evidence image for this violation
                    should_save = self.images_saved < AnalysisConfig.MAX_IMAGES_PER_CATEGORY
                    image_path = None
                    
                    if should_save:
                        image_path = self.save_background_voice_evidence(video_path, timestamp)
                        if image_path and not image_path.startswith("error") and not image_path.startswith("failed"):
                            self.images_saved += 1
                    
                    if not image_path:
                        image_path = f"background_voice_detection_{timestamp:.1f}s"
                    
                    violations.append({
                        'timestamp': timestamp,
                        'confidence': confidence,
                        'image': image_path,
                        'duration': noise_duration
                    })
            else:
                self.background_noise_start_time = None
            
            # Add to history
            self.audio_history.append({
                'timestamp': timestamp,
                'energy': np.sqrt(np.mean(audio_segment**2)) if len(audio_segment) > 0 else 0,
                'background_detected': background_detected,
                'confidence': confidence
            })
        
        return violations

    def check_off_screen_percentage(self, percentage):
        """Check if off-screen percentage exceeds threshold"""
        return percentage > 20  # Threshold: 20%

    def check_head_deviation(self, angle):
        """Check if head deviation exceeds threshold"""
        return angle > 30  # Threshold: 30 degrees

    def check_turn_duration(self, duration):
        """Check if turn duration exceeds threshold"""
        return duration > 10  # Threshold: 10 seconds

    def check_silent_movement_duration(self, duration):
        """Check if silent movement duration exceeds threshold"""
        return duration > 5  # Threshold: 5 seconds

    def check_stress_duration(self, duration):
        """Check if stress duration exceeds threshold"""
        return duration > 10  # Threshold: 10 seconds

    def check_background_noise_duration(self, duration):
        """Check if background noise duration exceeds threshold"""
        return duration > 5  # Threshold: 5 seconds
