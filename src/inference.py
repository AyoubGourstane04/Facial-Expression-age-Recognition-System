import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from age_utils import age_from_distribution

class FaceDetector:
    def __init__(self, emotion_model_path, age_model_path, cascade_path):
        self.emotion_model = load_model(emotion_model_path, compile=False)
        self.age_model = load_model(age_model_path, compile=False)
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise IOError(f"Error: '{cascade_path}' not found.")

        self.saved_age = None
        self.cap = None

    def start(self, mode):
        """mode: 'emotion', 'age', 'both'"""
        self.mode = mode
        self.saved_age = None
        self.cap = cv2.VideoCapture(0)

    def stop(self):
        if self.cap:
            self.cap.release()
            cv2.destroyAllWindows()

    def get_frame(self):
        """Capture frame, detect faces, return processed frame"""
        ret, frame = self.cap.read()
        if not ret:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        if len(faces) == 0:
            self.saved_age = None

        for (x, y, w, h) in faces:
            # --- Emotion ---
            if self.mode in ['emotion', 'both']:
                roi_gray = gray[y:y + h, x:x + w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi_emotion = roi_gray.astype('float32') / 255.0
                roi_emotion = np.expand_dims(roi_emotion, axis=0)
                roi_emotion = np.expand_dims(roi_emotion, axis=-1)
                preds = self.emotion_model.predict(roi_emotion, verbose=0)
                emotion = self.emotion_labels[np.argmax(preds)]
                
                cv2.putText(frame, f"Emotion: {emotion}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

            # --- Age ---
            if self.mode in ['age', 'both']:
                if self.saved_age is None:
                    face = frame[y:y + h, x:x + w]
                    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, (128, 128))
                    face_batch = np.expand_dims(face_resized, axis=0).astype('float32')
                    face_input = preprocess_input(face_batch)
                    model_output = self.age_model.predict(face_input, verbose=0)
                    age_distribution = model_output[0]
                    self.saved_age = int(age_from_distribution(age_distribution))

                cv2.putText(frame, f"Age: {self.saved_age}", (x, y + h + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        return frame
    
    def predict_image(self, frame, mode="both"):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        frame_out = frame.copy()
        
        # --- DYNAMIC SCALING CALCULATION ---
        # Get image dimensions
        img_h, img_w = frame.shape[:2]
        
        # Calculate a scaling factor based on image width
        # For a standard 800px image, factor is 1. For 4000px, factor is 5.
        s_factor = max(0.6, img_w / 800.0)

        font_scale = 0.9 * s_factor
        thickness = int(2 * s_factor)
        rect_thickness = int(3 * s_factor)
        
        # Offset for text so it doesn't overlap the box
        text_offset_y = int(30 * s_factor)
        # -----------------------------------

        self.saved_age = None  # reset age for image

        for (x, y, w, h) in faces:
            # --- Emotion ---
            if mode in ['emotion', 'both']:
                roi_gray = gray[y:y + h, x:x + w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi_emotion = roi_gray.astype('float32') / 255.0
                roi_emotion = np.expand_dims(roi_emotion, axis=0)
                roi_emotion = np.expand_dims(roi_emotion, axis=-1)
                preds = self.emotion_model.predict(roi_emotion, verbose=0)
                emotion = self.emotion_labels[np.argmax(preds)]
                
                # Check if text goes off-screen (top)
                text_y = y - 10
                if text_y < 0: text_y = y + h + text_offset_y # move to bottom if no space on top

                cv2.putText(frame_out, f"Emotion: {emotion}", (x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 0, 0), thickness)

            # --- Age ---
            if mode in ['age', 'both']:
                face = frame[y:y + h, x:x + w]
                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face_resized = cv2.resize(face_rgb, (128, 128))
                face_batch = np.expand_dims(face_resized, axis=0).astype('float32')
                face_input = preprocess_input(face_batch)
                model_output = self.age_model.predict(face_input, verbose=0)
                age_distribution = model_output[0]
                age_pred = int(age_from_distribution(age_distribution))

                # Position age text slightly below emotion or box
                cv2.putText(frame_out, f"Age: {age_pred}", (x, y + h + text_offset_y),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)

            cv2.rectangle(frame_out, (x, y), (x + w, y + h), (255, 0, 0), rect_thickness)

        return frame_out