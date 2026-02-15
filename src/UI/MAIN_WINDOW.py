import cv2
import os
import numpy as np
from PySide6.QtWidgets import QWidget, QLabel, QVBoxLayout
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import QThread, Signal, Qt

from inference import FaceDetector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Models Path ---
EMOTION_MODEL_PATH = os.path.join(BASE_DIR, "Models", "emotion_model.h5")
AGE_MODEL_PATH     = os.path.join(BASE_DIR, "Models", "age_model_best.keras")
HAARCASCADE_PATH   = os.path.join(BASE_DIR, "src", "haarcascade_frontalface_default.xml")


class WebcamThread(QThread):
    frame_update = Signal(np.ndarray)
    def __init__(self, detector, mode):
        super().__init__()
        self.detector = detector
        self.mode = mode
        self.running = True

    def run(self):
        self.detector.start(self.mode)
        while self.running:
            frame = self.detector.get_frame()
            if frame is not None:
                self.frame_update.emit(frame)
        self.detector.stop()

    def stop(self):
        self.running = False
        self.quit()
        self.wait()


class MainWindow(QWidget):
    closed = Signal()

    def __init__(self, mode):
        super().__init__()
        self.setWindowTitle("Live Detection")
        self.setGeometry(100, 100, 800, 600)

        self.detector = FaceDetector(EMOTION_MODEL_PATH, AGE_MODEL_PATH, HAARCASCADE_PATH)
        self.thread = None
        self.mode = mode

        layout = QVBoxLayout(self)
        self.video_label = QLabel("Camera loading...")
        self.video_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_label)

        self.start_webcam()

    def start_webcam(self):
        if self.thread:
            self.thread.stop()
        self.thread = WebcamThread(self.detector, self.mode)
        self.thread.frame_update.connect(self.update_frame)
        self.thread.start()

    def update_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(img).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio
        ))

    def closeEvent(self, event):
        if self.thread:
            self.thread.stop()
        self.closed.emit()
        event.accept()
