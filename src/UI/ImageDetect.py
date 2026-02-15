import cv2
import numpy as np
import os
import sys

from PySide6.QtWidgets import (
    QWidget, QLabel, QPushButton, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QComboBox, QTextEdit, QFrame
)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt, Signal

# ───────────────────────────────────────────
# PATHS
# ───────────────────────────────────────────
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from inference import FaceDetector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EMOTION_MODEL_PATH = os.path.join(BASE_DIR, "Models", "emotion_model.h5")
AGE_MODEL_PATH     = os.path.join(BASE_DIR, "Models", "age_model_best.keras")
HAARCASCADE_PATH   = os.path.join(BASE_DIR, "src", "haarcascade_frontalface_default.xml")


# ───────────────────────────────────────────
# CLICKABLE FRAME (zone cliquable)
# ───────────────────────────────────────────
class ClickableFrame(QFrame):
    clicked = Signal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()


# ───────────────────────────────────────────
# MAIN WINDOW
# ───────────────────────────────────────────
class ImageDetectionWindow(QWidget):
    closed = Signal()

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Image Detection")
        self.setFixedSize(800, 800)
        self.setStyleSheet("background-color: #0F1B33; color: white;")

        self.detector = FaceDetector(
            EMOTION_MODEL_PATH,
            AGE_MODEL_PATH,
            HAARCASCADE_PATH
        )

        self.image = None

        main_layout = QVBoxLayout(self)
        main_layout.setAlignment(Qt.AlignTop)
        main_layout.setSpacing(18)

        # ───────────────────────────────────────
        # IMAGE IMPORT ZONE (CLIQUABLE)
        # ───────────────────────────────────────
        self.image_frame = ClickableFrame()
        self.image_frame.setFixedSize(750, 350)
        self.image_frame.setCursor(Qt.PointingHandCursor)
        self.image_frame.clicked.connect(self.load_image)

        self.image_frame.setStyleSheet("""
            ClickableFrame {
                border: 3px dashed #2D3E5F;
                background-color: #162447;
                border-radius: 16px;
            }
            ClickableFrame:hover {
                border-color: #4DA3FF;
                background-color: #1A2B4A;
            }
        """)

        frame_layout = QVBoxLayout(self.image_frame)

        self.image_label = QLabel("📷 Click to import image\nor drop it here")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
                color: #AAB7CF;
                font-size: 18px;
                font-weight: 500;
                margin-top: 10px;
        """)

        frame_layout.addWidget(self.image_label)
        main_layout.addWidget(self.image_frame, alignment=Qt.AlignCenter)

        # ───────────────────────────────────────
        # CONTROLS
        # ───────────────────────────────────────
        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(20)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Emotion", "Age", "Both"])
        self.combo_mode.setFixedWidth(180)
        self.combo_mode.setStyleSheet("""
        QComboBox { background-color: #2D5DA8; 
                    padding: 8px; 
                    border-radius: 8px; font-size: 16px; color: white; } 
        QComboBox::drop-down { border: none; }
                                      
        """)

        self.btn_start = QPushButton("Start Detection")
        self.btn_start.setFixedWidth(180)
        self.btn_start.setStyleSheet("""
            QPushButton {
                background-color: #4DA3FF;
                padding: 10px;
                border-radius: 10px;
                font-size: 18px;
                color: white;
            }
            QPushButton:hover {
                background-color: #6DB8FF;
            }
        """)
        self.btn_start.clicked.connect(self.start_detection)

        controls_layout.addWidget(self.combo_mode)
        controls_layout.addWidget(self.btn_start)
        main_layout.addLayout(controls_layout)

        # ───────────────────────────────────────
        # RESULT BOX
        # ───────────────────────────────────────
        self.result_box = QTextEdit()
        self.result_box.setFixedSize(800, 160)
        self.result_box.setReadOnly(True)
        self.result_box.setStyleSheet("""
            QTextEdit {
                background-color: #1B2B4A;
                border-radius: 12px;
                padding: 10px;
                font-size: 16px;
                color: #E3E9F1;
            }
        """)

        main_layout.addWidget(self.result_box, alignment=Qt.AlignCenter)

        # ───────────────────────────────────────
        # BACK BUTTON
        # ───────────────────────────────────────
        self.btn_back = QPushButton("⟵ Back")
        self.btn_back.setFixedWidth(100)
        self.btn_back.setStyleSheet("""
            QPushButton {
                background-color: #B30000;
                padding: 8px;
                border-radius: 8px;
                color: white;
            }
            QPushButton:hover {
                background-color: #D10000;
            }
        """)
        self.btn_back.clicked.connect(self.go_back)

        main_layout.addWidget(self.btn_back, alignment=Qt.AlignLeft)

    # ───────────────────────────────────────
    # LOAD IMAGE
    # ───────────────────────────────────────
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Image",
            "",
            "Images (*.jpg *.png *.jpeg)"
        )

        if not file_path:
            return

        img = cv2.imread(file_path)
        if img is None:
            QMessageBox.critical(self, "Error", "Failed to load image.")
            return

        self.image = img

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)

        self.image_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(
                self.image_frame.width(),
                self.image_frame.height(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    # ───────────────────────────────────────
    # START DETECTION
    # ───────────────────────────────────────
    def start_detection(self):
        if self.image is None:
            QMessageBox.warning(self, "Warning", "Please import an image first.")
            return

        mode = self.combo_mode.currentText().lower()
        result = self.detector.predict_image(self.image, mode)

        rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)

        self.image_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(
                self.image_frame.width(),
                self.image_frame.height(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

        self.result_box.append(f"✔ Detection done using mode: {mode.upper()}")

    # ───────────────────────────────────────
    def go_back(self):
        self.close()
        self.closed.emit()

    def closeEvent(self, event):
        self.closed.emit()
        event.accept()
