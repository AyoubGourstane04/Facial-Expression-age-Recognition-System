import sys
import os
from PySide6.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout, QLabel, QHBoxLayout
)
from PySide6.QtCore import QThread, Signal, Qt, Property, QRect, QEasingCurve, QPropertyAnimation
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QBrush
import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from inference import FaceDetector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Models Path ---
EMOTION_MODEL_PATH = os.path.join(BASE_DIR, "Models", "emotion_model.h5")
AGE_MODEL_PATH     = os.path.join(BASE_DIR, "Models", "age_model_best.keras")
HAARCASCADE_PATH   = os.path.join(BASE_DIR, "src", "haarcascade_frontalface_default.xml")


# ----- Toggle Switch Style iPhone -----
class ToggleSwitch(QWidget):
    toggled = Signal(bool)

    def __init__(self, parent=None, width=60):
        super().__init__(parent)
        self.setFixedSize(width, 28)
        self._checked = False
        self._circle_pos = 3

        self.animation = QPropertyAnimation(self, b"circle_pos")
        self.animation.setDuration(200)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)

        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        self.setChecked(not self._checked)

    def setChecked(self, state):
        self._checked = state
        self.start_animation()
        self.toggled.emit(self._checked)
        self.update()

    def start_animation(self):
        if self._checked:
            self.animation.setEndValue(self.width() - 26)
        else:
            self.animation.setEndValue(3)
        self.animation.start()

    def isChecked(self):
        return self._checked

    def get_circle_pos(self):
        return self._circle_pos

    def set_circle_pos(self, pos):
        self._circle_pos = pos
        self.update()

    circle_pos = Property(float, get_circle_pos, set_circle_pos)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        bg_color = QColor("#1E90FF") if self._checked else QColor("#7A8599")
        p.setBrush(QBrush(bg_color))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRect(0, 0, self.width(), self.height()), 14, 14)

        p.setBrush(QBrush(QColor("#FFFFFF")))
        p.drawEllipse(QRect(int(self._circle_pos), 3, 22, 22))

# ====================== Webcam Thread ============================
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


# ====================== Main Window ============================
class MainWindow(QWidget):
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Prediction Live")
        self.setGeometry(200, 100, 1000, 650)
        self.setStyleSheet("background-color: #0E1B32; color: white; font-size:20px; margin-bottom: 10px;")


        self.detector = FaceDetector(EMOTION_MODEL_PATH, AGE_MODEL_PATH, HAARCASCADE_PATH)
        self.thread = None

        self.main_layout = QVBoxLayout(self)
        

        # --- UI de choix ---
        self.choice_widget = QWidget()
        choice_layout = QVBoxLayout(self.choice_widget)
        choice_layout.setAlignment(Qt.AlignCenter)

        title = QLabel("Choisissez le mode de prédiction")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size:30px; font-weight:bold; color: #9EC9F5")
        choice_layout.addWidget(title)

        # Rows mode
        self.tog_age   = self.add_toggle_row(choice_layout, "Age Prediction")
        self.tog_emo   = self.add_toggle_row(choice_layout, "Emotion Prediction")
        self.tog_both  = self.add_toggle_row(choice_layout, "Both")
        # Exclusivité
        self.tog_age.toggled.connect(self.manage_exclusive)
        self.tog_emo.toggled.connect(self.manage_exclusive)
        self.tog_both.toggled.connect(self.manage_exclusive)

        # Bouton Start
        self.start_btn = QPushButton("Start")
        self.start_btn.setFixedWidth(200)
        self.start_btn.setStyleSheet(
            "background-color:#5599FF; padding:10px; border-radius:10px; font-size:22px; margin-top: 15px;"
        )
        self.start_btn.clicked.connect(self.choose_mode)
        choice_layout.addWidget(self.start_btn, alignment=Qt.AlignCenter)

        self.main_layout.addWidget(self.choice_widget)

        # --- Video label ---
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.hide()
        self.main_layout.addWidget(self.video_label)

    # Ligne avec label + toggle
    def add_toggle_row(self, parent_layout, text):
        row = QHBoxLayout()
        label = QLabel(text)
        label.setStyleSheet("font-size:20px;  color: #FFFFFF; margin-bottom: 6px;")
        row.addWidget(label)
        #row.addStretch()
        toggle = ToggleSwitch()
        row.addWidget(toggle)
        parent_layout.addLayout(row)
        return toggle

    # Exclusivité des modes
    def manage_exclusive(self):
        sender = self.sender()
        if sender.isChecked():
            if sender == self.tog_both:
                self.tog_age.setChecked(False)
                self.tog_emo.setChecked(False)
            elif sender == self.tog_age:
                self.tog_both.setChecked(False)
                self.tog_emo.setChecked(False)
            elif sender == self.tog_emo:
                self.tog_both.setChecked(False)
                self.tog_age.setChecked(False)

    # Démarrer
    def choose_mode(self):
        mode = None
        if self.tog_both.isChecked(): mode = 'both'
        elif self.tog_age.isChecked(): mode = 'age'
        elif self.tog_emo.isChecked(): mode = 'emotion'

        if mode is None:
            self.start_btn.setText("Sélectionner un mode ⚠️")
            return

        self.start_webcam(mode)

    def start_webcam(self, mode):
        self.choice_widget.hide()
        self.video_label.show()

        if self.thread:
            self.thread.stop()

        self.thread = WebcamThread(self.detector, mode)
        self.thread.frame_update.connect(self.update_frame)
        self.thread.start()

    def update_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.video_label.setPixmap(pixmap.scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio
        ))

    def closeEvent(self, event):
        if self.thread:
            self.thread.stop()
        self.closed.emit()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
