import sys
import os
from PySide6.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QVBoxLayout, QStackedWidget
)
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt
from ChoixLive import MainWindow        # ta page live
from ImageDetect import ImageDetectionWindow   # ta page image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IMG1_PATH = os.path.join(BASE_DIR, "src", "img1.png")

class Dashboard(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceSpeak AI")
        self.setFixedSize(800, 700)
        # self.setGeometry(100, 100, 500, 500)

        # --- STACK PRINCIPAL ---
        self.stack = QStackedWidget(self)
        layout = QVBoxLayout(self)
        layout.addWidget(self.stack)

        # --- PAGE 0 : Dashboard Home ---
        self.page_home = QWidget()
        self.setup_home_ui()
        self.stack.addWidget(self.page_home)

        # --- PAGE 1 : Live Detection ---
        self.page_live = MainWindow()
        self.page_live.closed.connect(self.go_home)
        self.stack.addWidget(self.page_live)

        # --- PAGE 2 : Image Detection ---
        self.page_image = ImageDetectionWindow()
        self.page_image.closed.connect(self.go_home)
        self.stack.addWidget(self.page_image)

    # -------------------------------------------------------

    def setup_home_ui(self):
        """PAGE D’ACCUEIL (Home Dashboard)"""
        bg_label = QLabel(self.page_home)
        pix = QPixmap(IMG1_PATH )
        bg_label.setPixmap(pix.scaled(800, 600, Qt.KeepAspectRatioByExpanding))
        bg_label.setGeometry(0, 0, 800, 600)

        # Bouton LIVE
        btn_live = QPushButton("LIVE DETECTION", self.page_home)
        btn_live.setGeometry(50, 200, 150, 50)
        btn_live.setStyleSheet("background-color:#00ffe0; border-radius:10px;")
        btn_live.clicked.connect(lambda: self.stack.setCurrentIndex(1))

        # Bouton IMAGE
        btn_image = QPushButton("IMAGE DETECTION", self.page_home)
        btn_image.setGeometry(610, 200, 150, 50)
        btn_image.setStyleSheet(
            "background-color:transparent; color:white; border:2px solid white; border-radius:10px;"
        )
        btn_image.clicked.connect(lambda: self.stack.setCurrentIndex(2))

    # -------------------------------------------------------

    def go_home(self):
        """Revenir à la page d'accueil"""
        self.stack.setCurrentIndex(0)


# ---------------------------------------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Dashboard()
    window.show()
    sys.exit(app.exec())
