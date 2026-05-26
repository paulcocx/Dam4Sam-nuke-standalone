# main.py
import sys
import os
from PySide6.QtWidgets import QApplication

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from app_window import AppWindow
from styles import NUKE_STYLESHEET

if __name__ == '__main__':
    print("Spouštím aplikaci...")
    app = QApplication(sys.argv)
    app.setStyleSheet(NUKE_STYLESHEET)
    window = AppWindow()
    if not window.model_loaded:
        print("Aplikace se ukončuje kvůli chybě při nahrávání modelu.")
        sys.exit(1)
    window.show()
    sys.exit(app.exec())