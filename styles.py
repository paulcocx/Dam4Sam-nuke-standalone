# styles.py
NUKE_STYLESHEET = """
QWidget { background-color: #3E3E3E; color: #DCDCDC; font-size: 9pt; }
QMainWindow { background-color: #2A2A2A; }
QGroupBox { background-color: #4A4A4A; border: 1px solid #585858; border-radius: 3px; margin-top: 0.5em; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 3px; left: 10px; }
QPushButton { background-color: #535353; color: #DCDCDC; border: 1px solid #646464; padding: 5px; min-height: 15px; border-radius: 3px; }
QPushButton:hover { background-color: #606060; border: 1px solid #707070; }
QPushButton:pressed { background-color: #404040; }
QPushButton:disabled { background-color: #353535; color: #888888; }
QLabel { background-color: transparent; padding: 2px; }
ClickableLabel { background-color: #2A2A2A; border: 1px solid #585858; }
QProgressBar { border: 1px solid #585858; border-radius: 3px; text-align: center; color: #DCDCDC; }
QProgressBar::chunk { background-color: #0078D7; width: 10px; margin: 0.5px; }
"""