# qt_utils.py - FINÁLNÍ VERZE S OPRAVOU VELIKOSTI OKNA

import numpy as np
import traceback
from PySide6.QtWidgets import QLabel, QSizePolicy
from PySide6.QtCore import Signal, Qt, QThread
from PySide6.QtGui import QImage, QPixmap


def numpy_to_qpixmap(numpy_image: np.ndarray) -> QPixmap:
    if numpy_image.dtype != np.uint8:
        if np.issubdtype(numpy_image.dtype, np.floating):
            numpy_image = (np.clip(numpy_image, 0, 1) * 255).astype(np.uint8)
        else:
            numpy_image = numpy_image.astype(np.uint8)

    height, width, channel = numpy_image.shape
    bytes_per_line = 3 * width
    q_image = QImage(numpy_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(q_image)


from PySide6.QtCore import Signal, Qt, QThread, QPointF
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor

class ClickableLabel(QLabel):
    clicked = Signal(int, int, Qt.MouseButton)
    dragged = Signal(int, int, Qt.MouseButtons)
    painting_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = None
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        # Zoom & Pan states
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)
        self._dragging = False
        self._drag_start = QPointF(0, 0)
        self._pan_start = QPointF(0, 0)

        # Brush state
        self.brush_mode = False
        self.brush_radius = 15
        self.brush_type_add = True  # True = Add, False = Erase
        self.mouse_cursor_pos = QPointF(-1000, -1000)
        self._painting = False

    def setPixmap(self, pixmap):
        self._pixmap = pixmap
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update()

    def update_painted_image(self, numpy_img: np.ndarray):
        pixmap = numpy_to_qpixmap(numpy_img)
        self.setPixmap(pixmap)

    def reset_view(self):
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)
        self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_F:
            self.reset_view()
            event.accept()
        else:
            super().keyPressEvent(event)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.mouse_cursor_pos = QPointF(-1000, -1000)
        self.update()
        super().leaveEvent(event)

    def get_image_coords(self, pos):
        if not self._pixmap or self._pixmap.isNull():
            return None
        pw = self._pixmap.width()
        ph = self._pixmap.height()
        scale_fit = min(self.width() / pw, self.height() / ph)
        if scale_fit <= 0: return None
        
        wx, wy = pos.x(), pos.y()
        ix = int((wx - self.width() / 2.0 - self.pan_offset.x()) / (scale_fit * self.zoom_factor) + pw / 2.0)
        iy = int((wy - self.height() / 2.0 - self.pan_offset.y()) / (scale_fit * self.zoom_factor) + ph / 2.0)
        return ix, iy

    def mousePressEvent(self, event):
        if not self._pixmap or self._pixmap.isNull(): return

        # Panning: Middle click or Left click + Alt
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.AltModifier):
            self._dragging = True
            self._drag_start = event.position()
            self._pan_start = QPointF(self.pan_offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        # Painting / Points
        coords = self.get_image_coords(event.position())
        if coords:
            ix, iy = coords
            pw = self._pixmap.width()
            ph = self._pixmap.height()
            if 0 <= ix < pw and 0 <= iy < ph:
                if self.brush_mode:
                    self._painting = True
                    self.clicked.emit(ix, iy, event.button())
                else:
                    self.clicked.emit(ix, iy, event.button())
                event.accept()

    def mouseMoveEvent(self, event):
        if self.brush_mode:
            self.mouse_cursor_pos = event.position()
            self.update()

        if self._dragging:
            delta = event.position() - self._drag_start
            self.pan_offset = self._pan_start + delta
            self.update()
            event.accept()
            return

        if self._painting:
            coords = self.get_image_coords(event.position())
            if coords:
                ix, iy = coords
                pw = self._pixmap.width()
                ph = self._pixmap.height()
                if 0 <= ix < pw and 0 <= iy < ph:
                    self.dragged.emit(ix, iy, event.buttons())
            event.accept()
            return

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and self._dragging):
            self._dragging = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return

        if self._painting:
            self._painting = False
            self.painting_finished.emit()
            event.accept()
            return

    def wheelEvent(self, event):
        if not self._pixmap or self._pixmap.isNull():
            super().wheelEvent(event)
            return

        zoom_step = 1.15
        old_zoom = self.zoom_factor
        if event.angleDelta().y() > 0:
            self.zoom_factor *= zoom_step
        else:
            self.zoom_factor /= zoom_step

        self.zoom_factor = max(1.0, min(self.zoom_factor, 30.0))

        # Zoom centering at mouse cursor
        wx, wy = event.position().x(), event.position().y()
        w_half = self.width() / 2.0
        h_half = self.height() / 2.0

        ratio = self.zoom_factor / old_zoom
        self.pan_offset.setX(wx - w_half - (wx - w_half - self.pan_offset.x()) * ratio)
        self.pan_offset.setY(wy - h_half - (wy - h_half - self.pan_offset.y()) * ratio)

        self.update()
        event.accept()

    def paintEvent(self, event):
        if not self._pixmap or self._pixmap.isNull():
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Clear background with Nuke theme dark gray
        painter.fillRect(self.rect(), QColor("#2A2A2A"))

        # Transform and center drawing
        w_half = self.width() / 2.0
        h_half = self.height() / 2.0
        painter.translate(w_half + self.pan_offset.x(), h_half + self.pan_offset.y())
        painter.scale(self.zoom_factor, self.zoom_factor)

        pw = self._pixmap.width()
        ph = self._pixmap.height()
        scale_fit = min(self.width() / pw, self.height() / ph)
        painter.scale(scale_fit, scale_fit)

        # Draw centered pixmap
        painter.drawPixmap(-pw // 2, -ph // 2, self._pixmap)
        painter.end()

        # Paint brush circle on top (unscaled screen space for sharpness)
        if self.brush_mode and self.underMouse() and self.mouse_cursor_pos.x() >= 0:
            painter2 = QPainter(self)
            painter2.setRenderHint(QPainter.RenderHint.Antialiasing)
            screen_radius = self.brush_radius * scale_fit * self.zoom_factor
            painter2.setPen(QPen(QColor(255, 255, 255, 200), 1, Qt.PenStyle.SolidLine))
            painter2.setBrush(QColor(0, 255, 0, 40) if self.brush_type_add else QColor(255, 0, 0, 40))
            painter2.drawEllipse(self.mouse_cursor_pos, screen_radius, screen_radius)
            painter2.end()

class Worker(QThread):
    result_ready = Signal(object)
    progress_updated = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.func(*self.args, **self.kwargs, progress_callback=self.progress_updated)
            self.result_ready.emit(result)
        except Exception as e:
            error_msg = f"Chyba ve workeru: {e}\n{traceback.format_exc()}"
            self.error_occurred.emit(error_msg)