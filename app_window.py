import os
import re
import cv2
import json
import numpy as np
import traceback
import datetime
import socket
from PIL import Image
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QPushButton, QFileDialog,
                               QHBoxLayout, QMessageBox, QApplication, QProgressBar, QLabel,
                               QGroupBox, QFormLayout, QDoubleSpinBox,
                               QSlider, QListWidget, QListWidgetItem)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QColor, QIcon, QPainter, QBrush

from qt_utils import ClickableLabel, Worker, numpy_to_qpixmap
from image_utils import draw_points, draw_mask_overlay, convert_linear_to_srgb_numpy, MASK_COLORS
from dam_tracker_wrapper import DAMTrackerWrapper


def log_error_to_file(error_msg):
    log_path = "error_log.txt"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"--- ERROR at {timestamp} ---\n")
        f.write(error_msg)
        f.write("\n\n")
    print(f"Error logged to file: {log_path}")


def send_command_to_nuke(command, port=65432):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect(('127.0.0.1', port))
            s.sendall(command.encode('utf-8'))
        return True, f"Command successfully sent to Nuke (via port {port})."
    except ConnectionRefusedError:
        return False, f"Error: Connection to Nuke on port {port} was refused.\n\nThe server might not be running or is blocked by a firewall."
    except Exception as e:
        return False, f"An unexpected error occurred while communicating with Nuke on port {port}:\n{e}"


class AppWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Segmentation and Tracking (SAM-1 + SAM-2)")
        self.setGeometry(100, 100, 1200, 950)

        # Cache and timeline states
        self.frame_cache = {}
        self.current_frame_idx = 0
        self.nuke_port = 65432

        # Setup playback timer
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(100)  # Play at ~10 FPS
        self.play_timer.timeout.connect(self.play_next_frame)

        self.media_state = self._get_initial_media_state()
        self.model_loaded = False
        self.worker = None

        try:
            from dam4sam_wrapper import DAM4SAMWrapper
            self.interaction_wrapper = DAM4SAMWrapper()
            self.tracker_wrapper = DAMTrackerWrapper()
            self.model_loaded = True
        except Exception as e:
            error_details = f"Failed to load models.\n{e}\n{traceback.format_exc()}"
            log_error_to_file(error_details)
            QMessageBox.critical(self, "Model Loading Error",
                                 "A critical error occurred. See 'error_log.txt' for details.")
            return

        self._create_main_layout()
        self._check_and_load_from_nuke()
        self.update_ui_states()

    def get_cached_frame(self, filepath, par=1.0):
        key = (filepath, par)
        if key in self.frame_cache:
            return self.frame_cache[key]
        frame = self._process_frame_for_display(filepath, par)
        # Prevent memory leak by bounding cache size to 150 frames
        if len(self.frame_cache) > 150:
            first_key = next(iter(self.frame_cache))
            self.frame_cache.pop(first_key)
        self.frame_cache[key] = frame
        return frame

    def _get_initial_media_state(self):
        return {
            "original_image_for_display": None,
            "base_filename": "",
            "sequence_paths": [],
            "current_mask": None,
            "stored_masks": [],
            "points": [],
            "point_labels": [],
            "current_point_type": 1,
            "last_output_path": None,
            "brush_fg": None,
            "brush_bg": None
        }

    def _create_main_layout(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)

        # Step 1: Load group
        upload_group = QGroupBox("Step 1: Load & Info")
        upload_layout = QFormLayout()
        self.btn_load = QPushButton("Load Media...")
        self.btn_load.clicked.connect(self.load_media_action)
        self.info_label = QLabel("Load an image or the first frame of a sequence.")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.par_spinbox = QDoubleSpinBox()
        self.par_spinbox.setRange(0.1, 10.0)
        self.par_spinbox.setSingleStep(0.1)
        self.par_spinbox.setValue(1.0)
        upload_layout.addRow(self.btn_load)
        upload_layout.addRow(self.info_label)
        upload_layout.addRow("Pixel Aspect Ratio:", self.par_spinbox)
        upload_group.setLayout(upload_layout)
        main_layout.addWidget(upload_group)

        # Horizontal splits
        interaction_layout = QHBoxLayout()

        # Left Column: Viewport + Timeline + Nav Help
        left_column = QVBoxLayout()
        self.image_label = ClickableLabel()
        self.image_label.setObjectName("ClickableLabel")
        self.image_label.clicked.connect(self.image_click_handler)
        self.image_label.dragged.connect(self.brush_drag_handler)
        self.image_label.painting_finished.connect(self.brush_finished_handler)
        left_column.addWidget(self.image_label, 1)

        # Navigation Help
        nav_help = QLabel("🔍 Scroll Wheel: Zoom | ✋ Middle Mouse Drag / Alt+Left Drag: Pan | ⌨ 'F' Key: Fit View")
        nav_help.setStyleSheet("color: #888888; font-size: 8pt;")
        nav_help.setAlignment(Qt.AlignCenter)
        left_column.addWidget(nav_help)

        # Timeline Layout
        timeline_layout = QHBoxLayout()
        self.btn_prev_frame = QPushButton("⏮")
        self.btn_prev_frame.clicked.connect(self.prev_frame_action)
        self.btn_play_pause = QPushButton("▶ Play")
        self.btn_play_pause.clicked.connect(self.toggle_play_pause_action)
        self.btn_next_frame = QPushButton("⏭")
        self.btn_next_frame.clicked.connect(self.next_frame_action)
        
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self.slider_frame_changed)
        
        self.frame_label = QLabel("Frame 1 / 1")
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setMinimumWidth(80)
        
        timeline_layout.addWidget(self.btn_prev_frame)
        timeline_layout.addWidget(self.btn_play_pause)
        timeline_layout.addWidget(self.btn_next_frame)
        timeline_layout.addWidget(self.frame_slider)
        timeline_layout.addWidget(self.frame_label)
        left_column.addLayout(timeline_layout)

        interaction_layout.addLayout(left_column, 3)

        # Right Column: Tools & Mask Management
        tools_layout = QVBoxLayout()
        tools_group = QGroupBox("Step 2: Interactive Mask")
        tools_form_layout = QFormLayout()

        # Interaction Mode Toggle Buttons
        mode_layout = QHBoxLayout()
        self.btn_mode_point = QPushButton("📍 Point Mode")
        self.btn_mode_point.clicked.connect(lambda: self.set_interaction_mode("point"))
        self.btn_mode_brush = QPushButton("🖌️ Brush Mode")
        self.btn_mode_brush.clicked.connect(lambda: self.set_interaction_mode("brush"))
        mode_layout.addWidget(self.btn_mode_point)
        mode_layout.addWidget(self.btn_mode_brush)

        self.btn_fg = QPushButton("Foreground Point (FG)")
        self.btn_fg.clicked.connect(lambda: self.set_point_type(1))
        self.btn_bg = QPushButton("Background Point (BG)")
        self.btn_bg.clicked.connect(lambda: self.set_point_type(0))

        points_buttons_layout = QHBoxLayout()
        self.btn_undo = QPushButton("Undo Point")
        self.btn_undo.clicked.connect(self.undo_last_point_action)
        self.btn_clear_points = QPushButton("Clear Points")
        self.btn_clear_points.clicked.connect(self.clear_points_action)
        points_buttons_layout.addWidget(self.btn_undo)
        points_buttons_layout.addWidget(self.btn_clear_points)

        # Brush Controls
        self.brush_size_slider = QSlider(Qt.Horizontal)
        self.brush_size_slider.setRange(2, 100)
        self.brush_size_slider.setValue(15)
        self.brush_size_slider.valueChanged.connect(lambda v: self.brush_size_label.setText(f"Brush Size: {v}px"))
        self.brush_size_label = QLabel("Brush Size: 15px")

        self.btn_clear_brush = QPushButton("🧹 Clear Brush")
        self.btn_clear_brush.clicked.connect(self.clear_brush_action)

        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(10, 90)
        self.opacity_slider.setValue(50)
        self.opacity_slider.valueChanged.connect(self.update_display)

        tools_form_layout.addRow("Tool Mode:", mode_layout)
        tools_form_layout.addRow(self.btn_fg, self.btn_bg)
        tools_form_layout.addRow(points_buttons_layout)
        tools_form_layout.addRow(self.brush_size_label, self.brush_size_slider)
        tools_form_layout.addRow(self.btn_clear_brush)
        tools_form_layout.addRow("Mask Opacity:", self.opacity_slider)
        tools_group.setLayout(tools_form_layout)
        tools_layout.addWidget(tools_group)

        # Step 3: Mask management
        storage_group = QGroupBox("Step 3: Mask Management")
        storage_layout = QVBoxLayout()
        self.mask_list = QListWidget()
        self.mask_list.setMaximumHeight(120)
        self.mask_list.currentItemChanged.connect(self.update_ui_states)
        self.btn_add_mask = QPushButton("✅ Add Mask to Stack")
        self.btn_add_mask.clicked.connect(self.add_mask_action)

        mask_buttons_layout = QHBoxLayout()
        self.btn_delete_mask = QPushButton("❌ Delete Selected")
        self.btn_delete_mask.clicked.connect(self.delete_selected_mask_action)
        self.btn_clear_all = QPushButton("❌ Clear All")
        self.btn_clear_all.clicked.connect(self.clear_all_masks_action)

        mask_buttons_layout.addWidget(self.btn_delete_mask)
        mask_buttons_layout.addWidget(self.btn_clear_all)
        storage_layout.addWidget(self.btn_add_mask)
        storage_layout.addWidget(QLabel("Stored Masks:"))
        storage_layout.addWidget(self.mask_list)
        storage_layout.addLayout(mask_buttons_layout)
        storage_group.setLayout(storage_layout)
        tools_layout.addWidget(storage_group)
        tools_layout.addStretch()

        interaction_layout.addLayout(tools_layout, 1)
        main_layout.addLayout(interaction_layout, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        run_layout = QHBoxLayout()
        self.btn_run_matting = QPushButton("🚀 Step 4: Start Tracking & Save")
        self.btn_run_matting.clicked.connect(self.run_tracking_action)
        self.btn_load_to_nuke = QPushButton("📥 Load Result to Nuke")
        self.btn_load_to_nuke.clicked.connect(self.load_result_to_nuke_action)
        self.btn_load_to_nuke.setVisible(False)
        run_layout.addWidget(self.btn_run_matting)
        run_layout.addWidget(self.btn_load_to_nuke)
        main_layout.addLayout(run_layout)

        self.set_point_type(1)
        self.set_interaction_mode("point")

    def set_interaction_mode(self, mode):
        if mode == "point":
            self.image_label.brush_mode = False
            self.btn_mode_point.setStyleSheet("background-color: #0078D7; font-weight: bold; color: white;")
            self.btn_mode_brush.setStyleSheet("")
        else:
            self.image_label.brush_mode = True
            self.btn_mode_brush.setStyleSheet("background-color: #0078D7; font-weight: bold; color: white;")
            self.btn_mode_point.setStyleSheet("")
        self.image_label.update()

    def brush_drag_handler(self, x, y, buttons):
        state = self.media_state
        if state["original_image_for_display"] is None: return

        r = self.brush_size_slider.value()
        self.image_label.brush_radius = r

        is_fg = (state["current_point_type"] == 1)
        self.image_label.brush_type_add = is_fg

        target_mask = state["brush_fg"] if is_fg else state["brush_bg"]

        prev_coord = getattr(self, "_prev_brush_coord", None)
        if prev_coord is not None:
            cv2.line(target_mask, prev_coord, (x, y), 1, thickness=r * 2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(target_mask, (x, y), r, 1, -1)

        self._prev_brush_coord = (x, y)
        self.combine_prediction_and_brush()
        
        # Throttle redraw updates during active drag moves to maintain fluid GUI response
        import time
        now = time.time()
        last_update = getattr(self, "_last_drag_update_time", 0.0)
        if now - last_update > 0.033:  # limit rendering to ~30 FPS during dragging
            self.update_display()
            self._last_drag_update_time = now

    def brush_finished_handler(self):
        self._prev_brush_coord = None
        self.run_prediction()

    def clear_brush_action(self):
        state = self.media_state
        if state["brush_fg"] is not None:
            state["brush_fg"].fill(0)
            state["brush_bg"].fill(0)
        self._prev_brush_coord = None
        self.run_prediction()
        self.update_display()

    def combine_prediction_and_brush(self, sam_mask=None):
        state = self.media_state
        if state["original_image_for_display"] is None: return

        if sam_mask is None:
            sam_mask = getattr(self, "_last_sam_mask", None)
            if sam_mask is None:
                sam_mask = np.zeros(state["original_image_for_display"].shape[:2], dtype=np.uint8)

        if state["brush_fg"] is not None and state["brush_bg"] is not None:
            state["current_mask"] = ((sam_mask.astype(bool) | state["brush_fg"].astype(bool)) & ~state["brush_bg"].astype(bool)).astype(np.uint8)
        else:
            state["current_mask"] = sam_mask.copy()

    def prev_frame_action(self):
        if not self.media_state["sequence_paths"]: return
        idx = max(0, self.current_frame_idx - 1)
        self.frame_slider.setValue(idx)

    def next_frame_action(self):
        if not self.media_state["sequence_paths"]: return
        idx = min(len(self.media_state["sequence_paths"]) - 1, self.current_frame_idx + 1)
        self.frame_slider.setValue(idx)

    def toggle_play_pause_action(self):
        if not self.media_state["sequence_paths"]: return
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.btn_play_pause.setText("▶ Play")
            
            # Immediately load the active frame into SAM predictor when paused so it's ready for segmenting
            filepath = self.media_state["sequence_paths"][self.current_frame_idx]
            par_value = self.par_spinbox.value()
            self.media_state["original_image_for_display"] = self.get_cached_frame(filepath, par=par_value)
            self.interaction_wrapper.set_image(self.media_state["original_image_for_display"])
            self.run_prediction()
            self.update_display()
        else:
            self.play_timer.start()
            self.btn_play_pause.setText("⏸ Pause")

    def play_next_frame(self):
        if not self.media_state["sequence_paths"]: return
        idx = self.current_frame_idx + 1
        if idx >= len(self.media_state["sequence_paths"]):
            idx = 0  # loop sequence
        self.frame_slider.setValue(idx)

    def slider_frame_changed(self, value):
        if not self.media_state["sequence_paths"]: return
        self.current_frame_idx = value
        self.frame_label.setText(f"Frame {self.current_frame_idx + 1} / {len(self.media_state['sequence_paths'])}")

        filepath = self.media_state["sequence_paths"][self.current_frame_idx]
        par_value = self.par_spinbox.value()
        
        # Load from cache (extremely fast CPU-wise)
        self.media_state["original_image_for_display"] = self.get_cached_frame(filepath, par=par_value)
        
        # Only initialize SAM and predict if there are active points or brush strokes (avoid heavy model lags)
        has_active_inputs = bool(self.media_state["points"]) or (
            self.media_state["brush_fg"] is not None and np.sum(self.media_state["brush_fg"]) > 0
        ) or (
            self.media_state["brush_bg"] is not None and np.sum(self.media_state["brush_bg"]) > 0
        )

        if not self.play_timer.isActive() and has_active_inputs:
            self.interaction_wrapper.set_image(self.media_state["original_image_for_display"])
            self.run_prediction()
        else:
            # If playing or has no input, just update the viewport (takes less than 1ms with uint8 blending)
            self.update_display()

    def load_media_action(self, filepath=None):
        if not filepath or isinstance(filepath, bool):
            filepath, _ = QFileDialog.getOpenFileName(self, "Select Image, Sequence or Video", "",
                                                      "Media Files (*.png *.jpg *.jpeg *.exr *.mp4 *.mov)")
        if not filepath or isinstance(filepath, bool): return

        self.clear_all_action()
        try:
            frame_to_load_for_display = filepath
            directory, filename = os.path.dirname(filepath), os.path.basename(filepath)
            ext_lower = os.path.splitext(filename)[1].lower()
            match = re.match(r"^(.*?)[\._]?(\d+)(\.[^.]+)$", filename)

            # Video handling
            if ext_lower in ['.mp4', '.mov']:
                self.info_label.setText("Extracting video frames... please wait.")
                QApplication.processEvents()
                self.media_state["sequence_paths"] = self._extract_video_to_sequence(filepath)
                self.media_state["base_filename"] = filename
                self.info_label.setText(f"Loaded Video: {filename} ({len(self.media_state['sequence_paths'])} frames)")
                frame_to_load_for_display = self.media_state["sequence_paths"][0]

            # Sequence handling
            elif match:
                prefix, number_str, ext = match.groups()
                num_padding = len(number_str)
                pattern_str = f"^{re.escape(prefix)}[\\._]?(\\d{{{num_padding}}}){re.escape(ext)}$"
                pattern = re.compile(pattern_str)
                all_files = sorted(os.listdir(directory))
                self.media_state["sequence_paths"] = [os.path.join(directory, f) for f in all_files if pattern.match(f)]
                if not self.media_state["sequence_paths"]: self.media_state["sequence_paths"] = [filepath]
                self.media_state["base_filename"] = f"{prefix}.{'#' * num_padding}{ext}"
                self.info_label.setText(
                    f"Loaded Sequence: {prefix}...{ext} ({len(self.media_state['sequence_paths'])} frames)")

            # Single Image handling
            else:
                self.media_state["sequence_paths"].append(filepath)
                self.media_state["base_filename"] = os.path.splitext(filename)[0]
                self.info_label.setText(f"Loaded Image: {filename}")

            par_value = self.par_spinbox.value()
            self.media_state["original_image_for_display"] = self.get_cached_frame(frame_to_load_for_display, par=par_value)
            
            # Setup dynamic timeline slider
            total_frames = len(self.media_state["sequence_paths"])
            self.frame_slider.setRange(0, total_frames - 1)
            self.frame_slider.setValue(0)
            self.frame_label.setText(f"Frame 1 / {total_frames}")
            self.current_frame_idx = 0

            # Brush canvasses
            h, w = self.media_state["original_image_for_display"].shape[:2]
            self.media_state["brush_fg"] = np.zeros((h, w), dtype=np.uint8)
            self.media_state["brush_bg"] = np.zeros((h, w), dtype=np.uint8)
            self._prev_brush_coord = None
            self._last_sam_mask = None

            self.interaction_wrapper.set_image(self.media_state["original_image_for_display"])
            self.update_display()
        except Exception as e:
            log_error_to_file(f"Error loading file '{filepath}':\n{e}\n{traceback.format_exc()}")
            QMessageBox.critical(self, "Loading Error", "An error occurred. See 'error_log.txt' for details.")
            self.clear_all_action()

    def run_tracking_action(self):
        if not self.media_state["stored_masks"]:
            QMessageBox.warning(self, "No Masks", "Please create and add at least one mask before tracking.")
            return
        
        num_masks = len(self.media_state["stored_masks"])
        track_separately = False
        
        if num_masks > 1:
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("Volba režimu sledování")
            msg_box.setText(f"Máš uložené {num_masks} masky. Jak je chceš spočítat?")
            
            btn_sep = msg_box.addButton("Spočítat každou zvlášť", QMessageBox.ActionRole)
            btn_comb = msg_box.addButton("Sloučit a spočítat dohromady", QMessageBox.ActionRole)
            btn_cancel = msg_box.addButton("Zrušit", QMessageBox.RejectRole)
            
            msg_box.exec()
            
            if msg_box.clickedButton() == btn_cancel:
                return
            elif msg_box.clickedButton() == btn_sep:
                track_separately = True

        input_dir = os.path.dirname(self.media_state["sequence_paths"][0])
        base_name = self.media_state['base_filename'].replace('#', '').split('.')[0]
        default_path = os.path.join(input_dir, f"{base_name}_tracked_mask")
        save_path_base, _ = QFileDialog.getSaveFileName(self, "Select location and base name", default_path,
                                                        "All Files (*)")
        if not save_path_base: return
        self._set_ui_enabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Run tracking worker bidirectionally, sending current_frame_idx and track_separately choice
        self.worker = Worker(self._process_sequence_with_tracking, self.media_state["sequence_paths"],
                             self.media_state["stored_masks"], save_path_base, self.current_frame_idx, track_separately)
        self.worker.progress_updated.connect(self.update_progress)
        self.worker.result_ready.connect(self.on_processing_finished)
        self.worker.error_occurred.connect(self.on_processing_error)
        self.worker.start()

    def add_mask_action(self):
        if self.media_state["current_mask"] is None or np.sum(self.media_state["current_mask"]) == 0: return
        self.media_state["stored_masks"].append(self.media_state["current_mask"].copy())

        # Colored text & dynamic square color swatch in the mask list
        idx = self.mask_list.count()
        color = MASK_COLORS[idx % len(MASK_COLORS)]
        item = QListWidgetItem(f"Mask {idx + 1}")
        
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QBrush(QColor(*color)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 0, 16, 16, 4, 4)
        painter.end()

        item.setIcon(QIcon(pixmap))
        item.setForeground(QBrush(QColor(*color)))
        
        self.mask_list.addItem(item)
        self.clear_points_action()

    def delete_selected_mask_action(self):
        current_item = self.mask_list.currentItem()
        if not current_item: return
        idx = self.mask_list.row(current_item)
        self.mask_list.takeItem(idx)
        self.media_state["stored_masks"].pop(idx)
        
        # Redraw all items to synchronize indices and colors perfectly
        self.mask_list.clear()
        for i in range(len(self.media_state["stored_masks"])):
            color = MASK_COLORS[i % len(MASK_COLORS)]
            item = QListWidgetItem(f"Mask {i + 1}")
            
            pixmap = QPixmap(16, 16)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(QBrush(QColor(*color)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(0, 0, 16, 16, 4, 4)
            painter.end()

            item.setIcon(QIcon(pixmap))
            item.setForeground(QBrush(QColor(*color)))
            self.mask_list.addItem(item)
            
        self.update_display()

    def clear_all_action(self):
        """Vyčistí úplně všechno včetně načteného obrázku (např. před nahráním nového)."""
        self.media_state = self._get_initial_media_state()
        self.mask_list.clear()
        self.image_label.setPixmap(QPixmap())
        self.image_label.reset_view()
        self.info_label.setText("Load an image or the first frame of a sequence.")
        self.btn_load_to_nuke.setVisible(False)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setValue(0)
        self.frame_label.setText("Frame 1 / 1")
        self.current_frame_idx = 0
        self.frame_cache.clear()
        self._prev_brush_coord = None
        self._last_sam_mask = None
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.btn_play_pause.setText("▶ Play")
        self.update_display()

    def clear_all_masks_action(self):
        """Vyčistí jen masky a body, ale zachová načtený obrázek."""
        if self.media_state["original_image_for_display"] is None:
            return
        self.media_state["stored_masks"].clear()
        self.media_state["current_mask"] = None
        self.media_state["points"].clear()
        self.media_state["point_labels"].clear()
        if self.media_state["brush_fg"] is not None:
            self.media_state["brush_fg"].fill(0)
            self.media_state["brush_bg"].fill(0)
        self._prev_brush_coord = None
        self._last_sam_mask = None
        self.mask_list.clear()
        self.update_display()

    def clear_points_action(self):
        self.media_state["points"].clear()
        self.media_state["point_labels"].clear()
        self._last_sam_mask = None
        self.combine_prediction_and_brush()
        self.update_display()

    def undo_last_point_action(self):
        if self.media_state["points"]:
            self.media_state["points"].pop()
            self.media_state["point_labels"].pop()
            self.run_prediction()

    def load_result_to_nuke_action(self):
        output_paths = self.media_state.get("last_output_paths", [])
        if not output_paths:
            QMessageBox.warning(self, "Path Error", "Could not find any output paths.")
            return

        command_structure = []

        for output_path in output_paths:
            if not os.path.isdir(output_path):
                continue

            files = sorted([f for f in os.listdir(output_path) if f.lower().endswith('.png')])
            if not files:
                continue

            def get_frame_number(filename):
                basename = os.path.splitext(filename)[0]
                numbers = re.findall(r'\d+', basename)
                if not numbers:
                    raise ValueError(f"Could not find frame number in {filename}")
                return int(numbers[-1])

            try:
                first_frame = get_frame_number(files[0])
                last_frame = get_frame_number(files[-1])

                frame_number_str = str(first_frame).zfill(len(re.findall(r'\d+', os.path.splitext(files[0])[0])[-1]))
                padding = len(frame_number_str)
                parts = files[0].split(frame_number_str)
                nuke_filename_format = f"{parts[0]}%0{padding}d{parts[1]}"
                nuke_path = os.path.join(output_path, nuke_filename_format).replace(os.sep, '/')

                node_data = {
                    "path": nuke_path,
                    "first": first_frame,
                    "last": last_frame
                }
                command_structure.append({
                    "tool": "depthcrafter",
                    "command": "create_read",
                    "data": node_data
                })

            except (ValueError, IndexError) as e:
                print(f"Format error for path {output_path}: {e}")

        if not command_structure:
            QMessageBox.warning(self, "No Files Found", "No valid sequences found to load.")
            return

        json_command = json.dumps(command_structure)
        success, message = send_command_to_nuke(json_command, port=self.nuke_port)

        if success:
            QMessageBox.information(self, "Success", f"Successfully loaded {len(command_structure)} mask sequences into Nuke!\n\n{message}")
        else:
            QMessageBox.critical(self, "Nuke Communication Error", message)

    def update_display(self):
        state = self.media_state
        if state["original_image_for_display"] is None:
            self.image_label.setPixmap(QPixmap())
            return
        img = state["original_image_for_display"].copy()
        alpha = self.opacity_slider.value() / 100.0
        img = draw_mask_overlay(img, state["stored_masks"], state["current_mask"], alpha=alpha)
        img = draw_points(img, state["points"], state["point_labels"])
        self.image_label.update_painted_image(img)
        self.update_ui_states()
        QApplication.processEvents()

    def update_ui_states(self):
        has_points = bool(self.media_state["points"])
        has_current_mask = self.media_state["current_mask"] is not None and bool(np.sum(self.media_state["current_mask"]) > 0)
        has_stored_masks = bool(self.media_state["stored_masks"])
        self.btn_undo.setEnabled(has_points)
        self.btn_clear_points.setEnabled(has_points)
        self.btn_add_mask.setEnabled(has_current_mask)
        self.btn_delete_mask.setEnabled(self.mask_list.currentItem() is not None)
        self.btn_clear_all.setEnabled(has_stored_masks or has_points)
        self.btn_run_matting.setEnabled(has_stored_masks)

    def set_point_type(self, point_type: int):
        self.media_state["current_point_type"] = point_type
        self.btn_fg.setStyleSheet("background-color: darkgreen; font-weight: bold; color: white;" if point_type == 1 else "")
        self.btn_bg.setStyleSheet("background-color: darkred; font-weight: bold; color: white;" if point_type == 0 else "")

    def image_click_handler(self, x, y, button):
        if self.media_state["original_image_for_display"] is None: return

        if self.image_label.brush_mode:
            self._prev_brush_coord = (x, y)
            r = self.brush_size_slider.value()
            is_fg = (self.media_state["current_point_type"] == 1)
            target_mask = self.media_state["brush_fg"] if is_fg else self.media_state["brush_bg"]
            cv2.circle(target_mask, (x, y), r, 1, -1)
            self.combine_prediction_and_brush()
            self.update_display()
            return

        if button == Qt.RightButton:
            self.set_point_type(0)
        else:
            self.set_point_type(1)
        self.media_state["points"].append([x, y])
        self.media_state["point_labels"].append(self.media_state["current_point_type"])
        self.run_prediction()

    def run_prediction(self):
        state = self.media_state
        if not state["points"]:
            sam_mask = np.zeros(state["original_image_for_display"].shape[:2], dtype=np.uint8)
        else:
            sam_mask = self.interaction_wrapper.predict(np.array(state["points"]),
                                                        np.array(state["point_labels"]))
        
        self._last_sam_mask = sam_mask
        self.combine_prediction_and_brush(sam_mask)
        self.update_display()

    def on_processing_finished(self, result):
        message, output_paths = result
        self.media_state["last_output_paths"] = output_paths
        self._set_ui_enabled(True)
        self.progress_bar.setVisible(False)
        self.btn_load_to_nuke.setVisible(True)
        QMessageBox.information(self, "Done", message)

    def on_processing_error(self, error_message):
        self._set_ui_enabled(True)
        self.progress_bar.setVisible(False)
        log_error_to_file(error_message)
        QMessageBox.critical(self, "Processing Error", "An error occurred. See 'error_log.txt' for details.")

    def update_progress(self, value):
        self.progress_bar.setValue(value)

    def _set_ui_enabled(self, enabled):
        widgets = [self.btn_load, self.btn_fg, self.btn_bg, self.btn_clear_points, self.btn_add_mask,
                   self.btn_clear_all, self.btn_run_matting, self.btn_undo, self.btn_delete_mask,
                   self.mask_list, self.par_spinbox, self.opacity_slider,
                   self.btn_mode_point, self.btn_mode_brush, self.brush_size_slider, self.btn_clear_brush,
                   self.btn_prev_frame, self.btn_play_pause, self.btn_next_frame, self.frame_slider]
        for w in widgets: w.setEnabled(enabled)
        
        if not enabled and self.play_timer.isActive():
            self.toggle_play_pause_action()

        if enabled: self.update_ui_states()

    def _process_frame_for_display(self, filepath: str, par: float = 1.0) -> np.ndarray:
        frame = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if frame is None: raise IOError(f"Could not load image: {filepath}")
        if par != 1.0:
            h, w = frame.shape[:2]
            new_w = int(w * par)
            frame = cv2.resize(frame, (new_w, h), interpolation=cv2.INTER_LINEAR)
        if filepath.lower().endswith('.exr'):
            if not np.all(np.isfinite(frame)): frame = np.nan_to_num(frame, nan=0.0, posinf=1.0, neginf=0.0)
            frame[frame < 0] = 0.0
            if frame.ndim == 3 and frame.shape[2] >= 3: frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            channels = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
            p_val = np.percentile(channels[channels > 1e-5], 99.5) if np.any(channels > 1e-5) else 1.0
            norm_factor = p_val if p_val > 1e-5 else 1.0
            linear = np.clip(channels / norm_factor, 0.0, 1.0)
            return convert_linear_to_srgb_numpy(linear)
        else:
            if frame.ndim == 2: return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            if frame.ndim == 3 and frame.shape[2] == 4: return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _check_and_load_from_nuke(self):
        temp_file = os.path.join(os.path.expanduser("~/.nuke"), "dam4sam_temp_input.json")
        self.nuke_port = 65432
        if os.path.exists(temp_file):
            try:
                with open(temp_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                path_to_load = data.get("path")
                self.nuke_port = data.get("port", 65432)
                print(f"Loaded dynamic port from Nuke: {self.nuke_port}")

                if path_to_load:
                    if os.path.exists(path_to_load):
                        self.load_media_action(filepath=path_to_load)
                    else:
                        QMessageBox.warning(self, "Path Error",
                                            f"Nuke sent a path, but the application cannot find it on the disk:\n{path_to_load}")
            except Exception as e:
                print(f"Error processing temp file from Nuke: {e}")
            finally:
                try:
                    os.remove(temp_file)
                except Exception:
                    pass

    def _process_sequence_with_tracking(self, paths, stored_masks, save_path_base, start_frame_idx=0, track_separately=False, progress_callback=None):
        par = self.par_spinbox.value()
        total_frames = len(paths)
        output_dirs = []

        if track_separately:
            total_tasks = len(stored_masks)
            for mask_idx, single_mask in enumerate(stored_masks):
                # Determine separate output folder name
                base_dir = os.path.dirname(save_path_base)
                base_name = os.path.splitext(os.path.basename(save_path_base))[0]
                mask_save_name = f"{base_name}_mask{mask_idx + 1}"
                alpha_output_dir = os.path.join(base_dir, f"{mask_save_name}_alpha")
                os.makedirs(alpha_output_dir, exist_ok=True)
                output_dirs.append(alpha_output_dir)

                # Save keyframe mask first
                keyframe_path = paths[start_frame_idx]
                keyframe_name = f"{os.path.splitext(os.path.basename(keyframe_path))[0]}.png"
                cv2.imwrite(os.path.join(alpha_output_dir, keyframe_name), single_mask * 255)

                processed_count = 1
                
                # Progress calculation for separate tasks
                def update_task_progress(count):
                    prog = int(((mask_idx + count / total_frames) / total_tasks) * 100)
                    if progress_callback: progress_callback.emit(prog)

                update_task_progress(processed_count)

                # 1. Track Backwards
                if start_frame_idx > 0:
                    key_frame_data = self._process_frame_for_display(keyframe_path, par=par)
                    self.tracker_wrapper.initialize_tracker(key_frame_data, single_mask)

                    for i in range(start_frame_idx - 1, -1, -1):
                        frame_path = paths[i]
                        next_frame_data = self._process_frame_for_display(frame_path, par=par)
                        tracked_mask = self.tracker_wrapper.process_next_frame(next_frame_data)

                        output_frame_name = f"{os.path.splitext(os.path.basename(frame_path))[0]}.png"
                        cv2.imwrite(os.path.join(alpha_output_dir, output_frame_name), tracked_mask * 255)

                        processed_count += 1
                        update_task_progress(processed_count)

                # 2. Track Forwards
                if start_frame_idx < total_frames - 1:
                    key_frame_data = self._process_frame_for_display(keyframe_path, par=par)
                    self.tracker_wrapper.initialize_tracker(key_frame_data, single_mask)

                    for i in range(start_frame_idx + 1, total_frames):
                        frame_path = paths[i]
                        next_frame_data = self._process_frame_for_display(frame_path, par=par)
                        tracked_mask = self.tracker_wrapper.process_next_frame(next_frame_data)

                        output_frame_name = f"{os.path.splitext(os.path.basename(frame_path))[0]}.png"
                        cv2.imwrite(os.path.join(alpha_output_dir, output_frame_name), tracked_mask * 255)

                        processed_count += 1
                        update_task_progress(processed_count)

            message = f"Processing complete! Separate masks saved in:\n" + "\n".join(output_dirs)
            return message, output_dirs

        else:
            # Combined tracking logic
            initial_mask = np.zeros_like(stored_masks[0], dtype=np.uint8)
            for mask in stored_masks: initial_mask = np.logical_or(initial_mask, mask)

            output_dir = os.path.dirname(save_path_base)
            base_name = os.path.splitext(os.path.basename(save_path_base))[0]
            alpha_output_dir = os.path.join(output_dir, f"{base_name}_alpha")
            os.makedirs(alpha_output_dir, exist_ok=True)
            output_dirs.append(alpha_output_dir)

            # Save keyframe mask first
            keyframe_path = paths[start_frame_idx]
            keyframe_name = f"{os.path.splitext(os.path.basename(keyframe_path))[0]}.png"
            cv2.imwrite(os.path.join(alpha_output_dir, keyframe_name), initial_mask * 255)

            processed_count = 1
            if progress_callback: progress_callback.emit(int(processed_count / total_frames * 100))

            # 1. Track Backwards
            if start_frame_idx > 0:
                print(f"Tracking backwards from frame {start_frame_idx} down to 0...")
                key_frame_data = self._process_frame_for_display(keyframe_path, par=par)
                self.tracker_wrapper.initialize_tracker(key_frame_data, initial_mask)

                for i in range(start_frame_idx - 1, -1, -1):
                    frame_path = paths[i]
                    next_frame_data = self._process_frame_for_display(frame_path, par=par)
                    tracked_mask = self.tracker_wrapper.process_next_frame(next_frame_data)

                    output_frame_name = f"{os.path.splitext(os.path.basename(frame_path))[0]}.png"
                    cv2.imwrite(os.path.join(alpha_output_dir, output_frame_name), tracked_mask * 255)

                    processed_count += 1
                    if progress_callback: progress_callback.emit(int(processed_count / total_frames * 100))

            # 2. Track Forwards
            if start_frame_idx < total_frames - 1:
                print(f"Tracking forwards from frame {start_frame_idx} up to {total_frames - 1}...")
                key_frame_data = self._process_frame_for_display(keyframe_path, par=par)
                self.tracker_wrapper.initialize_tracker(key_frame_data, initial_mask)

                for i in range(start_frame_idx + 1, total_frames):
                    frame_path = paths[i]
                    next_frame_data = self._process_frame_for_display(frame_path, par=par)
                    tracked_mask = self.tracker_wrapper.process_next_frame(next_frame_data)

                    output_frame_name = f"{os.path.splitext(os.path.basename(frame_path))[0]}.png"
                    cv2.imwrite(os.path.join(alpha_output_dir, output_frame_name), tracked_mask * 255)

                    processed_count += 1
                    if progress_callback: progress_callback.emit(int(processed_count / total_frames * 100))

            message = f"Processing complete! Masks saved in:\n{alpha_output_dir}"
            return message, [alpha_output_dir]

    def _extract_video_to_sequence(self, video_path: str) -> list:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        vid_dir = os.path.dirname(video_path)
        vid_name = os.path.splitext(os.path.basename(video_path))[0]
        temp_dir = os.path.join(vid_dir, f".{vid_name}_temp_frames")
        os.makedirs(temp_dir, exist_ok=True)

        paths = []
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_path = os.path.join(temp_dir, f"frame_{frame_idx:05d}.jpg")
            cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
            paths.append(frame_path)
            frame_idx += 1

        cap.release()
        return paths