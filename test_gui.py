import sys
import os
import unittest
from unittest.mock import MagicMock

# Add current directory to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# Mock heavy modules before importing app_window
sys.modules['dam4sam_wrapper'] = MagicMock()
sys.modules['dam_tracker_wrapper'] = MagicMock()

import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from app_window import AppWindow

# Initialize QApplication for widget instantiations
qt_app = QApplication.instance() or QApplication(sys.argv)

class TestDAM4SAMGui(unittest.TestCase):
    def setUp(self):
        self.window = AppWindow()

    def test_instantiation_and_defaults(self):
        """Test if the window instantiates with the correct defaults."""
        self.assertTrue(self.window.model_loaded)
        self.assertEqual(self.window.current_frame_idx, 0)
        self.assertEqual(self.window.nuke_port, 65432)
        self.assertFalse(self.window.image_label.brush_mode)
        self.assertEqual(self.window.brush_size_slider.value(), 15)

    def test_interaction_mode_toggles(self):
        """Test toggling between Point Mode and Brush Mode."""
        self.window.set_interaction_mode("brush")
        self.assertTrue(self.window.image_label.brush_mode)

        self.window.set_interaction_mode("point")
        self.assertFalse(self.window.image_label.brush_mode)

    def test_frame_caching(self):
        """Test that frame caching works and bounds the memory correctly."""
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.window._process_frame_for_display = MagicMock(return_value=dummy_frame)

        # First request - should call display processor
        f1 = self.window.get_cached_frame("test_frame.png", par=1.0)
        # Second request - should return from cache directly
        f2 = self.window.get_cached_frame("test_frame.png", par=1.0)

        self.window._process_frame_for_display.assert_called_once_with("test_frame.png", 1.0)
        self.assertEqual(len(self.window.frame_cache), 1)
        self.assertIs(f1, f2)

    def test_brush_drawing_logic(self):
        """Test drawing brush strokes onto the high-resolution mask canvas."""
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.window.media_state["original_image_for_display"] = dummy_frame
        self.window.media_state["brush_fg"] = np.zeros((100, 100), dtype=np.uint8)
        self.window.media_state["brush_bg"] = np.zeros((100, 100), dtype=np.uint8)

        # Set brush to size 5
        self.window.brush_size_slider.setValue(5)
        self.window.media_state["current_point_type"] = 1  # FG Brush

        # Trigger single draw action
        self.window.brush_drag_handler(50, 50, Qt.MouseButton.LeftButton)
        
        # Verify brush stroke drawn on the FG mask
        self.assertGreater(np.sum(self.window.media_state["brush_fg"]), 0)
        self.assertEqual(np.sum(self.window.media_state["brush_bg"]), 0)

    def test_timeline_frame_changes(self):
        """Test timeline frame slider updates and navigation action mappings."""
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.window.get_cached_frame = MagicMock(return_value=dummy_frame)
        self.window.media_state["sequence_paths"] = ["f1.png", "f2.png", "f3.png"]
        self.window.frame_slider.setRange(0, 2)
        self.window.frame_slider.setValue(0)

        # Go next frame
        self.window.next_frame_action()
        self.assertEqual(self.window.frame_slider.value(), 1)
        self.assertEqual(self.window.current_frame_idx, 1)

        # Go prev frame
        self.window.prev_frame_action()
        self.assertEqual(self.window.frame_slider.value(), 0)
        self.assertEqual(self.window.current_frame_idx, 0)

if __name__ == '__main__':
    unittest.main()
