# dam_tracker_wrapper.py
import numpy as np
from PIL import Image
from dam4sam_tracker import DAM4SAMTracker

class DAMTrackerWrapper:
    def __init__(self, tracker_name="sam21pp-L"):
        print(f"Tracker Wrapper: Vytvářím instanci DAM4SAMTracker s modelem '{tracker_name}'...")
        self.tracker = DAM4SAMTracker(tracker_name)
        print("Tracker Wrapper: Skutečný tracker SAM-2 byl úspěšně nahrán a inicializován.")
    def initialize_tracker(self, first_frame: np.ndarray, first_mask: np.ndarray):
        if np.issubdtype(first_frame.dtype, np.floating): first_frame = (first_frame * 255).astype(np.uint8)
        pil_image = Image.fromarray(first_frame)
        print(f"Tracker Wrapper: Inicializuji sledování s maskou o velikosti {np.sum(first_mask)} pixelů.")
        self.tracker.initialize(pil_image, first_mask)
    def process_next_frame(self, next_frame: np.ndarray) -> np.ndarray:
        if np.issubdtype(next_frame.dtype, np.floating): next_frame = (next_frame * 255).astype(np.uint8)
        pil_image = Image.fromarray(next_frame)
        outputs = self.tracker.track(pil_image)
        return outputs['pred_mask'].astype(np.uint8)