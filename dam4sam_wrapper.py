# dam4sam_wrapper.py - OPRAVENÁ VERZE S POJISTKOU

import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor

class DAM4SAMWrapper:
    def __init__(self, model_path="sam_vit_h_4b8939.pth", model_type="vit_h"):
        print(f"Interaction Wrapper: Nahrávám model z: {model_path}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=model_path)
        sam.to(device=device)
        self.predictor = SamPredictor(sam)
        self.image_set = False
        print("Interaction Wrapper: Model SAM-1 byl úspěšně nahrán.")

    def set_image(self, image: np.ndarray):
        if np.issubdtype(image.dtype, np.floating): image = (image * 255).astype(np.uint8)
        self.predictor.set_image(image); self.image_set = True

    def predict(self, points: np.ndarray, point_labels: np.ndarray) -> np.ndarray:
        if not self.image_set: raise RuntimeError("Před predikcí je nutné nastavit obrázek.")
        with torch.no_grad():
            masks, scores, _ = self.predictor.predict(point_coords=points, point_labels=point_labels, multimask_output=True)

        # --- OPRAVA: Pojistka proti pádu, pokud model nevrátí žádnou masku ---
        if scores.size == 0:
            print("Upozornění: Model nevrátil žádnou platnou masku. Vracím prázdnou masku.")
            # Získáme rozměry obrázku z prediktoru a vytvoříme prázdnou masku
            if self.predictor.original_size is not None:
                h, w = self.predictor.original_size
            else:
                 # Záložní řešení, pokud by rozměry nebyly dostupné
                h, w = self.predictor.input_size
            return np.zeros((h, w), dtype=np.uint8)

        # Původní kód, který je nyní bezpečný
        return masks[np.argmax(scores)].astype(np.uint8)