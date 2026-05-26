# image_utils.py
import cv2
import numpy as np

POSITIVE_COLOR = (0, 255, 0); NEGATIVE_COLOR = (0, 0, 255); POINT_RADIUS = 5

MASK_COLORS = [
    [255, 0, 0],      # Red
    [0, 255, 0],      # Green
    [255, 255, 0],    # Yellow
    [255, 0, 255],    # Magenta
    [0, 255, 255],    # Cyan
    [128, 0, 255],    # Purple
    [255, 128, 0]     # Orange
]

def auto_levels_numpy(image_linear_float: np.ndarray, black_percentile: float = 0.1, white_percentile: float = 99.9) -> np.ndarray:
    if not np.issubdtype(image_linear_float.dtype, np.floating):
        image_linear_float = image_linear_float.astype(np.float32) / 255.0
    black_point = np.percentile(image_linear_float, black_percentile)
    white_point = np.percentile(image_linear_float, white_percentile)
    if white_point <= black_point: return image_linear_float
    leveled_image = (image_linear_float - black_point) / (white_point - black_point)
    return np.clip(leveled_image, 0.0, 1.0)

def draw_points(image: np.ndarray, points: list, point_labels: list) -> np.ndarray:
    vis_image = image.copy()
    if np.issubdtype(vis_image.dtype, np.floating):
        vis_image = (np.clip(vis_image, 0, 1) * 255).astype(np.uint8)
    for i, point in enumerate(points):
        color = POSITIVE_COLOR if point_labels[i] == 1 else NEGATIVE_COLOR
        cv2.circle(vis_image, (int(point[0]), int(point[1])), POINT_RADIUS, color, -1)
    if np.issubdtype(image.dtype, np.floating): return vis_image.astype(np.float32) / 255.0
    return vis_image

def convert_linear_to_srgb_numpy(linear_image: np.ndarray) -> np.ndarray:
    if not np.issubdtype(linear_image.dtype, np.floating): linear_image = linear_image.astype(np.float32) / 255.0
    srgb_image = np.where(linear_image <= 0.0031308, linear_image * 12.92, 1.055 * np.power(np.maximum(linear_image, 1e-6), 1.0 / 2.4) - 0.055)
    return np.clip(srgb_image, 0, 1)

def draw_mask_overlay(image: np.ndarray, masks: list, current_interactive_mask: np.ndarray = None, alpha=0.5) -> np.ndarray:
    if np.issubdtype(image.dtype, np.floating):
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    
    out_image = image.copy()
    
    # Precompute integer blending weights to avoid float arithmetic
    alpha_int = int(alpha * 256)
    one_minus_alpha_int = 256 - alpha_int
    
    for i, mask in enumerate(masks):
        if mask is None or np.sum(mask) == 0: continue
        color = np.array(MASK_COLORS[i % len(MASK_COLORS)], dtype=np.uint8)
        
        mask_pixels = (mask == 1)
        # Fast 16-bit integer blending with bitwise division
        blended = (out_image[mask_pixels].astype(np.uint16) * one_minus_alpha_int + color.astype(np.uint16) * alpha_int) >> 8
        out_image[mask_pixels] = blended.astype(np.uint8)
        
    if current_interactive_mask is not None and np.sum(current_interactive_mask) > 0:
        interactive_color = np.array([0, 128, 255], dtype=np.uint8)
        mask_pixels = (current_interactive_mask == 1)
        blended = (out_image[mask_pixels].astype(np.uint16) * one_minus_alpha_int + interactive_color.astype(np.uint16) * alpha_int) >> 8
        out_image[mask_pixels] = blended.astype(np.uint8)
        
    return out_image