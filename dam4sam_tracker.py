# dam4sam_tracker.py

import numpy as np
import yaml
import torch
import torchvision.transforms.functional as F
import cv2

from vot.region.raster import calculate_overlaps
from vot.region.shapes import Mask
from vot.region import RegionType
from sam2.build_sam import build_sam2_video_predictor
from collections import OrderedDict
import random
import os
from utils.utils import keep_largest_component, determine_tracker

from pathlib import Path

config_path = Path(__file__).parent / "dam4sam_config.yaml"
with open(config_path) as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

seed = config["seed"]
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


class DAM4SAMTracker():
    def __init__(self, tracker_name="sam21pp-L"):
        self.checkpoint, self.model_cfg = determine_tracker(tracker_name)
        self.input_image_size = 1024
        self.img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
        self.img_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]
        self.predictor = build_sam2_video_predictor(self.model_cfg, self.checkpoint, device="cuda:0")
        self.tracking_times = []

    def _prepare_image(self, img_pil):
        img = torch.from_numpy(np.array(img_pil)).to(self.inference_state["device"])
        img = img.permute(2, 0, 1).float() / 255.0
        img = F.resize(img, (self.input_image_size, self.input_image_size))
        img = (img - self.img_mean) / self.img_std
        return img

    @torch.inference_mode()
    def init_state_tw(self):
        """Initialize an inference state with all required keys."""
        compute_device = torch.device("cuda")
        inference_state = {}
        inference_state["images"] = None
        inference_state["num_frames"] = 0
        inference_state["offload_video_to_cpu"] = False
        inference_state["offload_state_to_cpu"] = False
        inference_state["video_height"] = None
        inference_state["video_width"] = None
        inference_state["device"] = compute_device
        inference_state["storage_device"] = compute_device
        inference_state["point_inputs_per_obj"] = {}
        inference_state["mask_inputs_per_obj"] = {}
        inference_state["adds_in_drm_per_obj"] = {}
        inference_state["cached_features"] = {}
        inference_state["constants"] = {}
        inference_state["obj_id_to_idx"] = OrderedDict()
        inference_state["obj_idx_to_id"] = OrderedDict()
        inference_state["obj_ids"] = []
        inference_state["output_dict"] = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        inference_state["output_dict_per_obj"] = {}
        inference_state["temp_output_dict_per_obj"] = {}
        inference_state["consolidated_frame_inds"] = {
            "cond_frame_outputs": set(),
            "non_cond_frame_outputs": set(),
        }
        inference_state["tracking_has_started"] = False
        inference_state["frames_already_tracked"] = {}
        inference_state["frames_tracked_per_obj"] = {}

        self.img_mean = self.img_mean.to(compute_device)
        self.img_std = self.img_std.to(compute_device)
        return inference_state

    @torch.inference_mode()
    def initialize(self, image, init_mask, bbox=None):
        if type(init_mask) is list:
            init_mask = init_mask[0]
        self.frame_index = 0
        self.object_sizes = []
        self.last_added = -1

        self.img_width = image.width
        self.img_height = image.height
        self.inference_state = self.init_state_tw()
        self.inference_state["video_height"] = self.img_height
        self.inference_state["video_width"] = self.img_width
        prepared_img = self._prepare_image(image)
        self.inference_state["images"] = {0: prepared_img}
        self.inference_state["num_frames"] = 1
        self.predictor.reset_state(self.inference_state)

        self.predictor._get_image_feature(self.inference_state, frame_idx=0, batch_size=1)

        if init_mask is None:
            if bbox is None:
                raise ValueError('Error: initialization state (bbox or mask) is not given.')
            init_mask = self.estimate_mask_from_box(bbox)

        _, _, out_mask_logits = self.predictor.add_new_mask(
            inference_state=self.inference_state,
            frame_idx=0,
            obj_id=0,
            mask=init_mask,
        )

        m = (out_mask_logits[0, 0] > 0).float().cpu().numpy().astype(np.uint8)
        self.inference_state["images"].pop(self.frame_index)

        out_dict = {'pred_mask': m}
        return out_dict

    @torch.inference_mode()
    def track(self, image, init=False):
        torch.cuda.empty_cache()
        prepared_img = self._prepare_image(image).unsqueeze(0)
        if not init:
            self.frame_index += 1
            self.inference_state["num_frames"] += 1
        self.inference_state["images"][self.frame_index] = prepared_img

        out_mask_logits = None
        for out in self.predictor.propagate_in_video(self.inference_state, start_frame_idx=self.frame_index,
                                                     max_frame_num_to_track=0, return_all_masks=True):
            if len(out) == 3:
                out_frame_idx, _, out_mask_logits = out
                m = (out_mask_logits[0][0] > 0.0).float().cpu().numpy().astype(np.uint8)
            else:
                out_frame_idx, _, out_mask_logits, alternative_masks_ious = out
                m = (out_mask_logits[0][0] > 0.0).float().cpu().numpy().astype(np.uint8)
                alternative_masks, out_all_ious = alternative_masks_ious
                m_idx = np.argmax(out_all_ious)
                m_iou = out_all_ious[m_idx]
                alternative_masks = [mask for i, mask in enumerate(alternative_masks) if i != m_idx]
                n_pixels = (m == 1).sum()
                self.object_sizes.append(n_pixels)
                if len(self.object_sizes) > 1 and n_pixels >= 1:
                    obj_sizes_ratio = n_pixels / np.median(
                        [size for size in self.object_sizes[-300:] if size >= 1][-10:])
                else:
                    obj_sizes_ratio = -1
                if m_iou > 0.8 and obj_sizes_ratio >= 0.8 and obj_sizes_ratio <= 1.2 and n_pixels >= 1 and (
                        self.frame_index - self.last_added > 5 or self.last_added == -1):
                    alternative_masks = [Mask((m_[0][0] > 0.0).cpu().numpy()).rasterize(
                        (0, 0, self.img_width - 1, self.img_height - 1)).astype(np.uint8) for m_ in alternative_masks]
                    chosen_mask_np = m.copy()
                    chosen_bbox = Mask(chosen_mask_np).convert(RegionType.RECTANGLE)
                    alternative_masks = [np.logical_and(m_, np.logical_not(chosen_mask_np)).astype(np.uint8) for m_ in
                                         alternative_masks]
                    alternative_masks = [keep_largest_component(m_) for m_ in alternative_masks if np.sum(m_) >= 1]
                    if len(alternative_masks) > 0:
                        alternative_masks = [np.logical_or(m_, chosen_mask_np).astype(np.uint8) for m_ in
                                             alternative_masks]
                        alternative_bboxes = [Mask(m_).convert(RegionType.RECTANGLE) for m_ in alternative_masks]
                        ious = [calculate_overlaps([chosen_bbox], [bbox])[0] for bbox in alternative_bboxes]
                        if np.min(np.array(ious)) <= 0.7:
                            self.last_added = self.frame_index
                            self.predictor.add_to_drm(inference_state=self.inference_state, frame_idx=out_frame_idx,
                                                      obj_id=0)

        if out_mask_logits is None:
            return {'pred_mask': np.zeros((self.img_height, self.img_width), dtype=np.uint8)}

        original_size = (self.img_width, self.img_height)
        resized_mask = cv2.resize(m, original_size, interpolation=cv2.INTER_NEAREST)
        out_dict = {'pred_mask': resized_mask}

        self.inference_state["images"].pop(self.frame_index)
        return out_dict

    def estimate_mask_from_box(self, bbox):
        (_, _, current_vision_feats, _, feat_sizes) = self.predictor._get_image_feature(self.inference_state, 0, 1)
        box = np.array([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]])[None, :]
        box = torch.as_tensor(box, dtype=torch.float, device=current_vision_feats[0].device)
        from sam2.utils.transforms import SAM2Transforms
        _transforms = SAM2Transforms(resolution=self.predictor.image_size)
        unnorm_box = _transforms.transform_boxes(box, normalize=True, orig_hw=(self.img_height, self.img_width))
        box_coords = unnorm_box.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=unnorm_box.device).repeat(unnorm_box.size(0), 1)
        sparse_embeddings, _ = self.predictor.sam_prompt_encoder(points=(box_coords, box_labels))
        img_embed = current_vision_feats[2].permute(1, 2, 0).view(1, -1, feat_sizes[2][0], feat_sizes[2][1])
        low_res_masks, _, _, _ = self.predictor.sam_mask_decoder(image_embeddings=img_embed,
                                                                 image_pe=self.predictor.sam_prompt_encoder.get_dense_pe(),
                                                                 sparse_prompt_embeddings=sparse_embeddings,
                                                                 dense_prompt_embeddings=None, multimask_output=False)
        masks = _transforms.postprocess_masks(low_res_masks, (self.img_height, self.img_width))
        return (masks > 0).squeeze(0).float().cpu().numpy()[0]