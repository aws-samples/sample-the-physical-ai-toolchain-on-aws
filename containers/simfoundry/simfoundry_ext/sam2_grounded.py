# SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""SAM 2.1 grounded by Claude on Bedrock, standing in for SAM 3's text-prompted segmentation.

SAM 3 turns a text prompt straight into masks. SAM 2.1 takes boxes or points only, so a text prompt
first goes to Claude, which returns a box per instance, and SAM 2.1 segments inside each box. Point
prompts go to SAM 2.1 directly.

Set SIMFOUNDRY_SEGMENTER=sam2-bedrock and the `SAM3` names in sam_v3 and sam_v3_gmask become this
class. Its mask-pruning helpers are SAM 3's, unchanged.
"""

from __future__ import annotations

import hashlib
import io
import os

import numpy as np
import torch
from PIL import Image

SEGMENTER_ENV = "SIMFOUNDRY_SEGMENTER"
SAM2_MODEL_ENV = "SIMFOUNDRY_SAM2_MODEL"
GROUNDING_MODEL_ENV = "SIMFOUNDRY_GROUNDING_MODEL"
DEFAULT_SAM2_MODEL = "facebook/sam2.1-hiera-large"

GROUNDING_PROMPT = (
    "Find every instance of \"{text}\" in this image. Return only a JSON list, one entry per "
    "instance, each {{\"box_2d\": [ymin, xmin, ymax, xmax]}} with coordinates normalized to 0-1000. "
    "Each box must tightly enclose one whole instance. Return [] if there is none."
)


def segmenter_swapped() -> bool:
    return os.environ.get(SEGMENTER_ENV, "").strip().lower() == "sam2-bedrock"


def make_sam2_grounded(base):
    """Build the stand-in class as a subclass of SAM 3's wrapper, so its helpers are inherited."""

    class SAM2Grounded(base):
        """SAM 3's `predict_segmentation` and `predict_segmentation_with_point`, on SAM 2.1."""

        def __init__(self, confidence_threshold=0.50, device="cuda", video=False, n_video_devices=-1, **_ignored):
            torch.nn.Module.__init__(self)
            if video:
                raise NotImplementedError("SAM2Grounded supports image segmentation only")
            from transformers import Sam2Model, Sam2Processor

            from simfoundry.models.bedrock import DEFAULT_FAST_MODEL, BedrockConverse

            self.device = device
            self.confidence_threshold = confidence_threshold
            self.video = False
            repo = os.environ.get(SAM2_MODEL_ENV) or DEFAULT_SAM2_MODEL
            self.processor = Sam2Processor.from_pretrained(repo)
            self.sam2 = Sam2Model.from_pretrained(repo).to(device).eval()
            self.grounder = BedrockConverse(os.environ.get(GROUNDING_MODEL_ENV) or DEFAULT_FAST_MODEL)
            self._ground_cache = {}
            print(f"[sam2-bedrock] {repo} on {device}, grounding with {self.grounder.model_id}", flush=True)

        def ground(self, pil_img, text_prompt):
            """Boxes (N, 4) in pixel xyxy for every instance of `text_prompt`, from Claude."""
            from simfoundry.models.bedrock import parse_json_reply

            img = pil_img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            key = (hashlib.sha1(buf.getvalue()).hexdigest(), text_prompt)
            if key in self._ground_cache:
                return self._ground_cache[key]
            text, _ = self.grounder.converse(GROUNDING_PROMPT.format(text=text_prompt), [img], temperature=0)
            w, h = img.size
            boxes = []
            try:
                entries = parse_json_reply(text)
            except ValueError:
                entries = []
            for entry in entries if isinstance(entries, list) else []:
                box = entry.get("box_2d") if isinstance(entry, dict) else entry
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                y0, x0, y1, x1 = (float(v) for v in box)
                b = [np.clip(x0, 0, 1000) * w / 1000, np.clip(y0, 0, 1000) * h / 1000,
                     np.clip(x1, 0, 1000) * w / 1000, np.clip(y1, 0, 1000) * h / 1000]
                if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                    boxes.append(b)
            result = np.array(boxes, dtype=np.float32).reshape(-1, 4)
            print(f"[sam2-bedrock] '{text_prompt}': {len(result)} box(es)", flush=True)
            self._ground_cache[key] = result
            return result

        @torch.no_grad()
        def _segment(self, img, multimask_output, **prompts):
            inputs = self.processor(images=img, return_tensors="pt", **prompts).to(self.device)
            out = self.sam2(**inputs, multimask_output=multimask_output)
            masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
            return masks.numpy().astype(bool), out.iou_scores[0].float().cpu().numpy()

        def predict_segmentation(self, pil_img, text_prompt):
            img = pil_img.convert("RGB")
            w, h = img.size
            boxes = self.ground(img, text_prompt)
            if len(boxes) == 0:
                return np.zeros((0, 1, h, w), dtype=bool), np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            masks, scores = self._segment(img, False, input_boxes=[boxes.tolist()])
            masks, scores = masks[:, :1], scores[:, 0]
            keep = scores >= self.confidence_threshold
            masks, scores = masks[keep], scores[keep]
            mask_boxes = self._masks_to_boxes(masks)
            return masks, mask_boxes, scores.astype(np.float32)

        def predict_segmentation_with_point(self, pil_img, point_coords, point_labels=None, multimask_output=False):
            img = pil_img.convert("RGB")
            if isinstance(point_coords, tuple) and len(point_coords) == 2:
                point_coords = [point_coords]
            points = [[float(x), float(y)] for x, y in point_coords]
            labels = [1] * len(points) if point_labels is None else [int(v) for v in point_labels]
            masks, scores = self._segment(img, multimask_output, input_points=[[points]], input_labels=[[labels]])
            masks = masks[0][:, np.newaxis]
            scores = scores[0]
            return masks, self._masks_to_boxes(masks), scores.astype(np.float32)

    return SAM2Grounded
