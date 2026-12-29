"""Grounding DINO text detections and SAM 2.1 masks behind the Fast-RUA wire API."""

from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path
from threading import Lock

import numpy as np
from config import GDINO, SAM2
from fallback import Service, encode_mask, parse_prompt, serve
from PIL import Image

BACKEND = "open_vocab_gdino_sam2"
CUDA_ALLOCATOR_MIB = 2560
DETECTION_FLOOR = 0.25


# A joint vocabulary lets the detector distinguish bowls from other round
# objects and reject workbench clutter. The requested noun remains open-vocabulary.
ALIASES = {"plate": "round flat plate", "ramekin": "small silver ramekin", "cookie box": "cardboard cookie box"}
CONTEXT = ("black bowl", "plate", "ramekin", "stove", "cabinet", "cookie box", "robot arm")
RELATION = re.compile(r"\s+(between|next to|beside|near|on top of|on|in)\s+")


def detection_terms(text: str) -> tuple[list[str], int]:
    text = " ".join(text.lower().split()).strip(". ")
    pair = RELATION.split(text, maxsplit=1)
    names = [pair[0].removeprefix("the ")]
    if len(pair) == 3 and pair[0]:
        anchors = pair[2].split(" and ", 1) if pair[1] == "between" else [pair[2]]
        names += [anchor.removeprefix("the ") for anchor in anchors if anchor]
    names = list(dict.fromkeys(name for name in names if name)) or [text or "."]
    anchor_count = len(names) - 1
    heads = {name.split()[-1] for name in names}
    names += [noun for noun in CONTEXT if noun.split()[-1] not in heads]
    return [ALIASES.get(name, name) for name in names], anchor_count


def token_columns(terms: list[str], offsets: list[tuple[int, int]]) -> list[list[int]]:
    columns, start = [], 0
    for term in terms:
        stop = start + len(term)
        columns.append([idx for idx, (lo, hi) in enumerate(offsets) if start <= lo < hi <= stop])
        start = stop + 2
    return columns


def rank_detections(scores: np.ndarray, centers: np.ndarray, anchor_count: int) -> np.ndarray:
    target = np.where(scores.argmax(axis=1) == 0, scores[:, 0], 0.)
    if anchor_count == 0:
        return target
    anchor_scores = scores[:, 1:anchor_count + 1]
    best = anchor_scores.argmax(axis=0)
    if (anchor_scores.max(axis=0) < DETECTION_FLOOR).any():
        return np.zeros_like(target)
    # Work in normalized image coordinates. Use anchor proximity for "next
    # to"/"on"/"in" and proximity to their midpoint for "between".
    reference = centers[best].mean(axis=0)
    distance = np.linalg.norm(centers - reference, axis=1)
    return (target * np.exp(-distance / (0.24 if anchor_count == 2 else 0.4))).astype(np.float32)


class Models:
    def __init__(self, root: Path, device: str):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        if device == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(CUDA_ALLOCATOR_MIB * 1024**2 / total, device=0)
        dino, sam = root / GDINO.name, root / SAM2.name
        self.detector_processor = AutoProcessor.from_pretrained(dino, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            dino, local_files_only=True, use_safetensors=True, dtype=self.dtype, disable_custom_kernels=True,
        ).eval().to(device)
        self.sam_processor = Sam2Processor.from_pretrained(sam, local_files_only=True)
        self.sam = Sam2Model.from_pretrained(
            sam, local_files_only=True, use_safetensors=True, dtype=self.dtype,
        ).eval().to(device)

    def detect(self, image: Image.Image, text: str, threshold: float, limit: int) -> list[tuple[list, float]]:
        from torchvision.ops import nms

        torch = self.torch
        terms, anchor_count = detection_terms(text)
        prompt = ". ".join(terms) + "."
        inputs = self.detector_processor(images=image, text=prompt, return_tensors="pt").to(self.device, self.dtype)
        tokens = self.detector_processor.tokenizer(prompt, return_offsets_mapping=True)
        columns = token_columns(terms, tokens.offset_mapping)
        with torch.inference_mode():
            outputs = self.detector(**inputs)
            logits = outputs.logits[0].float().sigmoid()
            phrase_scores = torch.stack([logits[:, cols].mean(dim=1) for cols in columns], dim=1)
            centers = outputs.pred_boxes[0, :, :2].float().cpu().numpy()
            scores = rank_detections(phrase_scores.cpu().numpy(), centers, anchor_count)
            valid = np.isfinite(scores) & (scores >= max(DETECTION_FLOOR, threshold))
            size = np.array([image.width, image.height])
            raw_boxes = outputs.pred_boxes[0].float().cpu().numpy()[valid]
            centers, half = raw_boxes[:, :2], raw_boxes[:, 2:] / 2
            boxes = np.concatenate(((centers - half) * size, (centers + half) * size), axis=1)
            boxes = np.clip(boxes, 0, np.tile(size - 1, 2))
            scores = scores[valid]
            region = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, scores = torch.as_tensor(boxes[region], dtype=torch.float32), torch.as_tensor(scores[region])
            keep = nms(boxes, scores, 0.55)[:limit]
            return list(zip(boxes[keep].tolist(), scores[keep].tolist()))

    def masks(self, image: Image.Image, *, boxes=None, points=None, labels=None, multimask=False):
        inputs = self.sam_processor(
            images=image, input_boxes=[boxes] if boxes is not None else None,
            input_points=[[points]] if points is not None else None,
            input_labels=[[labels]] if labels is not None else None, return_tensors="pt",
        )
        sizes = inputs.pop("original_sizes")
        with self.torch.inference_mode():
            result = self.sam(**inputs.to(self.device, self.dtype), multimask_output=multimask)
            masks, = self.sam_processor.post_process_masks(result.pred_masks.float().cpu(), sizes)
            return masks.numpy(), result.iou_scores[0].float().cpu().numpy()


class Segmenter:
    def __init__(self, models):
        self.models = models
        self.lock = Lock()  # serialize CUDA work and keep one image's features resident

    def __call__(self, rgb: np.ndarray, body: dict) -> tuple[str, list[dict]]:
        image = Image.fromarray(rgb)
        prompt = parse_prompt(body, image.width, image.height)
        with self.lock:
            if prompt.text is not None:
                detections = self.models.detect(image, prompt.text, prompt.threshold, prompt.limit)
                if not detections:
                    return prompt.kind, []
                candidates = []
                for i in range(0, len(detections), 8):
                    boxes, scores = zip(*detections[i:i + 8])
                    masks, _ = self.models.masks(image, boxes=list(boxes))
                    candidates.extend(zip(masks[:, 0], scores))
            else:
                masks, scores = self.models.masks(
                    image, boxes=[prompt.box] if prompt.box is not None else None,
                    points=prompt.points, labels=prompt.labels, multimask=prompt.multimask,
                )
                candidates = zip(masks[0], scores[0])
        found = sorted(((mask, min(1., max(0., float(score)))) for mask, score in candidates
                        if np.isfinite(score) and mask.any()), key=lambda result: -result[1])
        return prompt.kind, [encode_mask(mask, round(score, 4)) for mask, score in found[:prompt.limit]
                             if score >= prompt.threshold]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18300)
    parser.add_argument("--cache-images", type=int, default=16)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    started = time.monotonic()
    models = Models(args.models, args.device)
    # Trigger CUDA initialization and workspace allocation before becoming healthy.
    segment = Segmenter(models)
    image = np.zeros((512, 512, 3), dtype=np.uint8)
    segment(image, {"box": [40, 40, 200, 200]})
    segment(image, {"text": "black bowl"})
    logging.info("Ready in %.1f s", time.monotonic() - started)
    serve(args.port, Service(args.cache_images, BACKEND, args.device, segment))


if __name__ == "__main__":
    main()
