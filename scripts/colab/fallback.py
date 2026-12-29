"""A CPU-only SAM3 wire adapter for visual diagnostics."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw

MAX_PIXELS = 2_000_000


def decode_picture(body: dict) -> np.ndarray:
    fields = [name for name in ("rgb_b64", "png_b64", "jpeg_b64") if name in body]
    if len(fields) != 1:
        raise ValueError("supply exactly one RGB, PNG or JPEG image")
    field = fields[0]
    raw = base64.b64decode(body[field], validate=True)
    if field == "rgb_b64":
        h, w = body.get("shape", [])
        if not all(type(x) is int and x > 0 for x in (h, w)) or h * w > MAX_PIXELS or len(raw) != h * w * 3:
            raise ValueError("bad RGB shape or payload")
        return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("image too large")
        return np.asarray(image.convert("RGB"))


def encode_mask(mask: np.ndarray, score: float) -> dict:
    y, x = np.nonzero(mask)
    stream = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(stream, format="PNG")
    return {"box": [int(x.min()), int(y.min()), int(x.max()), int(y.max())], "area": int(x.size),
            "score": score, "png_b64": base64.b64encode(stream.getvalue()).decode("ascii")}


def component(candidate: np.ndarray, point: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(candidate.astype(np.uint8)).copy()
    ImageDraw.floodfill(image, point, 2)
    return np.asarray(image) == 2


def color_masks(rgb: np.ndarray, text: str, limit: int) -> list[np.ndarray]:
    text = text.lower()
    img = Image.fromarray(rgb)
    img.thumbnail((256, 256), Image.Resampling.BILINEAR)
    small = np.asarray(img).astype(np.int16)
    r, g, b = np.moveaxis(small, -1, 0)
    lightness = small.max(axis=2)
    saturation = lightness - small.min(axis=2)
    colors = {
        "black": lightness < 70, "white": (small.min(axis=2) > 165) & (saturation < 48),
        "red": (r > 85) & (r - g > 45) & (r - b > 40),
        "green": (g > 75) & (g - r > 25) & (g - b > 25),
        "blue": (b > 75) & (b - g > 25) & (b - r > 35),
        "yellow": (r > 125) & (g > 105) & (g - b > 50),
    }
    color = next((word for word in text.split() if word in colors), None)
    if color is None and ("plate" in text or "ramekin" in text):
        color = "white"
    if color is None:
        return []
    candidate = Image.fromarray(colors[color].astype(np.uint8)).copy()
    width, _ = candidate.size
    flat = np.asarray(candidate).ravel()
    masks = []
    for index in np.flatnonzero(flat):
        x, y = int(index % width), int(index // width)
        if candidate.getpixel((x, y)) != 1:
            continue
        ImageDraw.floodfill(candidate, (x, y), 2)
        filled = np.asarray(candidate) == 2
        area = int(filled.sum())
        if 8 <= area <= flat.size * 0.20:
            masks.append((area, filled))
        candidate.paste(0, mask=Image.fromarray(filled))
    masks.sort(key=lambda item: item[0], reverse=True)
    h, w = rgb.shape[:2]
    return [np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST))
            for _, mask in masks[:limit]]


def _number(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


@dataclass
class Prompt:
    kind: str
    limit: int
    threshold: float
    text: str | None = None
    box: list[float] | None = None
    points: list[list[float]] | None = None
    labels: list[int] | None = None
    multimask: bool = False


def parse_prompt(body: dict, w: int, h: int) -> Prompt:
    limit = body.get("max_masks", 8)
    threshold = _number(body.get("min_score", 0))
    if type(limit) is not int or not 1 <= limit <= 64 or not 0 <= threshold <= 1:
        raise ValueError("bad max_masks or min_score")
    text, box, points, labels, multi = (body.get(key) for key in ("text", "box", "points", "labels", "multimask"))
    if multi is not None and type(multi) is not bool:
        raise ValueError("multimask must be boolean")
    if text is not None:
        if any(value is not None for value in (box, points, labels)) or not isinstance(text, str) or not text.strip():
            raise ValueError("provide text or a geometric prompt")
        if len(text) > 300:
            raise ValueError("text prompt is too long")
        return Prompt("text", limit, threshold, text=text.strip())
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("expected four box coordinates")
        x0, y0, x1, y1 = map(_number, box)
        if not (x0 < x1 and y0 < y1 and 0 <= x1 and 0 <= y1 and x0 < w and y0 < h):
            raise ValueError("expected a non-empty box overlapping the image")
        box = [max(0, x0), max(0, y0), min(x1, w - 1), min(y1, h - 1)]
    if points is not None:
        if not isinstance(points, list) or not 1 <= len(points) <= 64:
            raise ValueError("expected 1 to 64 points")
        for point in points:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("expected [x, y] per point")
            x, y = map(_number, point)
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("prompt coordinates outside image")
        labels = [1] * len(points) if labels is None else labels
        if not isinstance(labels, list) or len(labels) != len(points) or any(label not in (0, 1) for label in labels):
            raise ValueError("expected one binary label for each point")
        if box is None and 1 not in labels:
            raise ValueError("expected at least one positive point")
        labels = list(map(int, labels))
    elif labels is not None or box is None:
        raise ValueError("supply text, box or points")
    kind = "points+box" if box is not None and points is not None else "points" if points is not None else "box"
    multimask = multi if multi is not None else kind == "points" and len(points) == 1
    return Prompt(kind, limit, threshold, box=box, points=points, labels=labels, multimask=multimask)


def prompt_masks(rgb: np.ndarray, body: dict) -> tuple[str, list[dict]]:
    h, w = rgb.shape[:2]
    prompt = parse_prompt(body, w, h)
    threshold = prompt.threshold
    if prompt.text is not None:
        score = 0.6
        return "text", [encode_mask(mask, score) for mask in color_masks(rgb, prompt.text, prompt.limit)
                        if score >= threshold]
    region = np.ones((h, w), dtype=bool)
    if prompt.box is not None:
        x0, y0, x1, y1 = map(int, prompt.box)
        region[:] = False
        region[y0:y1 + 1, x0:x1 + 1] = True
    mask = region
    if prompt.points is not None:
        points = [tuple(map(int, point)) for point in prompt.points]
        pixels = rgb.astype(np.int16)
        mask = np.zeros_like(region)
        for (x, y), label in zip(points, prompt.labels):
            if label == 1 and region[y, x]:
                colors = np.max(np.abs(pixels - pixels[y, x]), axis=2) <= 32
                mask |= component(colors & region, (x, y))
        for (x, y), label in zip(points, prompt.labels):
            if label == 0 and mask[y, x]:
                colors = np.max(np.abs(pixels - pixels[y, x]), axis=2) <= 16
                mask &= ~component(colors & mask, (x, y))
    kind = prompt.kind
    score = 0.8
    return kind, [encode_mask(mask, score)] if mask.any() and score >= threshold else []


class Service:
    def __init__(self, cache_images: int, backend: str = "fallback", device: str = "cpu", segment=prompt_masks):
        if cache_images < 1:
            raise ValueError("cache-images must be positive")
        self.limit = cache_images
        self.backend, self.device, self.segment = backend, device, segment
        self.images: OrderedDict[str, np.ndarray] = OrderedDict()
        self.lock = Lock()

    def dispatch(self, method: str, path: str, body: dict) -> tuple[int, dict]:
        started = time.monotonic()
        if (method, path) == ("GET", "/health"):
            return 200, {"ok": True, "perception_backend": self.backend, "device": self.device, "pid": os.getpid()}
        if (method, path) == ("POST", "/image"):
            rgb = decode_picture(body)
            h, w = rgb.shape[:2]
            digest = hashlib.sha256(b"%dx%d:" % (h, w))
            digest.update(rgb.tobytes())
            key = digest.hexdigest()
            with self.lock:
                cached = key in self.images
                self.images[key] = rgb
                self.images.move_to_end(key)
                if len(self.images) > self.limit:
                    self.images.popitem(last=False)
            return 200, {"image_id": key, "h": h, "w": w, "cached": cached,
                         "ms": (time.monotonic() - started) * 1000}
        if (method, path) == ("POST", "/segment"):
            key = body.get("image_id")
            if not isinstance(key, str) or not key:
                raise ValueError("image_id must be the string that /image returned")
            with self.lock:
                rgb = self.images.get(key)
                if rgb is None:
                    return 404, {"error": "unknown image"}
                self.images.move_to_end(key)
            kind, masks = self.segment(rgb, body)
            h, w = rgb.shape[:2]
            return 200, {"kind": kind, "masks": masks, "h": h, "w": w,
                         "ms": (time.monotonic() - started) * 1000, "wait_ms": 0.0}
        return 404, {"error": "unknown endpoint"}


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def do_GET(self) -> None:
        self.respond("GET", {})

    def do_POST(self) -> None:
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 10_000_000:
                self.reply(413, {"error": "invalid content length"})
                return
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, UnicodeError) as exc:
            self.reply(400, {"error": str(exc)})
            return
        self.respond("POST", body)

    def respond(self, method: str, body: dict) -> None:
        try:
            status, result = self.server.service.dispatch(method, self.path.split("?", 1)[0], body)
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            status, result = 400, {"error": str(exc)}
        except RuntimeError:
            logging.exception("segmentation inference failed")
            status, result = 500, {"error": "segmentation inference failed"}
        self.reply(status, result)

    def reply(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(port: int, service: Service) -> None:
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.service = service
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18300)
    parser.add_argument("--cache-images", type=int, default=16)
    parser.add_argument("--backend", choices=("cpu_fallback", "fallback"), default="cpu_fallback")
    args = parser.parse_args()
    serve(args.port, Service(args.cache_images, backend=args.backend))


if __name__ == "__main__":
    main()
