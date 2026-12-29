"""A CPU-only SAM3 wire adapter for visual diagnostics."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import time
from collections import OrderedDict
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


def _xy(point, w: int, h: int) -> tuple[int, int]:
    x, y = map(float, point)
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("prompt coordinates outside image")
    return int(x), int(y)


def prompt_masks(rgb: np.ndarray, body: dict) -> tuple[str, list[dict]]:
    h, w = rgb.shape[:2]
    limit = body.get("max_masks", 8)
    threshold = float(body.get("min_score", 0))
    if type(limit) is not int or not 1 <= limit <= 64 or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("bad max_masks or min_score")
    text = body.get("text")
    if body.get("multimask") is not None and type(body["multimask"]) is not bool:
        raise ValueError("multimask must be boolean")
    if text is not None:
        if any(body.get(key) is not None for key in ("box", "points", "labels")) or not isinstance(text, str) or not text.strip():
            raise ValueError("provide text or a geometric prompt")
        score = 0.6
        return "text", [encode_mask(mask, score) for mask in color_masks(rgb, text, limit)
                        if score >= threshold]

    has_box, has_points = body.get("box") is not None, body.get("points") is not None
    region = np.ones((h, w), dtype=bool)
    if has_box:
        left, top, right, bottom = map(float, body["box"])
        if not all(map(math.isfinite, (left, top, right, bottom))) or not left < right or not top < bottom:
            raise ValueError("expected a non-empty box")
        if right < 0 or bottom < 0 or left >= w or top >= h:
            raise ValueError("box outside image")
        x0, y0, x1, y1 = map(int, (max(left, 0), max(top, 0), min(right, w - 1), min(bottom, h - 1)))
        region[:] = False
        region[y0:y1 + 1, x0:x1 + 1] = True
    if has_points:
        points = [_xy(point, w, h) for point in body["points"]]
        labels = body.get("labels")
        if labels is None:
            labels = [1] * len(points)
        if not points or len(labels) != len(points) or any(label not in (0, 1) for label in labels):
            raise ValueError("expected one binary label for each point")
        if not has_box and 1 not in labels:
            raise ValueError("expected at least one positive point")
        pixels = rgb.astype(np.int16)
        mask = np.zeros_like(region)
        for (x, y), label in zip(points, labels):
            if label == 1 and region[y, x]:
                colors = np.max(np.abs(pixels - pixels[y, x]), axis=2) <= 32
                mask |= component(colors & region, (x, y))
        for (x, y), label in zip(points, labels):
            if label == 0 and mask[y, x]:
                colors = np.max(np.abs(pixels - pixels[y, x]), axis=2) <= 16
                mask &= ~component(colors & mask, (x, y))
    elif has_box and body.get("labels") is None:
        mask = region
    else:
        raise ValueError("supply text, box or points")
    score = 0.8
    kind = "points+box" if has_box and has_points else "points" if has_points else "box"
    return kind, [encode_mask(mask, score)] if mask.any() and score >= threshold else []


class Service:
    def __init__(self, cache_images: int):
        if cache_images < 1:
            raise ValueError("cache-images must be positive")
        self.limit = cache_images
        self.images: OrderedDict[str, np.ndarray] = OrderedDict()
        self.lock = Lock()

    def dispatch(self, method: str, path: str, body: dict) -> tuple[int, dict]:
        started = time.monotonic()
        if (method, path) == ("GET", "/health"):
            return 200, {"ok": True, "perception_backend": "fallback", "device": "cpu", "pid": os.getpid()}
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
            kind, masks = prompt_masks(rgb, body)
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
        self.reply(status, result)

    def reply(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18300)
    parser.add_argument("--cache-images", type=int, default=16)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.service = Service(args.cache_images)
        server.serve_forever()


if __name__ == "__main__":
    main()
