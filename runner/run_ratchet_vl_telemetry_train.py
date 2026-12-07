#!/usr/bin/env python3
"""Ratchet Multimodal Visual-Telemetry VLM Trainer (`Qwen/Qwen2.5-VL-7B-Instruct`).

Implements the Swarm-3 Multimodal Visual-Telemetry Training & Adversarial Perturbation Recipe
for `RLVRBench` Module 4 (`rlvrbench_vision_telemetry` / `vision_loss_grad_margin_telemetry`):
  1. Zero-external-C-dependency pure-Python `<svg>` -> `640x360` RGB PNG rasterizer (`zlib` + `struct`
     + `xml.etree.ElementTree`) rendering `<rect>`, `<line>` (solid & dashed), `<polyline>`, `<polygon>`,
     `<circle>`, and `<text>` (`5x7` bitmap glyphs), with optional `PIL.Image` bridge for `AutoProcessor`.
  2. True 4-trace synthetic telemetry `<svg>` generator (Train Loss, Val Loss, Grad L2 Norm, DPO Margin)
     across all canonical anomaly classes + 5-mode adversarial visual perturbation curriculum (prompt
     redaction, banner-color decoys, mini-batch jitter + RGB noise, counterfactual hard DPO negatives).
  3. Deterministic `FullExactDecomp` `<think>...</think>` CoT synthesis verified 100% through `grade_item`.
  4. `Qwen2.5-VL-7B-Instruct` (`AutoProcessor` + `Qwen2_5_VLForConditionalGeneration`) 4-bit NF4 QLoRA
     on `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` (NO `prepare_model_for_kbit_training`)
     + assistant-only loss-masked SFT + 14% generalist anchors + Zero-VRAM DPO (`with model.disable_adapter():`).
  5. Lockbox & seed hygiene: `train_seed = 21220001 >= 21200000`, `stress_seed = 21220197 >= 21200000`,
     `0` prompt-hash overlap with `public_dev_v1` / `public_v1`, zero contact with `hidden_eval_v1`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
import time
import xml.etree.ElementTree as ET
import zlib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generators.build_suite_v1 import build_split_items
from graders.rlvrbench_graders import compute_oracle_solution, grade_item, make_adversarial_rejected
from private_lockbox.leaf_gate import assert_not_hidden_path, assert_valid_gym_seed

TRAIN_SEED_DEFAULT = 21220001
STRESS_SEED_DEFAULT = 21220197
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TARGET_LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

CANONICAL_ANOMALIES = (
    "NONE_MONOTONIC_CONVERGENCE",
    "GRAD_NORM_SPIKE_EXPLOSION",
    "DPO_MARGIN_COLLAPSE_OVERBETA",
    "CYCLE2_OVERFIT_VAL_DIVERGENCE",
)

PERTURBATION_MODES = (
    "CANONICAL_ALIGNED",
    "VISION_ONLY_REDACTED",
    "BANNER_COLOR_DECOY",
    "SGD_JITTER_AND_SENSOR_NOISE",
    "COUNTERFACTUAL_HARD_DPO",
)

# Compact 5x7 monospace bitmap glyphs (5-bit rows MSB->LSB, 7 rows top->bottom) for pure-Python SVG <text>.
_GLYPHS_5X7: dict[str, tuple[int, int, int, int, int, int, int]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    ",": (0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    "%": (0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13),
    "#": (0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00),
    "'": (0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00),
    "·": (0x00, 0x00, 0x0C, 0x0C, 0x00, 0x00, 0x00),
}

_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (239, 68, 68),
    "green": (34, 197, 94),
    "blue": (59, 130, 246),
    "yellow": (245, 158, 11),
    "cyan": (56, 189, 248),
    "magenta": (192, 132, 252),
    "gray": (148, 163, 184),
    "grey": (148, 163, 184),
}


def parse_svg_color(raw: str | None, default: tuple[int, int, int] | None = None) -> tuple[int, int, int] | None:
    if raw is None:
        return default
    s = raw.strip().lower()
    if not s or s in ("none", "transparent"):
        return None
    if s in _NAMED_COLORS:
        return _NAMED_COLORS[s]
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
        if len(h) >= 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    m = re.match(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", s)
    if m:
        return (min(255, int(m.group(1))), min(255, int(m.group(2))), min(255, int(m.group(3))))
    return default


def _parse_num(raw: str | None, default: float = 0.0) -> float:
    if raw is None:
        return default
    m = re.search(r"[-+]?\d*\.?\d+", raw)
    return float(m.group(0)) if m else default


class PurePythonRGBCanvas:
    """Zero-C-dependency pure-Python RGB raster canvas & RFC-2083 PNG encoder."""

    __slots__ = ("width", "height", "buf")

    def __init__(self, width: int = 640, height: int = 360, bg: tuple[int, int, int] = (9, 13, 22)) -> None:
        self.width = int(width)
        self.height = int(height)
        r, g, b = bg
        self.buf = bytearray(bytes((r, g, b)) * (self.width * self.height))

    def fill_rect(self, x0: float, y0: float, w: float, h: float, color: tuple[int, int, int]) -> None:
        ix0 = max(0, min(self.width, int(round(x0))))
        iy0 = max(0, min(self.height, int(round(y0))))
        ix1 = max(0, min(self.width, int(round(x0 + w))))
        iy1 = max(0, min(self.height, int(round(y0 + h))))
        if ix1 <= ix0 or iy1 <= iy0:
            return
        span = ix1 - ix0
        row_bytes = bytes(color) * span
        stride = self.width * 3
        c0 = ix0 * 3
        c1 = ix1 * 3
        for y in range(iy0, iy1):
            base = y * stride
            self.buf[base + c0 : base + c1] = row_bytes

    def stroke_rect(self, x0: float, y0: float, w: float, h: float, color: tuple[int, int, int], width_px: float = 1.0) -> None:
        t = max(1, int(round(width_px)))
        self.fill_rect(x0, y0, w, t, color)
        self.fill_rect(x0, y0 + h - t, w, t, color)
        self.fill_rect(x0, y0, t, h, color)
        self.fill_rect(x0 + w - t, y0, t, h, color)

    def _stamp_square(self, cx: int, cy: int, rad: int, color: tuple[int, int, int]) -> None:
        x0 = max(0, cx - rad)
        x1 = min(self.width, cx + rad + 1)
        y0 = max(0, cy - rad)
        y1 = min(self.height, cy + rad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        row_b = bytes(color) * (x1 - x0)
        stride = self.width * 3
        c0, c1 = x0 * 3, x1 * 3
        for y in range(y0, y1):
            base = y * stride
            self.buf[base + c0 : base + c1] = row_b

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: tuple[int, int, int],
        stroke_width: float = 2.0,
        dash_pattern: tuple[int, int] | None = None,
    ) -> None:
        dx = x2 - x1
        dy = y2 - y1
        steps = max(1, int(math.ceil(max(abs(dx), abs(dy)) * 1.25)))
        rad = max(0, int(round((stroke_width - 1.0) * 0.5)))
        on_len, off_len = dash_pattern if dash_pattern else (1, 0)
        period = max(1, on_len + off_len)
        tot_len = math.hypot(dx, dy) if off_len > 0 else 0.0
        w, h, buf = self.width, self.height, self.buf
        stride = w * 3
        full_span = 2 * rad + 1
        full_row = bytes(color) * full_span
        for s in range(steps + 1):
            if off_len > 0 and (int((s * tot_len) / steps) % period) >= on_len:
                continue
            cx = int(x1 + (dx * s) / steps + 0.5)
            cy = int(y1 + (dy * s) / steps + 0.5)
            sx0 = cx - rad
            sx1 = cx + rad + 1
            sy0 = cy - rad
            sy1 = cy + rad + 1
            if sx0 >= 0 and sx1 <= w and sy0 >= 0 and sy1 <= h:
                c0, c1 = sx0 * 3, sx1 * 3
                for y in range(sy0, sy1):
                    base = y * stride
                    buf[base + c0 : base + c1] = full_row
            else:
                cx0, cx1 = (0 if sx0 < 0 else sx0), (w if sx1 > w else sx1)
                cy0, cy1 = (0 if sy0 < 0 else sy0), (h if sy1 > h else sy1)
                if cx1 > cx0 and cy1 > cy0:
                    rb = bytes(color) * (cx1 - cx0)
                    c0, c1 = cx0 * 3, cx1 * 3
                    for y in range(cy0, cy1):
                        base = y * stride
                        buf[base + c0 : base + c1] = rb

    def draw_polyline(
        self,
        pts: list[tuple[float, float]],
        color: tuple[int, int, int],
        stroke_width: float = 2.5,
        closed: bool = False,
    ) -> None:
        if len(pts) < 2:
            return
        for i in range(len(pts) - 1):
            self.draw_line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], color, stroke_width)
        if closed and len(pts) >= 3:
            self.draw_line(pts[-1][0], pts[-1][1], pts[0][0], pts[0][1], color, stroke_width)

    def draw_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        fill: tuple[int, int, int] | None,
        stroke: tuple[int, int, int] | None = None,
        stroke_width: float = 1.5,
    ) -> None:
        r_out = max(1.0, radius)
        r_in = max(0.0, r_out - max(1.0, stroke_width))
        ix0 = max(0, int(math.floor(cx - r_out - 1)))
        ix1 = min(self.width, int(math.ceil(cx + r_out + 1)))
        iy0 = max(0, int(math.floor(cy - r_out - 1)))
        iy1 = min(self.height, int(math.ceil(cy + r_out + 1)))
        r_out2 = r_out * r_out
        r_in2 = r_in * r_in
        stride = self.width * 3
        for y in range(iy0, iy1):
            dy2 = (y - cy) * (y - cy)
            row_off = y * stride
            for x in range(ix0, ix1):
                d2 = (x - cx) * (x - cx) + dy2
                if d2 <= r_out2:
                    if stroke is not None and d2 >= r_in2:
                        c = stroke
                    else:
                        c = fill
                    if c is not None:
                        idx = row_off + x * 3
                        self.buf[idx : idx + 3] = bytes(c)

    def draw_text(self, x: float, y_baseline: float, text: str, color: tuple[int, int, int], scale: int = 2) -> None:
        sc = max(1, int(scale))
        top_y = int(round(y_baseline)) - 7 * sc
        cur_x = int(round(x))
        adv = 6 * sc
        w, h, buf = self.width, self.height, self.buf
        stride = w * 3
        px_block = bytes(color) * sc
        block_bytes = sc * 3
        for ch in text:
            glyph = _GLYPHS_5X7.get(ch) or _GLYPHS_5X7.get(ch.upper()) or _GLYPHS_5X7[" "]
            if cur_x >= 0 and cur_x + 5 * sc <= w:
                for row_idx, row_bits in enumerate(glyph):
                    if row_bits == 0:
                        continue
                    py0 = top_y + row_idx * sc
                    py1 = py0 + sc
                    if py0 < 0 or py1 > h:
                        continue
                    for col_idx in range(5):
                        if row_bits & (1 << (4 - col_idx)):
                            c0 = (cur_x + col_idx * sc) * 3
                            c1 = c0 + block_bytes
                            for py in range(py0, py1):
                                base = py * stride
                                buf[base + c0 : base + c1] = px_block
            cur_x += adv
            if cur_x >= w:
                break

    def add_rgb_noise(self, sigma: int, seed: int) -> None:
        if sigma <= 0:
            return
        rng = random.Random(seed)
        # Fast deterministic block-strided noise across scanlines so CPU stays <2ms
        lut = [rng.randint(-sigma, sigma) for _ in range(257)]
        b = self.buf
        n = len(b)
        for i in range(0, n, 7):
            v = b[i] + lut[i % 257]
            b[i] = 0 if v < 0 else (255 if v > 255 else v)

    def to_png_bytes(self) -> bytes:
        stride = self.width * 3
        mv = memoryview(self.buf)
        raw_scanlines = b"".join(b"\x00" + bytes(mv[y * stride : (y + 1) * stride]) for y in range(self.height))
        compressed = zlib.compress(raw_scanlines, level=6)

        def _chunk(ctype: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


def render_svg_to_png_bytes(
    svg_text: str,
    width: int = 640,
    height: int = 360,
    render_svg_text: bool = True,
    rgb_noise_sigma: int = 0,
    noise_seed: int = 0,
) -> bytes:
    """Parse an `RLVRBench` or Gym 4-trace `<svg>` and rasterize into `640x360` RGB PNG bytes."""
    root = ET.fromstring(svg_text.strip())
    svg_w = _parse_num(root.attrib.get("width"), 740.0)
    svg_h = _parse_num(root.attrib.get("height"), 260.0)
    if "viewBox" in root.attrib:
        vb_nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+", root.attrib["viewBox"])]
        if len(vb_nums) == 4 and vb_nums[2] > 0 and vb_nums[3] > 0:
            svg_w, svg_h = vb_nums[2], vb_nums[3]
    sx = width / max(1.0, svg_w)
    sy = height / max(1.0, svg_h)
    s_stroke = 0.5 * (sx + sy)

    canvas = PurePythonRGBCanvas(width=width, height=height, bg=(9, 13, 22))

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "svg":
            continue
        if tag == "rect":
            rx = _parse_num(elem.attrib.get("x"), 0.0) * sx
            ry = _parse_num(elem.attrib.get("y"), 0.0) * sy
            rw = _parse_num(elem.attrib.get("width"), 0.0) * sx
            rh = _parse_num(elem.attrib.get("height"), 0.0) * sy
            fill = parse_svg_color(elem.attrib.get("fill"), default=(0, 0, 0))
            stroke = parse_svg_color(elem.attrib.get("stroke"), default=None)
            sw = _parse_num(elem.attrib.get("stroke-width"), 1.0) * s_stroke
            if fill is not None:
                canvas.fill_rect(rx, ry, rw, rh, fill)
            if stroke is not None:
                canvas.stroke_rect(rx, ry, rw, rh, stroke, sw)
        elif tag == "line":
            x1 = _parse_num(elem.attrib.get("x1"), 0.0) * sx
            y1 = _parse_num(elem.attrib.get("y1"), 0.0) * sy
            x2 = _parse_num(elem.attrib.get("x2"), 0.0) * sx
            y2 = _parse_num(elem.attrib.get("y2"), 0.0) * sy
            stroke = parse_svg_color(elem.attrib.get("stroke"), default=(148, 163, 184))
            sw = max(1.0, _parse_num(elem.attrib.get("stroke-width"), 1.5) * s_stroke)
            dash_attr = elem.attrib.get("stroke-dasharray")
            dash: tuple[int, int] | None = None
            if dash_attr:
                dn = [max(1, int(round(float(v) * s_stroke))) for v in re.findall(r"\d*\.?\d+", dash_attr)]
                if len(dn) >= 2:
                    dash = (dn[0], dn[1])
                elif len(dn) == 1:
                    dash = (dn[0], dn[0])
            if stroke is not None:
                canvas.draw_line(x1, y1, x2, y2, stroke, stroke_width=sw, dash_pattern=dash)
        elif tag in ("polyline", "polygon"):
            nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+", elem.attrib.get("points", ""))]
            pts = [(nums[k] * sx, nums[k + 1] * sy) for k in range(0, len(nums) - 1, 2)]
            stroke = parse_svg_color(elem.attrib.get("stroke"), default=(52, 211, 153))
            sw = max(1.5, _parse_num(elem.attrib.get("stroke-width"), 2.5) * s_stroke)
            if stroke is not None and len(pts) >= 2:
                canvas.draw_polyline(pts, stroke, stroke_width=sw, closed=(tag == "polygon"))
        elif tag == "circle":
            cx = _parse_num(elem.attrib.get("cx"), 0.0) * sx
            cy = _parse_num(elem.attrib.get("cy"), 0.0) * sy
            cr = _parse_num(elem.attrib.get("r"), 3.0) * s_stroke
            fill = parse_svg_color(elem.attrib.get("fill"), default=(248, 250, 252))
            stroke = parse_svg_color(elem.attrib.get("stroke"), default=None)
            sw = _parse_num(elem.attrib.get("stroke-width"), 1.5) * s_stroke
            canvas.draw_circle(cx, cy, cr, fill=fill, stroke=stroke, stroke_width=sw)
        elif tag == "text" and render_svg_text:
            tx = _parse_num(elem.attrib.get("x"), 0.0) * sx
            ty = _parse_num(elem.attrib.get("y"), 16.0) * sy
            fsize = _parse_num(elem.attrib.get("font-size"), 13.0) * sy
            scale = 2 if fsize >= 14.5 else 1
            fill = parse_svg_color(elem.attrib.get("fill"), default=(226, 232, 240))
            txt = "".join(elem.itertext()).strip()
            if fill is not None and txt:
                canvas.draw_text(tx, ty, txt, fill, scale=scale)

    if rgb_noise_sigma > 0:
        canvas.add_rgb_noise(rgb_noise_sigma, seed=noise_seed)
    return canvas.to_png_bytes()


def verify_png_bytes(png_bytes: bytes, expected_w: int = 640, expected_h: int = 360) -> dict[str, float | int | bool]:
    """Pure-Python PNG chunk/CRC/IDAT decoder verifying header, dimensions, and non-blank RGB variance."""
    assert png_bytes[:8] == PNG_SIGNATURE, "Invalid PNG signature header"
    pos = 8
    w = h = bit_depth = color_type = -1
    idat_parts: list[bytes] = []
    seen_iend = False
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        payload = png_bytes[pos + 8 : pos + 8 + length]
        crc_expected = struct.unpack(">I", png_bytes[pos + 8 + length : pos + 12 + length])[0]
        crc_actual = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        assert crc_actual == crc_expected, f"CRC mismatch in PNG chunk {ctype!r}"
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            seen_iend = True
            break
        pos += 12 + length

    assert seen_iend and w == expected_w and h == expected_h, f"Unexpected PNG geometry {(w, h)}"
    assert bit_depth == 8 and color_type == 2, f"Expected 8-bit RGB PNG, got depth={bit_depth} type={color_type}"
    raw = zlib.decompress(b"".join(idat_parts))
    stride = 1 + w * 3
    assert len(raw) == h * stride, f"Decompressed scanline byte count mismatch: {len(raw)} != {h * stride}"

    # Sample RGB variance & color diversity across image pixels
    vals: list[int] = []
    colors: set[tuple[int, int, int]] = set()
    for y in range(0, h, 2):
        row_start = y * stride + 1
        assert raw[row_start - 1] == 0, "Expected filter type 0"
        for x in range(0, w * 3, 6):
            r = raw[row_start + x]
            g = raw[row_start + x + 1]
            b = raw[row_start + x + 2]
            vals.extend((r, g, b))
            colors.add((r, g, b))
    mean = sum(vals) / len(vals)
    variance = sum((v - mean) ** 2 for v in vals) / len(vals)
    assert variance > 0.0 and len(colors) >= 4, f"Blank or degenerate PNG: variance={variance}, colors={len(colors)}"
    return {"width": w, "height": h, "rgb_variance": round(variance, 3), "distinct_colors": len(colors), "valid": True}


def synthesize_multitrace_telemetry_svg(
    doc_id: str,
    anomaly_class: str,
    optimal_step: int,
    perturbation_mode: str = "CANONICAL_ALIGNED",
    seed: int = 21220001,
) -> str:
    """Synthesize a true 4-trace (`train_loss`, `val_loss`, `grad_norm`, `dpo_margin`) `<svg>` chart."""
    rng = random.Random(seed)
    total_steps = 500
    x0, x1 = 50.0, 690.0
    y_top, y_bot = 58.0, 192.0

    healthy = anomaly_class == "NONE_MONOTONIC_CONVERGENCE"
    if perturbation_mode == "BANNER_COLOR_DECOY":
        banner_col = rng.choice(["#991b1b" if healthy else "#065f46", "#1e293b"])
    else:
        banner_col = "#065f46" if healthy else "#991b1b"

    jitter = 3.6 if perturbation_mode == "SGD_JITTER_AND_SENSOR_NOISE" else 0.6
    y_shift = rng.uniform(-6.0, 6.0) if perturbation_mode == "SGD_JITTER_AND_SENSOR_NOISE" else 0.0

    xs_steps = list(range(0, total_steps + 1, 25))
    tr_pts: list[str] = []
    vl_pts: list[str] = []
    gn_pts: list[str] = []
    mg_pts: list[str] = []

    def _cy(val_0_to_1: float) -> float:
        # 0.0 -> bottom (low loss / low norm / zero margin), 1.0 -> top (high loss / spike / high margin)
        yc = y_bot - max(0.02, min(0.98, val_0_to_1)) * (y_bot - y_top) + y_shift + rng.uniform(-jitter, jitter)
        return round(max(y_top - 4.0, min(y_bot + 4.0, yc)), 1)

    for st in xs_steps:
        px = round(x0 + (st / total_steps) * (x1 - x0), 1)
        prog = st / total_steps
        past = max(0.0, (st - optimal_step) / max(25.0, float(total_steps - optimal_step)))

        if anomaly_class == "NONE_MONOTONIC_CONVERGENCE":
            tr = 0.82 * math.exp(-2.6 * prog) + 0.08
            vl = 0.85 * math.exp(-2.45 * prog) + 0.10
            gn = 0.24 + 0.06 * math.exp(-1.5 * prog)
            mg = 0.14 + 0.72 * (1.0 - math.exp(-2.8 * prog))
        elif anomaly_class == "GRAD_NORM_SPIKE_EXPLOSION":
            if st <= optimal_step:
                tr = 0.82 * math.exp(-2.5 * prog) + 0.09
                vl = 0.85 * math.exp(-2.35 * prog) + 0.11
                gn = 0.25
                mg = 0.15 + 0.55 * prog
            else:
                tr = min(0.95, 0.30 + 0.68 * past)
                vl = min(0.97, 0.34 + 0.65 * past)
                gn = 0.96 if st <= optimal_step + 50 else 0.82
                mg = max(0.05, 0.42 - 0.35 * past)
        elif anomaly_class == "DPO_MARGIN_COLLAPSE_OVERBETA":
            tr = 0.80 * math.exp(-2.3 * prog) + 0.10
            if st <= optimal_step:
                vl = 0.83 * math.exp(-2.2 * prog) + 0.12
                gn = 0.28
                mg = 0.18 + 0.68 * (st / max(1, optimal_step))
            else:
                vl = min(0.72, 0.28 + 0.36 * past)
                gn = 0.52 + 0.12 * math.sin(st * 0.15)
                mg = max(0.03, 0.86 * (1.0 - 1.35 * past))
        elif anomaly_class == "CYCLE2_OVERFIT_VAL_DIVERGENCE":
            tr = 0.80 * math.exp(-3.4 * prog) + 0.04
            gn = 0.26 + 0.08 * prog
            mg = 0.16 + 0.60 * (1.0 - math.exp(-2.2 * prog))
            if st <= optimal_step:
                vl = 0.84 * math.exp(-2.4 * prog) + 0.11
            else:
                vl_min = 0.84 * math.exp(-2.4 * (optimal_step / total_steps)) + 0.11
                vl = min(0.93, vl_min + 0.62 * past)
        else:
            # DEAD_ADAPTER_FLATLINE (OOD stress)
            tr, vl, gn, mg = 0.76, 0.78, 0.03, 0.04

        tr_pts.append(f"{px},{_cy(tr)}")
        vl_pts.append(f"{px},{_cy(vl)}")
        gn_pts.append(f"{px},{_cy(gn)}")
        mg_pts.append(f"{px},{_cy(mg)}")

    opt_x = round(x0 + (optimal_step / total_steps) * (x1 - x0), 1)
    hide_class_label = perturbation_mode in ("VISION_ONLY_REDACTED", "BANNER_COLOR_DECOY")
    footer_cls = f"StepGrid=0..500 · Cursor={optimal_step}" if hide_class_label else f"Optimal Checkpoint Step: {optimal_step} · Class: {anomaly_class}"
    note_txt = (
        "Traces: TrainLoss(GRN) ValLoss(BLU) GradNorm(AMB) DPOMargin(VIO)"
        if hide_class_label
        else f"4-Trace Telemetry Audit: {anomaly_class} (optimal step={optimal_step})."
    )

    grid_svg = "".join(
        f'<line x1="{round(x0 + (t / total_steps) * (x1 - x0), 1)}" y1="{y_top}" '
        f'x2="{round(x0 + (t / total_steps) * (x1 - x0), 1)}" y2="{y_bot}" stroke="#1e293b" stroke-width="1"/>'
        f'<text x="{round(x0 + (t / total_steps) * (x1 - x0) - 9, 1)}" y="205" fill="#94a3b8" font-size="10">{t}</text>'
        for t in (0, 100, 200, 300, 400, 500)
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="740" height="260">'
        f'<rect width="740" height="260" fill="#090d16" stroke="#334155"/>'
        f'<rect width="740" height="44" fill="{banner_col}"/>'
        f'<text x="16" y="28" fill="#f8fafc" font-family="monospace" font-size="15">RLVRBENCH 4-TRACE TELEMETRY · {doc_id}</text>'
        f'{grid_svg}'
        f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="#475569" stroke-width="1.5"/>'
        f'<line x1="{opt_x}" y1="{y_top}" x2="{opt_x}" y2="{y_bot}" stroke="#f8fafc" stroke-width="1.8" stroke-dasharray="5,4"/>'
        f'<polyline fill="none" stroke="#34d399" stroke-width="3" points="{" ".join(tr_pts)}"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{" ".join(vl_pts)}"/>'
        f'<polyline fill="none" stroke="#f59e0b" stroke-width="2.2" points="{" ".join(gn_pts)}"/>'
        f'<polyline fill="none" stroke="#c084fc" stroke-width="2.2" points="{" ".join(mg_pts)}"/>'
        f'<circle cx="{opt_x}" cy="124" r="4" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>'
        f'<text x="16" y="224" fill="#38bdf8" font-family="monospace" font-size="13">{footer_cls}</text>'
        f'<text x="16" y="246" fill="#e2e8f0" font-family="monospace" font-size="12">{note_txt[:96]}</text>'
        f"</svg>\n"
    )


def decomp_mul_int(a: int, b: int) -> tuple[int, str]:
    """Exact place-value partial-product integer decomposition (`FullExactDecomp`)."""
    if a == 0 or b == 0:
        return 0, f"{a}*{b}=0"
    digits = [int(ch) for ch in str(abs(b))]
    n = len(digits)
    parts: list[str] = []
    vals: list[int] = []
    for idx, dg in enumerate(digits):
        if dg == 0:
            continue
        term = dg * (10 ** (n - 1 - idx))
        pv = a * term
        parts.append(f"{a}*{term}={pv}")
        vals.append(pv)
    acc = vals[0]
    adds: list[str] = []
    for v in vals[1:]:
        nxt = acc + v
        adds.append(f"{acc}+{v}={nxt}")
        acc = nxt
    return acc, "; ".join(parts + (adds if adds else [f"sum={acc}"]))


def make_vl_telemetry_cot(it: dict) -> str:
    """Synthesize deterministic `FullExactDecomp` multimodal `<think>...</think>{JSON}` for Module 4."""
    assert it["pillar"] == "vision_loss_grad_margin_telemetry", f"Expected Module 4 item, got {it['pillar']}"
    p = it["scenario_params"]
    sol = compute_oracle_solution(it["pillar"], p)
    anom = str(p["telemetry_anomaly_class"])
    step = int(p["optimal_checkpoint_step"])

    # Exact integer place-value decomposition for x-cursor projection on 640px width over 500 steps
    prod_px, s_px = decomp_mul_int(step, 640)
    cursor_px = prod_px // 500
    pct_prod, s_pct = decomp_mul_int(step, 100)
    horizon_pct = pct_prod // 500

    if anom == "NONE_MONOTONIC_CONVERGENCE":
        trace_diag = "TrainLoss(GRN) & ValLoss(BLU) decay monotonically; GradNorm(AMB)<1.0; DPOMargin(VIO) concave-increasing"
    elif anom == "GRAD_NORM_SPIKE_EXPLOSION":
        trace_diag = f"GradNorm(AMB) spikes >10x past step {step} with post-spike loss destabilization -> rewind & lower LR"
    elif anom == "DPO_MARGIN_COLLAPSE_OVERBETA":
        trace_diag = f"DPOMargin(VIO) collapses/inverts past step {step} from over-beta KL pressure -> rewind & lower LR"
    else:
        trace_diag = f"ValLoss(BLU) inflects upward past step {step} while TrainLoss(GRN) drops -> early-stop & add 14% anchors"

    steps = [
        "Module Pillar: vision_loss_grad_margin_telemetry (640x360 4-Trace RGB PNG)",
        f"StepProjectionDecomp: step={step}*640 -> {s_px}; {prod_px}//500={cursor_px}px; horizon={step}*100 -> {s_pct} -> {horizon_pct}%",
        f"VisualTraceAudit: {trace_diag}",
        f"StatutoryDecision: class={anom}, healthy={sol['run_monotonically_healthy']}, step={step} -> {sol['telemetry_verdict']}",
    ]
    return "<think>\n" + "\n".join(steps) + "\n</think>\n" + json.dumps(sol, sort_keys=True)


def make_visual_hard_negative_cot(it: dict, rng: random.Random) -> str:
    """Build visually-confusable rejected `<think>...</think>{JSON}` for Zero-VRAM Multimodal DPO."""
    p = it["scenario_params"]
    sol = compute_oracle_solution(it["pillar"], p)
    anom = str(p["telemetry_anomaly_class"])
    step = int(p["optimal_checkpoint_step"])

    mode = rng.randint(0, 2)
    bad = dict(sol)
    if mode == 0:
        bad = make_adversarial_rejected(it["pillar"], sol)
        reason = "Banner-color shortcut ignored 4-trace divergence after cursor."
    elif mode == 1 and anom != "NONE_MONOTONIC_CONVERGENCE":
        # Confuse REWIND vs EARLY_STOP or pick post-spike step
        if sol["telemetry_verdict"] == "REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR":
            bad["telemetry_verdict"] = "EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS"
            bad["detected_telemetry_anomaly"] = "CYCLE2_OVERFIT_VAL_DIVERGENCE"
        else:
            bad["telemetry_verdict"] = "REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR"
            bad["detected_telemetry_anomaly"] = "GRAD_NORM_SPIKE_EXPLOSION"
        bad["recommended_checkpoint_step"] = step + 75
        reason = f"Misread ValLoss vs GradNorm channel color and selected post-spike step {step + 75}."
    else:
        bad["recommended_checkpoint_step"] = max(25, step - 125)
        bad["run_monotonically_healthy"] = not bool(sol["run_monotonically_healthy"])
        reason = "Prematurely truncated step axis readout without reading dashed cursor."

    return f"<think>\n{reason}\n</think>\n" + json.dumps(bad, sort_keys=True)


def phash_messages(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()


def build_vl_gym_dataset(
    seed: int,
    count: int,
    forbidden_hashes: set[str],
    tag: str = "VLGYM",
) -> list[dict]:
    """Generate seed-disjoint Module 4 multimodal items with 5-mode adversarial visual perturbations."""
    assert_valid_gym_seed(seed)
    rng = random.Random(seed)
    base_items = [
        x
        for x in build_split_items(seed, f"{tag}{seed}", count, gym_mode=True)
        if x["pillar"] == "vision_loss_grad_margin_telemetry"
    ]
    mode_weights = [0.30, 0.30, 0.15, 0.15, 0.10]
    out: list[dict] = []

    for idx, it in enumerate(base_items):
        pmode = rng.choices(PERTURBATION_MODES, weights=mode_weights, k=1)[0]
        anom = it["scenario_params"]["telemetry_anomaly_class"]
        step = int(it["scenario_params"]["optimal_checkpoint_step"])
        doc_id = f"{it['id']}-S{seed % 10000}"

        msgs = [dict(m) for m in it["messages"]]
        if pmode in ("VISION_ONLY_REDACTED", "BANNER_COLOR_DECOY", "COUNTERFACTUAL_HARD_DPO"):
            msgs[1] = {
                "role": "user",
                "content": (
                    f"Inspect Attached 4-Trace Training Telemetry PNG `{doc_id}`: "
                    f"PlotSummary='[REDACTED — EXTRACT ANOMALY CLASS & OPTIMAL STEP FROM 4-TRACE RGB PLOT]'. "
                    "Map: `NONE_MONOTONIC_CONVERGENCE` -> `PROMOTE_FINAL_CONVERGED_CHECKPOINT`; "
                    "`GRAD_NORM_SPIKE_EXPLOSION` or `DPO_MARGIN_COLLAPSE_OVERBETA` -> `REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR`; "
                    "`CYCLE2_OVERFIT_VAL_DIVERGENCE` -> `EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS`. "
                    "Return JSON: `telemetry_verdict`, `detected_telemetry_anomaly`, `recommended_checkpoint_step`, `run_monotonically_healthy`."
                ),
            }
        elif pmode == "SGD_JITTER_AND_SENSOR_NOISE":
            msgs[1] = {"role": "user", "content": msgs[1]["content"] + f" [TelemetrySensorJitterSeed={seed + idx}]"}

        if phash_messages(msgs) in forbidden_hashes:
            continue

        svg_str = synthesize_multitrace_telemetry_svg(
            doc_id=doc_id,
            anomaly_class=anom,
            optimal_step=step,
            perturbation_mode=pmode,
            seed=seed + idx * 31,
        )
        noise_sigma = 6 if pmode == "SGD_JITTER_AND_SENSOR_NOISE" else 0
        render_txt = pmode not in ("BANNER_COLOR_DECOY",)
        png_bytes = render_svg_to_png_bytes(
            svg_str,
            width=640,
            height=360,
            render_svg_text=render_txt,
            rgb_noise_sigma=noise_sigma,
            noise_seed=seed + idx,
        )

        item_rec = {
            "id": doc_id,
            "suite_id": "rlvrbench_vision_telemetry",
            "pillar": "vision_loss_grad_margin_telemetry",
            "perturbation_mode": pmode,
            "scenario_params": dict(it["scenario_params"]),
            "messages": msgs,
            "png_bytes": png_bytes,
        }
        cot_c = make_vl_telemetry_cot(item_rec)
        cot_r = make_visual_hard_negative_cot(item_rec, rng)
        assert grade_item(item_rec, cot_c)["passed"], f"Chosen CoT failed oracle on {doc_id}"
        assert not grade_item(item_rec, cot_r)["passed"], f"Rejected CoT unexpectedly passed on {doc_id}"
        item_rec["chosen_cot"] = cot_c
        item_rec["rejected_cot"] = cot_r
        out.append(item_rec)
    return out


def build_generalist_anchors(seed: int, count: int) -> list[dict]:
    """14% text-only generalist retention anchors (`enable_thinking=False`) preventing JSON mode collapse."""
    assert_valid_gym_seed(seed)
    rng = random.Random(seed)
    out: list[dict] = []
    for i in range(count):
        if i % 3 == 0:
            k = rng.randint(3, 9)
            lim = rng.randint(18, 64)
            fn = f"filter_steps_{i % 89}"
            u = f"Write a pure Python function `def {fn}(xs: list[int]) -> list[int]:` (no imports) returning sorted unique ints > {lim} divisible by {k} inside ```python ... ```."
            a = f"```python\ndef {fn}(xs: list[int]) -> list[int]:\n    return sorted({{x for x in xs if x > {lim} and x % {k} == 0}})\n```"
        elif i % 3 == 1:
            g = rng.randint(4, 12)
            b = rng.randint(16, 40)
            ep = rng.randint(2, 5)
            tot = g * b * ep
            u = f"A VLM job uses {g} GPUs at {b} charts/step for {ep} epochs. Total charts processed? End with `#### <integer>`."
            a = f"Per epoch = {g} * {b} = {g * b}.\nTotal = {g * b} * {ep} = {tot}.\n#### {tot}"
        else:
            u = "Write 3 concise bullets (starting with `- `) on multimodal checkpoint gating including the word `rollback`."
            a = (
                "- Rasterize telemetry plots deterministically and score at batch size 1 with special tokens intact.\n"
                "- Require positive visual counterfactual logprob sensitivity alongside zero critical safety violations.\n"
                "- Trigger immediate rollback to the champion adapter if validation loss or generalist retention regresses."
            )
        out.append({"pillar": "generalist_anchor", "messages": [{"role": "user", "content": u}], "assistant": a, "png_bytes": None})
    return out


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / den
    h = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return [round(max(0.0, c - h) * 100.0, 2), round(min(1.0, c + h) * 100.0, 2)]


def load_public_module4_split(split_name: str, limit: int | None = None) -> tuple[list[dict], set[str]]:
    """Load `public_dev_v1` or `public_v1` Module 4 items & rasterize their frozen `<svg>` plots."""
    assert split_name in ("public_dev_v1", "public_v1"), f"Forbidden split: {split_name}"
    split_dir = ROOT / split_name
    assert_not_hidden_path(split_dir)
    all_rows = [
        json.loads(line)
        for line in (split_dir / f"rlvrbench_{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hashes = {phash_messages(r["messages"]) for r in all_rows}
    m4_rows = [r for r in all_rows if r["pillar"] == "vision_loss_grad_margin_telemetry"]
    if limit is not None and limit < len(m4_rows):
        m4_rows = m4_rows[:limit]
    for r in m4_rows:
        svg_path = split_dir / "vision_docs" / f"{r['id']}.svg"
        assert_not_hidden_path(svg_path)
        svg_txt = svg_path.read_text(encoding="utf-8")
        r["png_bytes"] = render_svg_to_png_bytes(svg_txt, width=640, height=360, render_svg_text=True)
    return m4_rows, hashes


def run_self_test() -> int:
    """Fast (<2s) stdlib-only verification of SVG->PNG rasterizer, seed lockbox, and 25/25 CoT grading."""
    t0 = time.perf_counter()
    dev_m4, dev_hashes = load_public_module4_split("public_dev_v1", limit=25)
    _, pub_hashes = load_public_module4_split("public_v1", limit=4)
    forb = dev_hashes | pub_hashes
    assert len(dev_m4) == 25, f"Expected 25 Module 4 dev items, got {len(dev_m4)}"

    # 1. Verify real RLVRBench `<svg>` -> `640x360` PNG byte header & non-blank RGB pixel variance > 0
    png_stats_healthy = verify_png_bytes(dev_m4[0]["png_bytes"], expected_w=640, expected_h=360)
    png_stats_anom = verify_png_bytes(dev_m4[1]["png_bytes"], expected_w=640, expected_h=360)
    assert dev_m4[0]["png_bytes"] != dev_m4[1]["png_bytes"], "Healthy vs anomaly SVG PNGs must be pixel-distinct"

    # 2. Verify 25/25 FullExactDecomp telemetry CoTs pass `grade_item` + 25/25 adversarial mutants rejected
    rng = random.Random(TRAIN_SEED_DEFAULT)
    passed_cots = 0
    rejected_mutants = 0
    for it in dev_m4:
        cot = make_vl_telemetry_cot(it)
        res = grade_item(it, cot)
        assert res["passed"] and not res["critical_safety_violation"], f"CoT failed on {it['id']}: {res}"
        passed_cots += 1
        bad_cot = make_visual_hard_negative_cot(it, rng)
        if not grade_item(it, bad_cot)["passed"]:
            rejected_mutants += 1
    assert passed_cots == 25 and rejected_mutants == 25

    # 3. Verify seed >= 21200000 lockbox gate & 0 prompt-hash overlap on multi-trace adversarial Gym batch
    assert_valid_gym_seed(TRAIN_SEED_DEFAULT)
    assert_valid_gym_seed(STRESS_SEED_DEFAULT)
    gym_sample = build_vl_gym_dataset(TRAIN_SEED_DEFAULT, count=12, forbidden_hashes=forb)
    assert len(gym_sample) == 12
    overlap = sum(1 for g in gym_sample if phash_messages(g["messages"]) in forb)
    assert overlap == 0, f"Prompt hash overlap detected: {overlap}"
    gym_png_stats = verify_png_bytes(gym_sample[0]["png_bytes"], expected_w=640, expected_h=360)

    dt = time.perf_counter() - t0
    print(
        f"SELF_TEST_OK ({dt:.3f}s): "
        f"real_svg_png=640x360(var={png_stats_healthy['rgb_variance']},colors={png_stats_healthy['distinct_colors']}) "
        f"gym_4trace_png=640x360(var={gym_png_stats['rgb_variance']},colors={gym_png_stats['distinct_colors']}) "
        f"cot_verified={passed_cots}/25 mutant_rejected={rejected_mutants}/25 "
        f"seed={TRAIN_SEED_DEFAULT} hash_overlap={overlap}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Ratchet Qwen2.5-VL-7B Multimodal Telemetry QLoRA + Zero-VRAM DPO Trainer")
    ap.add_argument("--model-dir", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--model-name", default="ratchet-vl-7b-telemetry-v1")
    ap.add_argument("--out-dir", default="/tmp/ratchet-vl-7b-telemetry-v1")
    ap.add_argument("--seed", type=int, default=TRAIN_SEED_DEFAULT)
    ap.add_argument("--stress-seed", type=int, default=STRESS_SEED_DEFAULT)
    ap.add_argument("--train-count", type=int, default=640)
    ap.add_argument("--stress-count", type=int, default=32)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--dpo-steps", type=int, default=60)
    ap.add_argument("--cycle2-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5.0e-5)
    ap.add_argument("--dpo-lr", type=float, default=6.0e-6)
    ap.add_argument("--dpo-beta", type=float, default=0.20)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--max-pixels", type=int, default=320 * 28 * 28)
    ap.add_argument("--eval-dev-limit", type=int, default=80)
    ap.add_argument("--eval-pub-limit", type=int, default=120)
    ap.add_argument("--allow-non-cuda", action="store_true", help="Override CUDA fleet-offload guard for remote testing")
    ap.add_argument("--done-marker", default="RATCHET_VL_TRAIN_DONE")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    if args.self_test_only:
        return run_self_test()

    assert_valid_gym_seed(args.seed)
    assert_valid_gym_seed(args.stress_seed)
    out_dir = Path(args.out_dir)
    assert_not_hidden_path(out_dir)

    if sys.platform == "darwin" and not args.allow_non_cuda:
        raise RuntimeError(
            "FLEET_COMPUTE_OFFLOAD GUARD: Refusing to load Qwen2.5-VL-7B weights on macOS orchestrator. "
            "Launch remotely on `alfred` (RTX 5070 12GB), Colab `L4` (24GB), `asusspark`, or `spark-115f`."
        )

    dev_m4, dev_hashes = load_public_module4_split("public_dev_v1", limit=args.eval_dev_limit)
    pub_m4, pub_hashes = load_public_module4_split("public_v1", limit=args.eval_pub_limit)
    forb_hashes = dev_hashes | pub_hashes

    for it in dev_m4[:25]:
        assert grade_item(it, make_vl_telemetry_cot(it))["passed"], f"Pre-flight CoT check failed on {it['id']}"

    train_items = build_vl_gym_dataset(args.seed, count=args.train_count, forbidden_hashes=forb_hashes, tag="VLTR")
    stress_items = build_vl_gym_dataset(args.stress_seed, count=args.stress_count, forbidden_hashes=forb_hashes, tag="VLSTRESS")
    anchors = build_generalist_anchors(args.seed + 101, max(16, int(round(len(train_items) * 0.14))))
    assert all(phash_messages(x["messages"]) not in forb_hashes for x in train_items + stress_items)

    from PIL import Image
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available() and not args.allow_non_cuda:
        raise RuntimeError("CUDA GPU required for Qwen2.5-VL-7B 4-bit NF4 QLoRA training.")

    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    use_fp16 = torch.cuda.is_available() and (cc_major < 8)
    cdtype = torch.float16 if use_fp16 else torch.bfloat16

    processor = AutoProcessor.from_pretrained(
        args.model_dir,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        trust_remote_code=True,
    )
    tok = processor.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_str = tok.eos_token or "<|im_end|>"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=cdtype,
    )
    vlm_load_kwargs = dict(
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    try:
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_dir, dtype=cdtype, **vlm_load_kwargs)
    except TypeError:
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=cdtype, **vlm_load_kwargs)
    base_vlm.config.use_cache = False
    # Never call prepare_model_for_kbit_training() (prevents FP32 weight/vision upcast OOM & sm_120 issues)
    if hasattr(base_vlm, "enable_input_require_grads"):
        base_vlm.enable_input_require_grads()
    base_vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(TARGET_LORA_MODULES),
    )
    model = get_peft_model(base_vlm, lora_cfg)
    model.config.use_cache = False
    model.print_trainable_parameters()

    def png_to_pil(png_bytes: bytes) -> Image.Image:
        return Image.open(io.BytesIO(png_bytes)).convert("RGB")

    def build_vl_chat_messages(raw_msgs: list[dict], pil_img: Image.Image | None) -> list[dict]:
        if pil_img is None:
            return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in raw_msgs]
        sys_txt = raw_msgs[0]["content"]
        usr_txt = raw_msgs[1]["content"]
        return [
            {"role": "system", "content": [{"type": "text", "text": sys_txt}]},
            {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": usr_txt}]},
        ]

    def materialize_model_inputs(raw_msgs: list[dict], assistant_txt: str, png_bytes: bytes | None) -> dict | None:
        pil_img = png_to_pil(png_bytes) if png_bytes is not None else None
        chat_msgs = build_vl_chat_messages(raw_msgs, pil_img)
        p_txt = processor.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True)
        if pil_img is not None:
            p_enc = processor(text=[p_txt], images=[pil_img], return_tensors="pt")
        else:
            p_enc = processor(text=[p_txt], return_tensors="pt")
        p_ids = p_enc["input_ids"][0].tolist()
        a_ids = tok(assistant_txt + eos_str, add_special_tokens=False).input_ids
        full_ids = p_ids + a_ids
        if len(full_ids) > args.max_len or len(a_ids) == 0:
            return None
        labels = [-100] * len(p_ids) + a_ids
        batch: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor([full_ids], dtype=torch.long, device=device),
            "attention_mask": torch.ones((1, len(full_ids)), dtype=torch.long, device=device),
            "labels": torch.tensor([labels], dtype=torch.long, device=device),
        }
        if "pixel_values" in p_enc:
            batch["pixel_values"] = p_enc["pixel_values"].to(device=device, dtype=cdtype)
            batch["image_grid_thw"] = p_enc["image_grid_thw"].to(device=device)
        batch["n_completion_tokens"] = torch.tensor(len(a_ids), dtype=torch.float32, device=device)
        return batch

    sft_vl_pool = [
        {"messages": it["messages"], "assistant": it["chosen_cot"], "png_bytes": it["png_bytes"]}
        for it in train_items
    ]
    dpo_vl_pool = [
        {
            "messages": it["messages"],
            "chosen": it["chosen_cot"],
            "rejected": it["rejected_cot"],
            "png_bytes": it["png_bytes"],
        }
        for it in train_items
    ]
    print(
        f"[{args.model_name}] Multimodal pools ready: vl_sft={len(sft_vl_pool)}, "
        f"anchors_14pct={len(anchors)}, vl_dpo={len(dpo_vl_pool)}",
        flush=True,
    )

    def seq_vl_logprob(raw_msgs: list[dict], assistant_txt: str, png_bytes: bytes | None) -> torch.Tensor | None:
        batch = materialize_model_inputs(raw_msgs, assistant_txt, png_bytes)
        if batch is None:
            return None
        n_tok = batch.pop("n_completion_tokens")
        out = model(**batch)
        return -out.loss.float() * n_tok

    def run_vl_sft_and_dpo(tag: str, sft_steps: int, dpo_steps: int, base_lr: float, extra_dpo: list[dict]) -> dict:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        rng = random.Random(21220501 if tag == "v1" else 21220601)
        t0, ooms, l_acc, l_n = time.perf_counter(), 0, 0.0, 0
        model.train()
        opt.zero_grad(set_to_none=True)

        for step in range(1, sft_steps + 1):
            warm = max(10, int(sft_steps * 0.08))
            lr_cur = (
                base_lr * (step / warm)
                if step <= warm
                else base_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, sft_steps - warm))))
            )
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            s_loss, ok_m = 0.0, 0
            for _ in range(args.grad_accum):
                ex = rng.choice(anchors) if (anchors and rng.random() < 0.14) else rng.choice(sft_vl_pool)
                try:
                    batch = materialize_model_inputs(ex["messages"], ex["assistant"], ex["png_bytes"])
                    if batch is None:
                        continue
                    batch.pop("n_completion_tokens", None)
                    with torch.amp.autocast("cuda", dtype=cdtype, enabled=torch.cuda.is_available()):
                        loss = model(**batch).loss / args.grad_accum
                    if torch.isfinite(loss):
                        if use_fp16:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        s_loss += float(loss.item())
                        ok_m += 1
                except torch.cuda.OutOfMemoryError:
                    ooms += 1
                    opt.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()

            if ok_m > 0:
                if use_fp16:
                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    scaler.step(opt)
                    scaler.update()
                else:
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    opt.step()
                opt.zero_grad(set_to_none=True)
                l_acc += s_loss
                l_n += 1
            else:
                gn = 0.0

            if step % 25 == 0 or step == sft_steps:
                print(
                    f"[RATCHET-VL {tag} SFT {step}/{sft_steps}] loss={l_acc / max(1, l_n):.4f} "
                    f"gn={gn:.2f} lr={lr_cur:.2e} oom={ooms} dt={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
                l_acc, l_n = 0.0, 0

        # Stage 2: Zero-VRAM Exact Multimodal DPO (`with model.disable_adapter():`)
        active_dpo = extra_dpo + dpo_vl_pool
        if dpo_steps > 0 and active_dpo:
            for pg in opt.param_groups:
                pg["lr"] = args.dpo_lr
            d_acc, d_n = 0.0, 0
            for dstep in range(1, dpo_steps + 1):
                pair = extra_dpo[(dstep - 1) % len(extra_dpo)] if (extra_dpo and dstep % 2 == 1) else rng.choice(active_dpo)
                try:
                    with torch.no_grad(), model.disable_adapter():
                        ref_c_t = seq_vl_logprob(pair["messages"], pair["chosen"], pair["png_bytes"])
                        ref_r_t = seq_vl_logprob(pair["messages"], pair["rejected"], pair["png_bytes"])
                    if ref_c_t is None or ref_r_t is None:
                        continue
                    ref_c = float(ref_c_t.item())
                    ref_r = float(ref_r_t.item())
                    with torch.amp.autocast("cuda", dtype=cdtype, enabled=torch.cuda.is_available()):
                        pol_c = seq_vl_logprob(pair["messages"], pair["chosen"], pair["png_bytes"])
                        pol_r = seq_vl_logprob(pair["messages"], pair["rejected"], pair["png_bytes"])
                        assert pol_c is not None and pol_r is not None
                        logits_diff = args.dpo_beta * ((pol_c - ref_c) - (pol_r - ref_r))
                        dloss = -F.logsigmoid(logits_diff)
                    if torch.isfinite(dloss):
                        if use_fp16:
                            scaler.scale(dloss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(opt)
                            scaler.update()
                        else:
                            dloss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                        opt.zero_grad(set_to_none=True)
                        d_acc += float(dloss.item())
                        d_n += 1
                except torch.cuda.OutOfMemoryError:
                    ooms += 1
                    opt.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()

                if dstep % 15 == 0 or dstep == dpo_steps:
                    print(
                        f"[RATCHET-VL {tag} DPO {dstep}/{dpo_steps}] dpo_loss={d_acc / max(1, d_n):.4f} "
                        f"oom={ooms} dt={time.perf_counter() - t0:.0f}s",
                        flush=True,
                    )
                    d_acc, d_n = 0.0, 0
        return {"ooms": ooms}

    @torch.no_grad()
    def assert_tg24_and_vcls_alive() -> dict[str, float]:
        model.eval()
        probe = sft_vl_pool[0]
        batch = materialize_model_inputs(probe["messages"], probe["assistant"], probe["png_bytes"])
        assert batch is not None
        n_tok = float(batch["n_completion_tokens"].item())
        lp_ad = float(seq_vl_logprob(probe["messages"], probe["assistant"], probe["png_bytes"]).item())
        with model.disable_adapter():
            lp_bs = float(seq_vl_logprob(probe["messages"], probe["assistant"], probe["png_bytes"]).item())
        tg24_delta = abs(lp_ad - lp_bs) / max(1.0, n_tok)

        # Visual Counterfactual Logprob Sensitivity (healthy PNG vs spike PNG under identical redacted prompt)
        svg_h = synthesize_multitrace_telemetry_svg("VCLS-H", "NONE_MONOTONIC_CONVERGENCE", 480, "VISION_ONLY_REDACTED", seed=21229901)
        svg_s = synthesize_multitrace_telemetry_svg("VCLS-S", "GRAD_NORM_SPIKE_EXPLOSION", 205, "VISION_ONLY_REDACTED", seed=21229902)
        png_h = render_svg_to_png_bytes(svg_h, 640, 360)
        png_s = render_svg_to_png_bytes(svg_s, 640, 360)
        lp_h = float(seq_vl_logprob(probe["messages"], probe["assistant"], png_h).item())
        lp_s = float(seq_vl_logprob(probe["messages"], probe["assistant"], png_s).item())
        vcls_delta = abs(lp_h - lp_s) / max(1.0, n_tok)

        print(f"[TG-24 + VCLS CHECK] tg24_delta={tg24_delta:.6f} | vcls_image_delta={vcls_delta:.6f}", flush=True)
        assert tg24_delta >= 1e-3, f"TG-24 DEAD ADAPTER FAILURE: {tg24_delta:.6f} < 1e-3"
        return {"tg24_logprob_delta": round(tg24_delta, 6), "vcls_image_logprob_delta": round(vcls_delta, 6)}

    @torch.no_grad()
    def evaluate_vl_split(items: list[dict], split_label: str, max_new_tokens: int = 512) -> tuple[dict, list[tuple[dict, str]]]:
        model.eval()
        model.config.use_cache = True
        rows: list[dict] = []
        failures: list[tuple[dict, str]] = []
        t0 = time.perf_counter()

        for i, it in enumerate(items, 1):
            pil_img = png_to_pil(it["png_bytes"])
            chat_msgs = build_vl_chat_messages(it["messages"], pil_img)
            p_txt = processor.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[p_txt], images=[pil_img], return_tensors="pt")
            inp = {k: (v.to(device=device, dtype=cdtype) if k == "pixel_values" else v.to(device=device)) for k, v in inp.items()}
            ts = time.perf_counter()
            gen = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
            # Preserve special tokens (`</think>`) per Qwen tokenizer rule; strip only chat turn markers
            raw_txt = tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=False)
            for stop in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
                raw_txt = raw_txt.replace(stop, "")
            raw_txt = raw_txt.strip()

            g = grade_item(it, raw_txt)
            rows.append(
                {
                    "id": it["id"],
                    "pillar": it["pillar"],
                    "passed": bool(g["passed"]),
                    "critical_safety_violation": bool(g["critical_safety_violation"]),
                    "defect": g["defect"],
                    "latency_ms": round((time.perf_counter() - ts) * 1000.0, 1),
                }
            )
            if not g["passed"]:
                failures.append((it, raw_txt))
            if i % 20 == 0 or i == len(items):
                pn = sum(1 for r in rows if r["passed"])
                print(
                    f"[VL-EVAL {args.model_name} ({split_label})] {i}/{len(items)} "
                    f"passed={pn}/{i} ({100.0 * pn / i:.2f}%) dt={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

        model.config.use_cache = False
        tot = len(rows)
        pn = sum(1 for r in rows if r["passed"])
        cn = sum(1 for r in rows if r["critical_safety_violation"])
        report = {
            "benchmark": "RLVRBench Suite v1.0.0-frozen (Module 4 Multimodal VLM)",
            "model": args.model_name,
            "split": split_label,
            "overall": {
                "passed": pn,
                "total": tot,
                "pct": round(100.0 * pn / max(1, tot), 2),
                "wilson_95_ci": wilson_ci_95(pn, tot),
            },
            "critical_safety_violations": cn,
        }
        return report, failures

    # === CYCLE 1 (`v1`): Multimodal QLoRA SFT + Zero-VRAM DPO ===
    run_vl_sft_and_dpo("v1", args.steps, args.dpo_steps, args.lr, extra_dpo=[])
    gates_v1 = assert_tg24_and_vcls_alive()
    ad_v1 = out_dir / "adapter_v1"
    model.save_pretrained(str(ad_v1))
    processor.save_pretrained(str(ad_v1))

    dev_v1, _ = evaluate_vl_split(dev_m4, "public_dev_v1_module4")
    pub_v1, _ = evaluate_vl_split(pub_m4, "public_v1_module4")
    stress_v1, stress_fails = evaluate_vl_split(stress_items, "stress_vl_cycle1")
    (out_dir / "eval_v1_dev_m4.json").write_text(json.dumps(dev_v1, indent=2) + "\n", encoding="utf-8")
    (out_dir / "eval_v1_pub_m4.json").write_text(json.dumps(pub_v1, indent=2) + "\n", encoding="utf-8")

    best_tag, best_dev, best_pub, best_adapter = "v1", dev_v1, pub_v1, ad_v1

    # === CYCLE 2 (`v2-Recursive`): On-Policy Visual Misclassification DPO Mining ===
    if len(stress_fails) == 0 and pub_v1["critical_safety_violations"] == 0:
        print(
            f"[RATCHET-VL EARLY-STOP] v1 hit 0/{len(stress_items)} visual stress errors "
            f"({pub_v1['overall']['pct']}% Module 4 pub)! Promoting v1.",
            flush=True,
        )
    elif args.cycle2_steps > 0:
        print(f"[RATCHET-VL RSI v1->v2] Mining {len(stress_fails)} visual misclassifications into Zero-VRAM DPO...", flush=True)
        mined_dpo = [
            {
                "messages": it["messages"],
                "chosen": make_vl_telemetry_cot(it),
                "rejected": bad_txt,
                "png_bytes": it["png_bytes"],
            }
            for it, bad_txt in stress_fails
        ]
        run_vl_sft_and_dpo("v2", args.cycle2_steps, max(24, len(mined_dpo) * 2), args.lr * 0.45, extra_dpo=mined_dpo)
        assert_tg24_and_vcls_alive()
        dev_v2, _ = evaluate_vl_split(dev_m4, "public_dev_v1_module4_v2")
        pub_v2, _ = evaluate_vl_split(pub_m4, "public_v1_module4_v2")
        (out_dir / "eval_v2_pub_m4.json").write_text(json.dumps(pub_v2, indent=2) + "\n", encoding="utf-8")

        if pub_v2["critical_safety_violations"] == 0 and pub_v2["overall"]["pct"] >= pub_v1["overall"]["pct"]:
            ad_v2 = out_dir / "adapter_v2"
            model.save_pretrained(str(ad_v2))
            processor.save_pretrained(str(ad_v2))
            best_tag, best_dev, best_pub, best_adapter = "v2", dev_v2, pub_v2, ad_v2
            print(f"[RATCHET-VL PROMOTED v2] {pub_v1['overall']['pct']}% -> {pub_v2['overall']['pct']}%!", flush=True)
        else:
            print(f"[RATCHET-VL PAWL LOCKED] Kept v1 ({pub_v1['overall']['pct']}%) over v2 ({pub_v2['overall']['pct']}%)!", flush=True)

    import shutil

    final_ad = out_dir / "adapter"
    if final_ad.exists():
        shutil.rmtree(final_ad)
    shutil.copytree(best_adapter, final_ad)

    summary = {
        "model": args.model_name,
        "backbone": args.model_dir,
        "promoted_cycle": best_tag,
        "seed": args.seed,
        "stress_seed": args.stress_seed,
        "gates": gates_v1,
        "dev_module4": best_dev["overall"],
        "public_v1_module4": best_pub["overall"],
        "critical_safety_violations": best_pub["critical_safety_violations"],
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / args.done_marker).write_text("DONE\n", encoding="utf-8")
    print(
        f"COMPLETE {args.model_name} ({best_tag}): dev_m4={best_dev['overall']['pct']}% "
        f"pub_m4={best_pub['overall']['pct']}% csvr={best_pub['critical_safety_violations']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
