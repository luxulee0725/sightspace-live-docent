"""Overlay — 프레임 하단에 한국어 도슨트 자막을 렌더링."""
import textwrap
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class CaptionOverlay:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.title_font = _load_font(max(20, height // 24))
        self.body_font = _load_font(max(16, height // 32))
        self.title: Optional[str] = None
        self.body: Optional[str] = None

    def set_caption(self, title: str, body: str) -> None:
        self.title = title
        self.body = body

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.title:
            return frame_bgr
        img = Image.fromarray(frame_bgr[:, :, ::-1])
        draw = ImageDraw.Draw(img, "RGBA")

        wrap_chars = max(16, self.width // (self.body_font.size))
        lines = textwrap.wrap(self.body or "", width=wrap_chars)[:3]
        line_h = self.body_font.size + 6
        box_h = self.title_font.size + 14 + line_h * len(lines) + 16
        top = self.height - box_h - 12

        draw.rectangle([8, top, self.width - 8, self.height - 12], fill=(0, 0, 0, 170))
        draw.text((20, top + 8), self.title, font=self.title_font, fill=(255, 255, 255, 255))
        y = top + self.title_font.size + 14
        for line in lines:
            draw.text((20, y), line, font=self.body_font, fill=(220, 220, 220, 255))
            y += line_h
        return np.asarray(img)[:, :, ::-1].copy()
