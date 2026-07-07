"""Vision Matcher — 1인칭 프레임을 기준 작품 이미지와 CLIP 임베딩으로 매칭.

기준 이미지 파일명 규칙: ``<artwork_id>.jpg`` 또는 ``<artwork_id>__2.jpg``
(같은 작품의 추가 촬영 컷은 ``__N`` 접미사).
"""
import pathlib
from typing import List, Tuple

import numpy as np
import torch
import open_clip
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class VisionMatcher:
    def __init__(
        self,
        refs_dir: str,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cpu",
    ):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.model.eval()
        self.ids, self.embs = self._build_index(pathlib.Path(refs_dir))
        if not self.ids:
            raise ValueError(f"기준 이미지가 없습니다: {refs_dir}")

    def _embed(self, img: Image.Image) -> np.ndarray:
        with torch.no_grad():
            tensor = self.preprocess(img).unsqueeze(0).to(self.device)
            emb = self.model.encode_image(tensor)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy()[0]

    def _build_index(self, refs_dir: pathlib.Path) -> Tuple[List[str], np.ndarray]:
        ids, embs = [], []
        for path in sorted(refs_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            artwork_id = path.stem.split("__")[0]
            ids.append(artwork_id)
            embs.append(self._embed(Image.open(path).convert("RGB")))
        return ids, (np.stack(embs) if embs else np.empty((0, 512)))

    def match(self, frame_rgb: np.ndarray) -> Tuple[str, float]:
        """프레임(RGB ndarray)과 가장 유사한 작품 id와 코사인 유사도를 반환."""
        emb = self._embed(Image.fromarray(frame_rgb))
        sims = self.embs @ emb
        best = int(sims.argmax())
        return self.ids[best], float(sims[best])
