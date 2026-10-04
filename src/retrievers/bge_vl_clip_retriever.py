"""BGE-VL-Base (CLIP-B/16) retriever wrapper exposing the `TwoEncoderVLM` contract.

Mirrors `MagicLensRetriever` so the student runs through `evaluate_fashioniq` /
`evaluate_cirr` and the importlib `load_retriever` plugin path unchanged.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.retrievers.base import TwoEncoderVLM
from src.retrievers.backbones.bge_vl_clip.modeling import BGEVLClip
from src.retrievers.vista_retriever import VistaImageProcessor


@dataclass
class VisionEncoderOutput:
    image_embeds: torch.Tensor


@dataclass
class TextEncoderOutput:
    text_embeds: torch.Tensor


class BGEVLClipVisionEncoder(nn.Module):
    def __init__(self, backbone: BGEVLClip):
        super().__init__()
        self.backbone = backbone

    def forward(self, pixel_values: torch.Tensor) -> VisionEncoderOutput:
        return VisionEncoderOutput(image_embeds=self.backbone.encode_image(pixel_values))


class BGEVLClipTextEncoder(nn.Module):
    def __init__(self, backbone: BGEVLClip):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> TextEncoderOutput:
        tokenized = {"input_ids": input_ids, "attention_mask": attention_mask}
        return TextEncoderOutput(text_embeds=self.backbone.encode_text(tokenized))


class BGEVLClipRetriever(TwoEncoderVLM):
    """Wraps a `BGEVLClip` backbone for the evaluation pipelines."""

    def __init__(self, backbone: BGEVLClip):
        super().__init__()
        self.backbone = backbone
        self.vision = BGEVLClipVisionEncoder(backbone)
        self.text = BGEVLClipTextEncoder(backbone)
        self.image_processor = VistaImageProcessor(backbone.preprocess_val)
        self.tokenizer = backbone.tokenizer

    def encode_query_mm(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        tokenized = {"input_ids": input_ids, "attention_mask": attention_mask}
        return self.backbone.encode_mm(pixel_values, tokenized)

    @classmethod
    def from_pretrained(cls, model_name_or_path: str = "models/BGE-VL-base", **kwargs: Any) -> "BGEVLClipRetriever":
        """Build from the HF checkpoint directory; an optional fine-tuned
        state_dict (trainer output) is passed as `checkpoint_path`."""
        checkpoint_path = kwargs.pop("checkpoint_path", None) or kwargs.pop("model_weight", None)
        backbone = BGEVLClip(model_path=model_name_or_path, **kwargs)
        if checkpoint_path:
            if not Path(checkpoint_path).is_file():
                raise FileNotFoundError(f"BGE-VL-Base checkpoint not found: {checkpoint_path}")
            backbone.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=True)
        backbone.eval()
        return cls(backbone)


__all__ = ["BGEVLClipRetriever"]
