"""BGE-VL-Base (MMRet-Base, CLIP-B/16) as a trainable student backbone.

BGE-VL-Base is a plain CLIP ViT-B/16 fine-tuned on MegaPairs (26M synthetic
composed triplets, no CIRR/Fashion-IQ data). It has no fusion module; the
official code (models/BGE-VL-base/modeling_MMRet_CLIP.py) defines

    query     = normalize(text_features(t) + image_features(I_r))
    candidate = normalize(image_features(I))

and this class reproduces exactly that, behind the same duck-typed contract the
trainer uses for Visualized_BGE and MagicLens: encode_mm(images, texts),
encode_image(images), .tokenizer, .preprocess_train / .preprocess_val,
.hidden_dim, .device, and forward(mm_it_query, image_candidate, task_type).
"""

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, CLIPImageProcessor, CLIPTokenizer

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CONTEXT_LENGTH = 77


class BGEVLImagePreprocess:
    """PIL -> [3, 224, 224] tensor.

    Eval uses the model's own CLIPImageProcessor (shortest-side bicubic resize to
    224, centre crop, CLIP normalisation), so zero-shot numbers match the
    official pipeline. Train adds the same mild RandomResizedCrop as the other
    students (scale 0.9-1.0) before normalisation.
    """

    def __init__(self, model_path: str, size: int = 224, is_train: bool = False):
        self.is_train = is_train
        self._processor = CLIPImageProcessor.from_pretrained(model_path)
        self._train_tf = None
        if is_train:
            from torchvision import transforms as T

            self._train_tf = T.Compose([
                T.RandomResizedCrop(
                    size, scale=(0.9, 1.0), interpolation=T.InterpolationMode.BICUBIC
                ),
                T.Lambda(lambda im: im.convert("RGB")),
                T.ToTensor(),
                T.Normalize(CLIP_MEAN, CLIP_STD),
            ])

    def __call__(self, image: Any) -> torch.Tensor:
        if self._train_tf is not None:
            return self._train_tf(image)
        return self._processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"][0]


@dataclass
class BGEVLClipOutput:
    loss: Optional[torch.Tensor] = None
    scores: Optional[torch.Tensor] = None
    q_reps: Optional[torch.Tensor] = None
    c_reps: Optional[torch.Tensor] = None


class BGEVLClip(nn.Module):
    def __init__(self, model_path: str, temperature: float = 0.02):
        super().__init__()
        # trust_remote_code loads the model's own CLIPModel (modeling_MMRet_CLIP.py).
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        self.hidden_dim = self.model.config.projection_dim  # 512
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")

        # HF tokenizer already accepts the call the datasets make:
        # tok(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").
        self.tokenizer = CLIPTokenizer.from_pretrained(model_path)

        self.preprocess_train = BGEVLImagePreprocess(model_path, is_train=True)
        self.preprocess_val = BGEVLImagePreprocess(model_path, is_train=False)

        # Self-move to GPU, matching Visualized_BGE / MagicLens: the trainer moves
        # batches to `backbone.device` but never moves the backbone.
        if torch.cuda.is_available():
            self.to(torch.device("cuda"))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _text_features(self, texts: Union[List[str], Mapping[str, torch.Tensor]]) -> torch.Tensor:
        if not isinstance(texts, Mapping):
            texts = self.tokenizer(
                list(texts), padding="max_length", max_length=CONTEXT_LENGTH,
                truncation=True, return_tensors="pt",
            )
        return self.model.get_text_features(
            input_ids=texts["input_ids"].to(self.device),
            attention_mask=texts["attention_mask"].to(self.device),
        )

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Candidate encoder: image only (official `encode_image`)."""
        return F.normalize(self.model.get_image_features(pixel_values=images).float(), dim=-1)

    def encode_text(self, texts: Union[List[str], Mapping[str, torch.Tensor]]) -> torch.Tensor:
        return F.normalize(self._text_features(texts).float(), dim=-1)

    def encode_mm(self, images: torch.Tensor, texts: Union[List[str], Mapping[str, torch.Tensor]]) -> torch.Tensor:
        """Query encoder: sum of the projected image and text features, then
        L2-normalised (official `encode_multimodal`)."""
        fused = self._text_features(texts) + self.model.get_image_features(pixel_values=images)
        return F.normalize(fused.float(), dim=-1)

    def compute_similarity(self, q_reps: torch.Tensor, p_reps: torch.Tensor) -> torch.Tensor:
        return torch.matmul(q_reps, p_reps.transpose(-2, -1))

    def forward(self, mm_it_query=None, image_candidate=None, task_type: Optional[str] = None, **_: Any) -> BGEVLClipOutput:
        """Contrastive step: one-way query -> in-batch candidates InfoNCE, the
        same objective as Visualized_BGE's edit_image loss."""
        if task_type != "edit_image":
            raise ValueError(f"BGEVLClip supports task_type='edit_image' only; got {task_type!r}.")

        ref_images, texts = mm_it_query
        query_reps = self.encode_mm(ref_images, texts)
        candi_reps = self.encode_image(image_candidate)
        scores = self.compute_similarity(query_reps, candi_reps)
        loss = None
        if self.training:
            scores = scores / self.temperature
            target = torch.arange(query_reps.size(0), device=scores.device, dtype=torch.long)
            loss = self.cross_entropy(scores, target)
        return BGEVLClipOutput(loss=loss, scores=scores, q_reps=query_reps, c_reps=candi_reps)
